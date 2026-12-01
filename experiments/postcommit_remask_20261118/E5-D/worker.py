"""Replay sealed E5-D states and measure directed single-position support."""
from collections import Counter
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
from statistics import mean
import time

import torch
from transformers import __version__ as transformers_version

from block_worker import image_inputs
from e1 import FUNCTION
from ebr_runtime import (BANNED, COUNTS, EOS, MASK, VIEW, Tokenizer, before_embeddings,
                         canonical_sha, digest, evaluate, event_map, js, load_pretrained_model,
                         same_dispatch, sample, save, score, setup_reference, tensor_sha)

HERE=Path(__file__).resolve().parent
OUT=HERE/'run'


def eos_distribution(logp):
    other=torch.ones_like(logp,dtype=torch.bool)
    other[EOS]=False
    z=logp[other]
    return z.log_softmax(-1),other.nonzero().flatten()


def decompose(a,b,y):
    non_eos_a,non_eos_ids=eos_distribution(a)
    non_eos_b,_=eos_distribution(b)
    pa=float(a[EOS].exp())
    pb=float(b[EOS].exp())
    full=js(a.exp(),b.exp())
    endpoints=a.new_tensor([pa,1-pa])
    endpoints_b=b.new_tensor([pb,1-pb])
    term=js(endpoints,endpoints_b)
    assert -1e-12<=term<=full+1e-12
    top_a=int(a.argmax())
    top_b=int(b.argmax())
    return dict(js_full=full,p_eos_v0=pa,p_eos_v1=pb,delta_p_eos=pb-pa,
        js_eos_binary_term=term,js_remainder_weighted=max(0.,full-term),
        js_non_eos_conditional=js(non_eos_a.exp(),non_eos_b.exp()),
        top1_v0=top_a,top1_v1=top_b,top1_involves_eos=top_a!=top_b and EOS in (top_a,top_b),
        non_eos_top1_v0=int(non_eos_ids[non_eos_a.argmax()]),
        non_eos_top1_v1=int(non_eos_ids[non_eos_b.argmax()]),
        non_eos_top1_flip=int(non_eos_a.argmax())!=int(non_eos_b.argmax()),
        delta_logp_current=float(a[y]-b[y]))


def d0(model,prompt,geom,row):
    lo=row['block']*32
    hi=lo+32
    pos=row['archive_positions']
    full,mask,v0,_,check=setup_reference(model,prompt,geom,row,pos)
    assert check['same_view_exact'] and check['image_embedding_sha256']==row['ebr_embedding']
    f=list(range(hi,128))
    assert all(row['before'][p]==MASK for p in f)
    v1,_,audit,tm=evaluate(model,full,geom,pos,'D0_restricted',range(lo,hi),f)
    same_dispatch(check['V0_timing'],tm)
    assert all(a['removed_direct_links']==len(f)*32 for a in audit)
    if not f:
        assert torch.equal(v0,v1)
    _,p0=score(v0,mask)
    _,p1=score(v1,mask)
    native=sample(p0,mask,lo,hi,len(pos))
    assert native['positions']==pos and native['ids']==row['archive_ids']
    q0=v0[pos].double().log_softmax(-1)
    q1=v1[pos].double().log_softmax(-1)
    rows=[]
    for k,(p,y,old) in enumerate(zip(pos,native['ids'],row['ebr_effects'],strict=True)):
        assert old['pos']==p and old['top1_V0']==y
        a=decompose(p0[p],p1[p],y)
        b=decompose(q0[k],q1[k],y)
        assert abs(a['js_full']-old['js_nats'])<1e-10 and a['top1_v1']==old['top1_view'],(row['case'],p,a,old)
        rows.append(dict(case=row['case'],stratum=row['group'],forward=row['forward'],block=row['block']+1,
            pos=p,absolute_pos=row['g0']+p,right_edge_distance=hi-1-p,future_keys=len(f),
            candidate_id=y,repeat_risk=old['risk_kinds'],sampler=a,full_vocabulary=b))
    return dict(validation=check,b32_identity=not f,rows=rows)


def attention(observation,q,g0,eligible):
    rows={a['layer']:a['prob'] for a in observation if a['pos']==q}
    assert set(rows)=={0,8,16,24,31}
    deep=(16,24,31)
    result={}
    for j in eligible:
        heads={k:rows[k][:,g0+j].tolist() for k in rows}
        result[j]=dict(deep_attention=mean(mean(heads[k]) for k in deep),shallow_attention=mean(heads[0]),
                       attention_by_layer={k:mean(values) for k,values in heads.items()},attention_per_head=heads)
    for k,j in enumerate(sorted(result,key=lambda p:(-result[p]['deep_attention'],p)),1):
        result[j]['attention_rank']=k
    return result


def token_kind(meta):
    if meta['type']!='word':
        return meta['type']
    return 'function' if meta['text'].strip().casefold() in FUNCTION else 'other_word_or_piece'


def matched_error(q,a,b,row):
    p=int(a)
    n=int(b)
    d1=p-q
    d2=n-q
    c1=row['commits'][str(p)]['confidence']
    c2=row['commits'][str(n)]['confidence']
    w1=token_kind(row['lexical'][str(p)])
    w2=token_kind(row['lexical'][str(n)])
    dist=abs(abs(d1)-abs(d2))
    age=abs(row['commits'][str(p)]['forward']-row['commits'][str(n)]['forward'])
    side=d1*d2>0
    conf=abs(c1-c2)
    accepted=w1==w2 and side and dist<=max(8,.5*abs(d1)) and conf<=.25
    return dict(type_match=w1==w2,same_side=side,distance_gap=dist,confidence_gap=conf,
                age_gap=age,eligible=accepted)


def choose(row,deep_info):
    """Freeze the same committed input pool for the repeat and normal target queries."""
    q=row['i']
    archive=row['before']
    eligible=set(deep_info)
    assert row['j'] in eligible
    cross=sorted(eligible.intersection(row['other'])-{row['j']},key=lambda p:(abs(p-q),p))
    preferred=[row['j'],*cross[:2]]
    local=sorted(eligible-set(preferred),key=lambda p:(abs(p-q),p))[:3]
    high=sorted(eligible-set(preferred+local),key=lambda p:deep_info[p]['attention_rank'])[:3]
    ordinary=eligible-set(preferred+local+high)-set(row['exceptional'])
    ranked=sorted(ordinary,key=lambda p:(deep_info[p]['deep_attention'],p))
    low=set(ranked[:max(1,math.ceil(len(ranked)/4))])
    controls=[]
    for n,treated in enumerate((preferred[0],local[0],high[0])):
        options=ordinary-set(controls)
        if n==0 and any(p in low for p in options):
            options=options&low
        if options:
            def key(p):
                m=matched_error(q,treated,p,row)
                return (not m['eligible'],not m['type_match'],not m['same_side'],
                        m['distance_gap'],m['confidence_gap'],m['age_gap'],p)
            controls.append(min(options,key=key))
    contexts={}
    for role,items in (('C1_cross_copy',preferred),('C2_local',local),
                       ('C3_high_attention',high),('C4_matched_control',controls)):
        for p in items:
            assert p not in contexts and archive[p]!=MASK
            contexts[p]=role
    assert len(contexts)<=12 and controls and any(p in low for p in controls)
    return contexts,controls,low


def region(q,p,row):
    if q==row['i'] and p in row['other']:
        return 'other_repeat_copy'
    if abs(p-q)<=8:
        return 'local_distance_8'
    return 'ordinary_or_distant'


def candidate_rows(row,contexts,controls,low,att_by_query):
    allrows=[]
    for q,attention_rows in att_by_query.items():
        for p,role in contexts.items():
            match=None
            if role!='C4_matched_control':
                options=[(c,matched_error(q,p,c,row)) for c in controls]
                match,m=min(options,key=lambda x:(not x[1]['eligible'],not x[1]['type_match'],not x[1]['same_side'],
                      x[1]['distance_gap'],x[1]['confidence_gap'],x[1]['age_gap'],x[0]))
            else:
                m=None
            commit=row['commits'][str(p)]
            label=row['lexical'][str(p)]
            assert row['before'][p]==commit['id'] and commit['forward']<row['forward']
            allrows.append(dict(case=row['case'],scope=row['scope'],forward=row['forward'],i=q,j=p,
                absolute_j=row['g0']+p,condition='repeat' if q==row['i'] else 'normal',selection_category=role,
                region=region(q,p,row),is_fixed_anchor=p==row['j'],token_id=commit['id'],token_text=label['text'],
                token_type=token_kind(label),commit_forward=commit['forward'],
                commit_age=row['forward']-commit['forward'],commit_confidence=commit['confidence'],already_committed=True,
                absolute_distance=abs(p-q),signed_distance=p-q,matched_control=match,matched_error=m,
                max_attention_control_group=('low_quartile' if p in low else None),**attention_rows[p]))
    return allrows


def dist_row(lp,y):
    v=lp.exp()
    finite=torch.isfinite(lp)
    t=lp.topk(2)
    return dict(p=float(v[y]),logp=float(lp[y]),top=int(t.indices[0]),rank=1+int((lp>lp[y]).sum()),
                eos=float(v[EOS]),entropy=-float((v[finite]*lp[finite]).sum()),
                margin=float(t.values.exp().diff().abs()[0]))


def current_target_risk(tok,special,row,lp,commit_plan,state,targets):
    active={pos:int(lp[pos].argmax()) for pos,v in enumerate(state) if v==MASK}
    after=state.copy()
    for i,t in zip(commit_plan['positions'],commit_plan['ids'],strict=True):
        after[i]=t
    events,flags=event_map(tok,special,state,after,active,targets)
    risk={q:dict(D1=sorted({e['kind'] for e in events['D1'] if q in e['first']+e['second']}),
                 D2=sorted({e['kind'] for e in events['D2'] if q in e['first']+e['second']})) for q in targets}
    return risk,events['roundtrip_invalid']


def probe(model,prompt,geom,row,frozen,lp0,mask,targets):
    by_p={}
    baseline={q:dist_row(lp0[q],int(lp0[q].argmax())) for q in targets}
    for p in sorted({r['j'] for r in frozen}):
        changed=row['before'].copy()
        changed[p]=MASK
        assert row['before'][p]!=MASK and sum(x!=y for x,y in zip(changed,row['before'],strict=True))==1
        fork=dict(row,before=changed,state_sha256=canonical_sha(changed))
        emb,probe_mask=before_embeddings(model,prompt,fork)
        assert int(probe_mask.sum())==int(mask.sum())+1
        altered,_,_,tm=evaluate(model,emb,geom,(),'D1_probe',observe=False)
        idx=[*targets,p]
        _,lp=score(altered[idx],probe_mask[idx])
        change={}
        for k,q in enumerate(targets):
            y=baseline[q]['top']
            base=baseline[q]
            result=dist_row(lp[k],y)
            non_eos0,keys=eos_distribution(lp0[q])
            non_eos_j,_=eos_distribution(lp[k])
            assert y!=EOS
            where=int((keys==y).nonzero().item())
            change[q]=dict(p_repeat_before=base['p'],p_repeat_after=result['p'],
                delta_p_repeat_pp=100*(base['p']-result['p']),support_logprob=base['logp']-result['logp'],
                support_without_eos=float(non_eos0[where]-non_eos_j[where]),top1_before=y,top1_after=result['top'],
                top1_flip=result['top']!=y,entropy_before=base['entropy'],entropy_after=result['entropy'],
                repeat_rank_before=base['rank'],repeat_rank_after=result['rank'],p_eos_before=base['eos'],p_eos_after=result['eos'],
                baseline_top1_margin=base['margin'],j_original_token_prediction=int(lp[-1].argmax()),
                j_original_token_probability=float(lp[-1,row['before'][p]].exp()),
                j_original_token_rank=1+int((lp[-1]>lp[-1,row['before'][p]]).sum()),
                probe_forward_seconds=tm['forward_seconds'])
        by_p[p]=change
    return [dict(**r,**by_p[r['j']][r['i']]) for r in frozen]


def d1_reference(model,prompt,geom,row,tok,special):
    queries=[q for q in (row['i'],row['normal']) if q is not None]
    _,mask,raw,obs,check=setup_reference(model,prompt,geom,row,queries)
    assert check['same_view_exact'],check
    _,lp0=score(raw,mask)
    plan=sample(lp0,mask,0,128,len(row['archive_positions']))
    passed=plan['positions']==row['archive_positions'] and plan['ids']==row['archive_ids']
    val=dict(case=row['case'],check=check,archived_plan_match=passed,local_plan=plan,
             archive_positions=row['archive_positions'],archive_ids=row['archive_ids'],
             archive_confidence_delta=max(abs(a-b) for a,b in zip(plan['confidence'],row['archive_confidence'],strict=True)),
             query_was_mask=row['before'][row['i']]==MASK,
             anchor_committed=row['anchor_commit'],query_committed=row['query_commit'])
    save(OUT/(row['case']+'_reference.json'),val)
    if not passed:
        if row['scope']=='supplement':
            return None
        raise AssertionError(val)
    assert all(row['before'][q]==MASK and q in plan['positions'] for q in queries)
    current_risk,invalid=current_target_risk(tok,special,row,lp0,plan,row['before'],queries)
    eligible={int(p) for p in row['lexical'] if row['before'][int(p)] not in special
              and int(p)<row['before'].index(EOS)}
    att={q:attention(obs,q,row['g0'],eligible) for q in queries}
    contexts,controls,low=choose(row,att[row['i']])
    cands=candidate_rows(row,contexts,controls,low,att)
    panel=[dict(case=row['case'],scope=row['scope'],i=q,condition='repeat' if q==row['i'] else 'normal',
                forward=row['forward'],native_candidate=int(lp0[q].argmax()),candidate_probability=float(lp0[q].max().exp()),
                candidate_source='current_V0',risk=current_risk[q],invalid_chunks=invalid,
                status='current_repeat_risk' if any(current_risk[q].values()) else
                       ('retrospective_mechanism_probe' if q==row['i'] else 'normal_control'))
           for q in queries]
    return cands,panel,lp0,mask,queries


def previous_signal(model,prompt,geom,row,tok,special):
    prior=row['trace'][0]
    assert prior['forward']==row['forward']-1 and prior['after']==row['before']
    state=prior['before']
    frozen=dict(row,before=state,state_sha256=canonical_sha(state))
    full,mask=before_embeddings(model,prompt,frozen)
    raw,_,_,tm=evaluate(model,full,geom,(),'D3_prior_signal',observe=False)
    _,lp=score(raw,mask)
    plan=sample(lp,mask,0,128,len(prior['positions']))
    passed=plan['positions']==prior['positions'] and plan['ids']==prior['proposed']
    risk,invalid=current_target_risk(tok,special,row,lp,plan,state,[row['i']])
    return dict(case=row['case'],forward=prior['forward'],passed_archive_plan=passed,
                target=row['i'],risk=risk[row['i']] if passed else None,invalid_chunks=invalid,
                then_top1=int(lp[row['i']].argmax()),target_already_committed=state[row['i']]!=MASK,
                forward_seconds=tm['forward_seconds'])


def support_gate(measured,policy):
    primary=[r for r in measured if r['scope']=='primary' and r['condition']=='repeat']
    candidates={}
    eligible={}
    for name in sorted({r['case'] for r in primary}):
        rows=[r for r in primary if r['case']==name]
        candidates[name]=[r['j'] for r in rows if r['support_logprob']>policy['require_two_primary_with_positive']]
        by_p={r['j']:r for r in rows}
        eligible[name]=[]
        for row in rows:
            match=by_p.get(row['matched_control'])
            if not match or not row['matched_error']['eligible']:
                continue
            gap=row['support_logprob']-match['support_logprob']
            if (row['support_logprob']>=policy['support_nats'] and gap>=policy['control_gap_nats'] and
                row['support_without_eos']>=policy['require_support_without_EOS_nats'] and
               (row['delta_p_repeat_pp']>=policy['minimum_probability_drop_pp'] or row['top1_flip'])):
                eligible[name].append(dict(j=row['j'],matched_control=match['j'],control_gap_nats=gap,
                                           support_nats=row['support_logprob']))
    positive=len(candidates)==2 and all(candidates.values())
    return dict(positive_primary=candidates,above_threshold=eligible,has_two_positive=positive,
                permits_native_preflight=bool(positive and any(eligible.values())),frozen_policy=policy)


def continue_from(model,prompt,geom,row,j=None):
    state=row['before'].copy()
    eos=state.index(EOS)
    if j is not None:
        assert state[j]!=MASK and j<eos
        state[j]=MASK
    initial=state.copy()
    remaining=row['steps']-row['forward']+1
    quota=model.get_num_transfer_tokens(torch.tensor([state],device=prompt.device).eq(MASK),remaining)[0].tolist()
    assert sum(quota)==state.count(MASK) and min(quota)>0 and MASK not in state[eos:]
    frames=[]
    start=time.perf_counter()
    for n,count in enumerate(quota,row['forward']):
        fork=dict(row,before=state,state_sha256=canonical_sha(state))
        x,mask=before_embeddings(model,prompt,fork)
        raw,_,_,_=evaluate(model,x,geom,(),'D2_native_replay' if j is None else 'D2_remask',observe=False,explicit=False)
        _,lp=score(raw,mask)
        chosen=sample(lp,mask,0,eos,count)
        before=state.copy()
        for p,val in zip(chosen['positions'],chosen['ids'],strict=True):
            state[p]=val
        frames.append(dict(forward=n,before=before,after=state.copy(),positions=chosen['positions'],
                           proposed=chosen['ids'],confidence=chosen['confidence']))
    assert all(state[p]==val for p,val in enumerate(initial) if val!=MASK)
    valid=state.index(EOS)==eos and MASK not in state
    return dict(j=j,quota=quota,initial=initial,trace=frames,final_ids=state,remaining_nfe=len(frames),
                generation_total_nfe=row['forward']-1+len(frames),generation_scope_valid=valid,
                old_j_restored=(state[j]==row['before'][j]) if j is not None else None,
                old_i_restored=state[row['i']]==row['query_commit']['id'],eos=state.index(EOS),
                remaining_masks=state.count(MASK),wall_seconds=time.perf_counter()-start)


def d2(model,contexts,support,gate,d1_seal):
    runs={}
    gate['d1_sha256']=d1_seal
    for name,promoted in gate['above_threshold'].items():
        if not gate['permits_native_preflight'] or not promoted:
            continue
        row,prompt,geom=contexts[name]
        base=continue_from(model,prompt,geom,row)
        true=[f for f in row['trace'] if f['forward']>=row['forward']]
        passed=base['generation_scope_valid'] and len(true)==len(base['trace']) and all(
            all(a[k]==b[k] for k in ('forward','before','after','positions','proposed'))
            for a,b in zip(base['trace'],true,strict=True))
        save(OUT/(name+'_D2_native.json'),dict(passed=passed,run=base))
        if not passed:
            runs[name]=dict(status='NOT_RUN',reason='remaining native state/commit chain mismatch')
            continue
        assert digest(OUT/'D1_support.json')==d1_seal
        pool=[r for r in support if r['case']==name and r['condition']=='repeat']
        pick={
            'Directed Support':max(promoted,key=lambda r:(r['support_nats'],-r['j']))['j'],
            'Attention-only':min(pool,key=lambda r:(r['attention_rank'],r['j']))['j'],
            'Low-confidence':min(pool,key=lambda r:(r['commit_confidence'],r['j']))['j'],
        }
        matched=next(r['matched_control'] for r in pool if r['j']==pick['Directed Support'])
        # Sample among all controls with the same preregistered matching requirement.
        admitted=[r['j'] for r in pool if r['selection_category']=='C4_matched_control' and
                  matched_error(row['i'],pick['Directed Support'],r['j'],row)['eligible']]
        assert matched in admitted
        pick['Matched Random']=min(admitted,key=lambda j:hashlib.sha256(f"E5D:0:{name}:{j}".encode()).digest())
        branches={}
        for p in sorted(set(pick.values())):
            branches[str(p)]=continue_from(model,prompt,geom,row,p)
        result=dict(status='MEASURED',baseline=base,picks=pick,branches=branches,
                    extra_offline_probe_forward=len({r['j'] for r in pool}),matching_pool=admitted)
        save(OUT/(name+'_D2.json'),result)
        runs[name]=dict(status='MEASURED',picks=pick,unique_interventions=len(branches))
    gate['d2_cases']=runs
    gate['status']='MEASURED' if any(x['status']=='MEASURED' for x in runs.values()) else 'NOT_RUN'
    return gate


@torch.inference_mode()
def main():
    OUT.mkdir(exist_ok=True)
    bundle=json.loads((HERE/'plan.json').read_bytes())
    assert digest(HERE/'plan.json')==json.loads((HERE/'seal.json').read_bytes())['plan_sha256']
    assert torch.cuda.device_count()==1
    torch.manual_seed(0)
    os.environ['LLADA_CONF_GEN_ONLY']='1'
    tokenizer,model,processor,_=load_pretrained_model(str(VIEW),None,'llava_llada',device_map='cuda:0',attn_implementation='sdpa')
    model.eval()
    assert next(model.parameters()).dtype==torch.float16 and model.model.config._attn_implementation=='sdpa'
    assert digest(VIEW/'tokenizer.json')==bundle['tokenizer_sha256']
    for key,src in [('live_original_sampler_sha256',inspect.unwrap(model.generate_with_embeds)),
                    ('live_original_forward_sha256',type(model.model))]:
        assert digest(Path(inspect.getfile(src)))==bundle['source_lock'][key]
    save(OUT/'environment.json',dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,
        transformers=transformers_version,dtype='float16',attention='sdpa',tokenizer_sha256=bundle['tokenizer_sha256']))
    tk=Tokenizer.from_file(str(VIEW/'tokenizer.json'))
    special=set(bundle['specials'])
    loaded={}
    def prep(row):
        name=row['image']
        if name not in loaded:
            input_row=dict(row,expanded_prompt_tokens=row['g0'])
            if input_row['source_vision'] is None:
                del input_row['source_vision']
            embed,vision=image_inputs(model,tokenizer,processor,input_row)
            loaded[name]=embed,dict(g0=row['g0'],length=row['g0']+128,vision=vision)
        return loaded[name]
    for row in bundle['d0']:
        prompt,geom=prep(row)
        result=d0(model,prompt,geom,row)
        save(OUT/(f"D0-{row['case']}-{row['forward']}.json"),result)
        print('D0',row['case'],row['forward'],flush=True)
    ordered=sorted(bundle['states'],key=lambda r:r['scope']!='primary')
    measured=[]
    targets=[]
    contexts={}
    frozen_by_case={}
    for row in ordered:
        prompt,geom=prep(row)
        ref=d1_reference(model,prompt,geom,row,tk,special)
        if ref is not None:
            frozen,panel,lp0,mask,queries=ref
            contexts[row['case']]=row,prompt,geom
            frozen_by_case[row['case']]=frozen,lp0,mask,queries
            targets.extend(panel)
    save(OUT/'D1_candidates.json',dict(rows=[r for item in frozen_by_case.values() for r in item[0]],targets=targets))
    candidate_sha=digest(OUT/'D1_candidates.json')
    print('D1 candidates sealed',candidate_sha,flush=True)
    for row in ordered:
        name=row['case']
        if name not in frozen_by_case:
            continue
        assert digest(OUT/'D1_candidates.json')==candidate_sha
        _,prompt,geom=contexts[name]
        frozen,lp,mask,queries=frozen_by_case[name]
        effect=probe(model,prompt,geom,row,frozen,lp,mask,queries)
        save(OUT/(name+'_D1.json'),dict(candidate_sha256=candidate_sha,effects=effect))
        measured.extend(effect)
        print('D1',name,len(effect),flush=True)
    save(OUT/'D1_support.json',dict(candidate_sha256=candidate_sha,rows=measured))
    gate=support_gate(measured,bundle['policy']['d2'])
    gate['d1_sha256']=digest(OUT/'D1_support.json')
    save(OUT/'D2_gate_preflight.json',gate)
    signals=[]
    for row in ordered:
        if row['scope']=='primary':
            _,prompt,geom=contexts[row['case']]
            signals.append(previous_signal(model,prompt,geom,row,tk,special))
    save(OUT/'prior_signal.json',signals)
    verdict=d2(model,contexts,measured,gate,gate['d1_sha256'])
    save(OUT/'D2_gate.json',verdict)
    save(OUT/'complete.json',dict(d0_states=len(bundle['d0']),d1_states=len(contexts),
        image_preparations=len(loaded),counts=dict(COUNTS),actual_forward=sum(COUNTS.values()),
        peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        if OUT.is_dir():
            save(OUT/'failed.json',dict(error=repr(exc),counts=dict(COUNTS)))
        raise
