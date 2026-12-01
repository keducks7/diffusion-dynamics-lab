"""Execute sealed E11 reference interventions using the audited E10 FP16 core."""
from contextlib import contextmanager
import json
from pathlib import Path
from statistics import mean
import time

import torch

from attention_e5 import probability_rows
from base_worker import Engine, Unable, js, save
from ebr_runtime import MASK, EOS, canonical_sha, digest, tensor_sha
from repair_core_executed import full_forward_isolation
from runtime_e8 import BASE, load, prefill

LAYERS={0,7,15,23,27}


@contextmanager
def observe(s,x,geom,rows):
    f=torch.nn.functional
    native=f.scaled_dot_product_attention
    g=geom['g0']
    target=s['B']
    lo=max(0,target[0]-8)
    hi=min(len(x)-1,target[-1]+9)
    omit=set(target+s['A']+(s['C'] or []))
    regions={
        'image':list(range(geom['vision_start'],geom['vision_end'])),
        'reference':[g+p for p in s['A']],
        'ordinary_matched':[g+p for p in s['C'] or []],
        'ordinary_local_visible':[g+p for p in range(lo,hi) if p not in omit and x[p]!=MASK],
    }
    layer=-1

    def passthrough(q,k,v,*args,**kw):
        nonlocal layer
        layer+=1
        result=native(q,k,v,*args,**kw)
        if layer not in LAYERS:
            return result
        m=kw.get('attn_mask',args[0] if args else None)
        assert not kw.get('is_causal',args[2] if len(args)>2 else False)
        assert kw.get('dropout_p',args[1] if len(args)>1 else 0)==0
        assert q.shape[-2]==k.shape[-2]==g+len(x)
        p,a=probability_rows(torch,q,k,m,[g+j for j in target],kw.get('scale'),kw.get('enable_gqa',False))
        v={}
        for key,indices in regions.items():
            if not indices:
                v[key]=dict(keys=0,mass=None,density=None,access_mean=None)
            else:
                mass=float(p[:,:,indices].sum(-1).mean())
                v[key]=dict(keys=len(indices),mass=mass,density=mass/len(indices),
                            access_mean=float(a[:,:,indices].sum(-1).float().mean()),
                            masks=sum(j>=g and x[j-g]==MASK for j in indices))
        rows.append(dict(layer=layer,query_count=len(target),head_count=p.shape[0],regions=v))
        return result

    f.scaled_dot_product_attention=passthrough
    try:
        yield
        assert rows
    finally:
        f.scaled_dot_product_attention=native


def masked(x,coords):
    y=x.copy()
    for p in coords:
        assert y[p] not in (MASK,EOS)
        y[p]=MASK
    return y


def probe(e,s,x,geom,cost,pin=False):
    att=[]
    with observe(s,x,geom,att):
        raw,actual=e.raw(x,cost,pin)
    assert actual
    return raw,att


def validate_native(e,s,geom):
    x=s['state'].copy()
    checks=[]
    raw0=None
    obs0=None
    for i,expected in enumerate(s['native']):
        assert expected['before']==x
        if i==0:
            raw,obs0=probe(e,s,x,geom,'native_validation')
            raw0=raw
        else:
            raw,_=e.raw(x,'native_validation')
        d=e.prob(raw,x,native=True)
        k=len(expected['positions'])
        pos,vals,prob,after=e.propose(x,d,k,native=True)
        checks.append(dict(forward=expected['forward'],state_sha256=canonical_sha(x),
            positions_exact=pos==expected['positions'],ids_exact=vals==expected['proposed'],
            after_exact=after==expected['after'],
            max_commit_probability_gap=max(abs(a-b) for a,b in zip(prob,expected['commit_confidence'],strict=True))))
        if not all(checks[-1][z] for z in ('positions_exact','ids_exact','after_exact')):
            return dict(status='NOT_RUN_native_mismatch',checks=checks),None,None
        x=after
    return dict(status='PASS' if x==s['orig'] else 'NOT_RUN_native_final_mismatch',
                exact_final_ids=x==s['orig'],checks=checks),raw0,obs0


def validate_archive(s,details):
    archive=s['first_diag']
    if isinstance(archive,list):
        expected={r['pos']:(r['original_probability'],r['top5_ids']) for r in archive}
    else:
        expected={int(p):(r['old_probability'],r['topk_ids']) for p,r in archive.items()}
    assert set(expected)==set(details)
    diff=max(abs(d['old_probability']-expected[k][0]) for k,d in details.items())
    same=all(d['topk_ids']==expected[k][1] for k,d in details.items())
    return dict(all_top5_exact=same,largest_old_probability_delta=diff,passed=same and diff<=1e-10)


def comparisons(e,s,geom,native,obs,threshold):
    arms={}
    old={p:s['state'][p] for p in s['B']}
    positions=s['B']
    lp={}
    for arm,coords in [('B0',[]),('B1',positions),('B2',positions+s['A']),('B3',positions+(s['C'] or []))]:
        if arm=='B3' and s['C'] is None:
            continue
        x=masked(s['state'],coords)
        if arm=='B0':
            raw,att=native,obs
        else:
            raw,att=probe(e,s,x,geom,'B_first_diagnostic',pin=True)
        d=e.prob(raw,x,native=arm=='B0')
        arms[arm]=dict(state_sha256=canonical_sha(x),probed_positions=positions,mask_positions=coords,
                    mask_count=x.count(MASK),target_slot_was_mask=arm!='B0',attention=att,
                    positions=e.detail(d,positions,old))
        lp[arm]=d[0][positions]
    audit=validate_archive(s,arms['B1']['positions'])
    def mean_old(arm):
        return mean(d['old_probability'] for d in arms[arm]['positions'].values())
    effect=mean_old('B3')-mean_old('B2') if 'B3' in arms else None
    reduction=mean_old('B1')-mean_old('B2')
    for arm,record in arms.items():
        for i,pos in enumerate(positions):
            row=record['positions'][pos]
            row['top1_changed_vs_target_only']=row['top1']!=arms['B1']['positions'][pos]['top1']
            if arm!='B0':
                row['js_vs_target_only']=js(lp[arm][i],lp['B1'][i])
                if 'B3' in arms:
                    row['js_vs_matched_normal']=js(lp[arm][i],lp['B3'][i])
            if arm=='B2' and 'B3' in arms:
                row['reference_specific_effect']=arms['B3']['positions'][pos]['old_probability']-row['old_probability']
    return dict(arms=arms,status='MEASURED' if audit['passed'] else 'NOT_RUN_B1_archive_mismatch',archive_B1=audit,
                reference_specific_effect=effect,reference_reduction_vs_target_only=reduction,
                gate_C=audit['passed'] and effect is not None and effect>threshold and reduction>threshold)


def continue_arm(e,s,name,secondary,asym,q,facts):
    target=s['B']
    x=masked(s['state'],target+secondary)
    isolated=set(secondary) if asym else set()
    saved={p:s['state'][p] for p in secondary}
    assert x.count(MASK)==sum(q)+len(isolated)
    assert len(q)==s['limit']-s['forward']
    if asym and not facts['asym_can_finish_before_last']:
        return dict(name=name,status='NOT_FEASIBLE_CPU_capacity',frames=[],quota=q)
    raw_first=canonical_sha(x)
    old={p:s['state'][p] for p in target}
    ts=time.perf_counter()
    frames=[]
    release=None
    for f,quota in enumerate(q,s['forward']+1):
        assert x.count(MASK)-len(isolated)==sum(q[f-s['forward']-1:])
        raw,actual=e.raw(x,'C_native_budget')
        d=e.prob(raw,x)
        watch=e.detail(d,[p for p in target if x[p]==MASK],old)
        try:
            choice,ids,conf,after_model=e.propose(x,d,quota,isolated)
        except Unable as exc:
            return dict(name=name,status='NOT_FEASIBLE_ranking_capacity',reason=str(exc),frames=frames,quota=q)
        restored=[]
        after=after_model.copy()
        isolation_before=sorted(isolated)
        if isolated and all(after_model[p]!=MASK for p in target) and f<s['limit']:
            release=f
            for p in isolation_before:
                assert after[p]==MASK
                after[p]=saved[p]
                restored.append([p,saved[p]])
            isolated.clear()
        frame=dict(forward=f,before=x,after_model=after_model,after=after,positions=choice,ids=ids,
                   confidence=conf,watched=watch,quota=quota,actual_forward=actual,
                   isolated_before=isolation_before,isolated_after=sorted(isolated),explicit_restore=restored,
                   target_masks_before=[p for p in target if x[p]==MASK],
                   normal_masks_before=x.count(MASK)-len(isolation_before),
                   target_masks_after=[p for p in target if after[p]==MASK],
                   untouched_natural_context_commits=[[p,v] for p,v in zip(choice,ids,strict=True) if p not in target and p not in secondary],
                   target_positions=target,secondary_positions=secondary)
        frames.append(frame)
        x=after
    if asym and isolated:
        return dict(name=name,status='NOT_FEASIBLE_no_forward_after_explicit_restore',frames=frames,quota=q,
                    remaining_masks=x.count(MASK),logical_nfe=s['limit'],seconds=time.perf_counter()-ts,
                    reason='Natural confidence ranking did not finish B before the last Forward. No forced late recovery.')
    assert x[-1]==EOS and EOS not in x[:-1] and MASK not in x
    assert not asym or release is not None
    return dict(name=name,status='MEASURED',frames=frames,quota=q,logical_nfe=s['limit'],final_ids=x,
                natural_commits=sum(q),explicit_restore_count=len(secondary) if asym else 0,
                release_forward=release,init_sha256=raw_first,seconds=time.perf_counter()-ts)


@torch.inference_mode()
def main():
    Path('run').mkdir(exist_ok=False)
    path=BASE/'plan.json'
    plan=json.loads(path.read_text())
    assert digest(path)==json.loads((BASE/'seal.json').read_text())['plan_sha256']
    tok,m,proc=load(plan)
    record={}
    gated=[]
    active=None
    def record_cost(case,engine):
        record[case]=dict(calls=dict(engine.calls),shares=dict(engine.shares),model_seconds=dict(engine.elapsed))

    try:
        with full_forward_isolation(m):
            for s in plan['states']:
                active=s['case']
                pp,geom=prefill(m,tok,proc,s)
                assert s['expanded_prompt_tokens']==geom['g0']
                assert s['state_sha256']==canonical_sha(s['state'])
                if s['from_e5e']:
                    proof=s['from_e5e']
                    assert geom['prompt_embedding_sha256']==proof['prompt_image_embedding_sha256']
                    assert tensor_sha(torch.arange(pp.shape[1]+s['gen_len'],device=pp.device)[None])==proof['absolute_position_ids_sha256']
                e=Engine(m,tok,pp)
                val,b0,att=validate_native(e,s,geom)
                save(f'{active}_validation.json',dict(val,case=active,geometry=geom,state_sha256=s['state_sha256']))
                print(active,'native',val['status'],flush=True)
                if val['status']=='PASS':
                    result=comparisons(e,s,geom,b0,att,plan['gate']['numerical_tolerance'])
                    save(f'{active}_B.json',result)
                    print(active,'B',result['status'],result['reference_specific_effect'],result['gate_C'],flush=True)
                    if result['gate_C']:
                        # Keep the exact prompt and initial logits for the
                        # gated continuation without keeping them on the GPU.
                        e.p=e.p.cpu()
                        gated.append((s,e))
                    else:
                        save(f'{active}_C.json',dict(status='NOT_RUN_gate_or_control',arms=[]))
                else:
                    save(f'{active}_C.json',dict(status='NOT_RUN_native_validation',arms=[]))
                record_cost(active,e)
                del b0,att,e,pp
            save('B_stage_finished.json',dict(states_examined=list(record),passed_C_gate=[s['case'] for s,_ in gated]))
            for s,e in gated:
                active=s['case']
                e.p=e.p.to(next(m.parameters()).device)
                h=s['archive_C0']
                assert h['frames'][0]['before']==masked(s['state'],s['B']) and h['logical_nfe']==s['limit']
                chosen=[dict(h,name='C0',status='REUSED_EXACT_HISTORY')]
                f=s['feasibility']
                for name,sid,asym in [('C1','A',False),('C2','C',False),('C3','A',True),('C4','C',True)]:
                    branch=continue_arm(e,s,name,s[sid],asym,f['matched_asym_natural' if asym else 'matched_joint'],f)
                    chosen.append(branch)
                    record_cost(active,e)
                    save(f'{active}_C.json',dict(status='EXECUTED' if len(chosen)==5 else 'PARTIAL',arms=chosen))
                    print(active,name,branch['status'],flush=True)
                e.p=e.p.cpu()
                e.memo.clear()
        save('complete.json',dict(cases=record,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                                  actual_calls=sum(sum(x['calls'].values()) for x in record.values())))
    except Exception as exc:
        save('failed.json',dict(error=repr(exc),case=active,prior_counts=record))
        raise


if __name__=='__main__':
    main()
