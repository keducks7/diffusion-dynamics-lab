"""Validate a native fixed-state reference, then execute the sealed small panel."""
from collections import Counter
from contextlib import contextmanager, nullcontext
import hashlib
import inspect
import json
import linecache
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import __version__ as transformers_version

from attention import probability_rows
from legacy import BANNED, EOS, MASK, VIEW, Tokenizer, digest, event_map, js, load_pretrained_model, save
from block_worker import image_inputs

HERE=Path(__file__).resolve().parent
OUT=HERE/'run'
COUNTS=Counter()
LAYERS=(0,8,16,24,31)


def tensor_sha(value):
    return hashlib.sha256(value.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def score(raw,masked):
    z=raw.double().clone()
    for token in BANNED:
        z[masked,token]=-torch.inf
    lp=z.log_softmax(-1)
    return z,lp


def sample(lp,mask,lo,hi,k):
    c,ids=lp.max(-1)
    c=c.exp()
    legal=mask.clone()
    legal[:lo]=False
    legal[hi:]=False
    assert int(legal.sum())>=k
    positions=sorted(torch.topk(c.masked_fill(~legal,-torch.inf),k).indices.tolist())
    return dict(positions=positions,ids=ids[positions].tolist(),confidence=c[positions].tolist())


class EndAfterPlan(Exception):
    pass


def native_first(model,prompt,g0):
    """Observe the actual sampler just before its very first in-place commit."""
    frame_data={}
    captured=[]
    gen=inspect.unwrap(model.generate_with_embeds)
    code=gen.__code__

    def dispatch(frame,event,_):
        if frame.f_code is not code:
            return None
        if event=='line':
            source=linecache.getline(code.co_filename,frame.f_lineno).strip()
            if source.startswith('x_embeds[transfer_index] ='):
                obj=frame.f_locals
                assert obj['num_block']==0 and obj['i']==0
                assert obj['temperature']==0. and obj['ctev_mode']=='off' and obj['cfg_scale']==0.
                assert torch.equal(obj['inputs_embeds'],prompt)
                assert obj['x'][0,g0:].eq(MASK).all()
                frame_data.update(mask=obj['mask_index'][0,g0:].clone(),input_sha=tensor_sha(obj['x_embeds']),
                    native_logits=obj['logits'][0,g0:].clone(),candidates=obj['x0'][0,g0:].clone(),
                    confidences=obj['x0_p'][0,g0:].clone(),
                    chosen=obj['transfer_index'][0,g0:].nonzero().flatten().tolist())
                raise EndAfterPlan()
        return dispatch

    handle=model.lm_head.register_forward_hook(lambda m,inps,result:captured.append(result[0,g0:].clone()))
    assert sys.gettrace() is None
    try:
        COUNTS['native_first']+=1
        sys.settrace(dispatch)
        model.generate_with_embeds(prompt,steps=32,gen_length=128,block_length=32,temperature=0.)
    except EndAfterPlan:
        pass
    finally:
        sys.settrace(None)
        handle.remove()
    assert len(captured)==1 and frame_data
    return captured[0],frame_data


@contextmanager
def visibility(positions,hide_queries,hide_keys,geometry):
    """Patch only selected SDPA entries, capture post-RoPE probability summaries."""
    prior=F.scaled_dot_product_attention
    snapshots=[]
    layers=[]
    q_total=geometry['length']
    g0=geometry['g0']
    vision_lo,vision_hi=geometry['vision']
    q0=[g0+i for i in positions]
    hidden_rows=[g0+i for i in hide_queries]
    hidden_cols=[g0+i for i in hide_keys]
    q_idx=torch.tensor(hidden_rows,device='cuda',dtype=torch.long)
    k_idx=torch.tensor(hidden_cols,device='cuda',dtype=torch.long)

    def intercept(q,k,v,attn_mask=None,dropout_p=0.,is_causal=False,**kwargs):
        lid=len(layers)
        assert q.shape[-2]==k.shape[-2]==q_total and not is_causal and dropout_p==0.
        assert attn_mask is not None and attn_mask.shape==(1,1,q_total,q_total)
        assert attn_mask.dtype==q.dtype and not torch.count_nonzero(attn_mask)
        original=attn_mask
        if hidden_rows and hidden_cols:
            attn_mask=attn_mask.clone()
            attn_mask[0,0,q_idx[:,None],k_idx[None,:]]=-torch.inf
            assert attn_mask.stride()==original.stride()
            assert int(torch.count_nonzero(attn_mask))==len(hidden_rows)*len(hidden_cols)
            assert bool(torch.isneginf(attn_mask[0,0,q_idx[:,None],k_idx[None,:]]).all())
        layers.append(dict(layer=lid,query_rows=q.shape[-2],key_rows=k.shape[-2],
                           mask_dtype=str(attn_mask.dtype),removed_direct_links=len(hidden_rows)*len(hidden_cols)))
        result=prior(q,k,v,attn_mask=attn_mask,dropout_p=dropout_p,is_causal=is_causal,**kwargs)
        if lid in LAYERS and positions:
            prob,allowed=probability_rows(torch,q,k,attn_mask,q0,kwargs.get('scale'),kwargs.get('enable_gqa',False))
            for index,pos in enumerate(positions):
                expected=set(hidden_cols) if pos in hide_queries else set()
                assert set((~allowed[0,index]).nonzero().flatten().tolist())==expected
                assert torch.equal(allowed[:,index],allowed[0,index].expand_as(allowed[:,index]))
                snapshots.append(dict(layer=lid,pos=pos,prob=prob[:,index],visible=allowed[0,index],
                                      image=(vision_lo,vision_hi)))
        return result

    F.scaled_dot_product_attention=intercept
    try:
        yield snapshots,layers
    finally:
        F.scaled_dot_product_attention=prior
    assert len(layers)==32


def evaluate(model,embeds,geometry,positions,view,hide_queries=(),hide_keys=(),observe=True,explicit=True):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    COUNTS[view]+=1
    start=time.perf_counter()
    obs=visibility(positions,hide_queries,hide_keys,geometry) if observe else nullcontext(([],[]))
    profile=torch.autograd.profiler.profile(use_cuda=False) if observe else nullcontext()
    ids=torch.arange(geometry['length'],device=embeds.device)[None]
    with profile as prof, obs as (rows,layers), torch.autocast('cuda',dtype=torch.float16):
        kwargs=dict(position_ids=ids,use_cache=False) if explicit else {}
        h=model.model(inputs_embeds=embeds,output_hidden_states=False,**kwargs)[0]
        raw=model.lm_head(h)[0,geometry['g0']:].clone()
    torch.cuda.synchronize()
    backend={}
    if observe:
        backend=dict(Counter(e.name for e in prof.function_events
                        if e.name.startswith('aten::_scaled_dot_product_') and not e.name.endswith('_backward')))
        assert sum(backend.values())==32,backend
    return raw,rows,layers,dict(forward_seconds=time.perf_counter()-start,kernels=backend)


def max_abs(a,b):
    return float((a.float()-b.float()).abs().max())


def before_embeddings(model,prompt,row):
    assert canonical_sha(row['before'])==row['state_sha256']
    ids=torch.tensor(row['before'],device=prompt.device)
    g0=row['g0']
    full=torch.cat((prompt,model.model.embed_tokens(ids[None])),1)
    mask_embed=model.model.embed_tokens(torch.tensor([MASK],device=prompt.device))
    mask=torch.all(torch.abs(full[0,g0:]-mask_embed)<1e-5,dim=-1)
    assert torch.equal(ids==MASK,mask)
    return full,mask


def validate_first(model,prompt,geometry,row,old_worker_report):
    reference,native=native_first(model,prompt,row['g0'])
    full,mask=before_embeddings(model,prompt,row)
    assert native['input_sha']==tensor_sha(full)
    raw,_,layers,telemetry=evaluate(model,full,geometry,row['archive_positions'],'r0_observed')
    plain,_,_,_=evaluate(model,full,geometry,(),'r0_repeat_plain',observe=False,explicit=False)
    filtered,lp=score(raw,mask)
    plan=sample(lp,mask,0,32,4)
    assert torch.equal(mask,native['mask'])
    assert native['native_logits'].dtype==torch.float32
    # The sampler has already replaced every out-of-block x0_p with -inf.
    # Compare confidence on the actual eligible rows, retain everything in NPZ.
    assert torch.isneginf(native['confidences'][32:]).all()
    p_delta=float((native['confidences'][:32]-lp[:32].max(-1).values.exp()).abs().max())
    archive=row['archive_confidence']
    raw_probs=raw.double().log_softmax(-1).exp()
    report=[]
    for p,arc,arch_id in zip(row['archive_positions'],archive,row['archive_ids'],strict=True):
        values,ids=raw[p].topk(2)
        filter_values,filter_ids=filtered[p].topk(2)
        report.append(dict(pos=p,absolute_pos=row['g0']+p,archived_id=arch_id,
            raw_logit=float(raw[p,arch_id]),old_id=int(row['before'][p]),
            old_raw_logit=float(raw[p,row['before'][p]]),top1=int(ids[0]),top2=int(ids[1]),
            raw_margin=float(values[0].float()-values[1].float()),filtered_top1=int(filter_ids[0]),
            filtered_top2=int(filter_ids[1]),filtered_margin=float(filter_values[0]-filter_values[1]),
            full_vocab_probability=float(raw_probs[p,arch_id]),sampler_probability=float(lp[p,arch_id].exp()),
            native_sampler_probability=float(native['confidences'][p]),archived_probability=arc,
            abs_archive_delta=abs(float(lp[p,arch_id].exp())-arc),
            absolute_probability_definition_delta=abs(float(raw_probs[p,arch_id])-float(lp[p,arch_id].exp()))))
    np.savez_compressed(OUT/'r0_generation_logits.npz',raw=raw.cpu().numpy(),
        native_raw=reference.cpu().numpy(),all_native_candidate_ids=native['candidates'].cpu().numpy(),
        native_confidences_after_scope=native['confidences'].cpu().numpy(),
        absolute_positions=np.arange(row['g0'],row['g0']+128))
    save(OUT/'r0_probabilities.json',report)
    checks=dict(native_raw_exact=torch.equal(reference,raw),same_view_repeat_exact=torch.equal(plain,raw),
        native_filtered_logits_exact=torch.equal(native['native_logits'],filtered.float()),
        all_candidate_ids_exact=torch.equal(native['candidates'],lp.argmax(-1)),native_probability_max_delta=p_delta,
        commit_positions_match_native_plan=native['chosen']==plan['positions'],
        commit_positions_match_archive=native['chosen']==row['archive_positions'],
        commit_ids_match_archive=native['candidates'][native['chosen']].tolist()==row['archive_ids'],
        image_embedding_sha256=tensor_sha(prompt),full_embedding_sha256=native['input_sha'],
        absolute_position_ids_sha256=tensor_sha(torch.arange(geometry['length'],device=full.device)[None]),
        native_vs_diagnostic_max_abs_logit=max_abs(reference,raw),same_view_max_abs_logit=max_abs(plain,raw),
        max_archive_delta=max(r['abs_archive_delta'] for r in report),
        max_probability_definition_delta=max(r['absolute_probability_definition_delta'] for r in report),
        old_worker_report=old_worker_report,kernels=telemetry['kernels'],layers=len(layers))
    checks['archive_equivalence']=checks['commit_positions_match_archive'] and checks['commit_ids_match_archive'] and checks['max_archive_delta']<.003
    checks['paired_native_reference_passed']=all(checks[k] for k in
        ('native_raw_exact','same_view_repeat_exact','native_filtered_logits_exact','all_candidate_ids_exact',
         'commit_positions_match_native_plan')) and p_delta<1e-14
    save(OUT/'r0_validation.json',checks)
    return checks


def metric(rows,risk_groups):
    output=[]
    for row in rows:
        keys=risk_groups.get(row['pos'],{})
        prob,visible=row['prob'],row['visible']
        image=tuple(range(*row['image']))
        for group,inds in dict(image=image,**keys).items():
            available=[k for k in inds if bool(visible[k])]
            total=int(visible.sum())
            for head in range(prob.shape[0]):
                mass=float(prob[head,available].sum()) if available else None
                output.append(dict(layer=row['layer'],head=head,pos=row['pos'],region=group,
                    key_count=len(inds),visible_key_count=len(available),all_visible_keys=total,
                    available_mass=mass,region_mass=float(prob[head,list(inds)].sum()) if inds else None,
                    density=mass/len(available) if available else None,
                    enrichment=mass*total/len(available) if available else None))
    return output


def probability_stats(base,current,original,candidate):
    aa=base.exp()
    bb=current.exp()
    live=aa>0
    return dict(p_old_V0=float(aa[original]),p_old_view=float(bb[original]),old_is_mask=original==MASK,
        top1_V0=int(aa.argmax()),top1_view=int(bb.argmax()),confidence_V0=float(aa.max()),confidence_view=float(bb.max()),
        top1_flip=int(aa.argmax())!=int(bb.argmax()),entropy_V0=-float((aa[live]*base[live]).sum()),
        entropy_view=-float((bb[bb>0]*current[bb>0]).sum()),js_nats=js(aa,bb),
        kl_nats=float((aa[live]*(base[live]-current[live])).sum()),
        candidate_id=candidate,logp_candidate_V0=float(base[candidate]),logp_candidate_view=float(current[candidate]),
        delta_logp_candidate=float(base[candidate]-current[candidate]))


def setup_reference(model,prompt,geometry,row,positions):
    full,mask=before_embeddings(model,prompt,row)
    raw,obs,audit,timing=evaluate(model,full,geometry,positions,'panel_V0')
    again,_,_,_=evaluate(model,full,geometry,(),'panel_V0_repeat_plain',observe=False,explicit=False)
    check=dict(case=row['case'],forward=row['forward'],block_size=row['block_size'],state_sha256=row['state_sha256'],
               same_view_exact=torch.equal(raw,again),same_view_max_abs_logit=max_abs(raw,again),
               position_ids_sha256=tensor_sha(torch.arange(geometry['length'],device=full.device)[None]),
               full_embedding_sha256=tensor_sha(full),image_embedding_sha256=tensor_sha(prompt),
               g0=row['g0'],vision_span=geometry['vision'],layers=audit,V0_timing=timing)
    return full,mask,raw,obs,check


def same_dispatch(reference,view):
    assert view['kernels']==reference['kernels'],(reference,view)


def panel_b(model,prompt,geometry,row,tok,special):
    lo=row['block']*32
    hi=lo+32
    # Collect all currently legal active queries before ranking, then use only local native top-4.
    pos=[i for i in range(lo,hi) if row['before'][i]==MASK]
    full,mask,raw,o0,check=setup_reference(model,prompt,geometry,row,pos)
    assert check['same_view_exact'],check
    _,lp0=score(raw,mask)
    plan=sample(lp0,mask,lo,hi,len(row['archive_positions']))
    positions=plan['positions']
    check['archive_plan_match']=positions==row['archive_positions'] and plan['ids']==row['archive_ids']
    check['local_plan']=plan
    check['archive_plan']=dict(positions=row['archive_positions'],ids=row['archive_ids'])
    future=list(range(hi,128))
    assert all(row['before'][p]==MASK for p in future)
    edited,o1,audit,timing=evaluate(model,full,geometry,positions,'B32_V1',range(lo,hi),future)
    same_dispatch(check['V0_timing'],timing)
    check.update(V1_timing=timing,V1_layers=audit,V1_identity=torch.equal(raw,edited),
                 V1_max_abs_logit=max_abs(raw,edited),future_keys=len(future))
    if not future:
        assert check['V1_identity'],check
    _,lp1=score(edited,mask)
    check['hypothetical_view_plan']=sample(lp1,mask,lo,hi,len(positions))
    after=row['before'].copy()
    for p,t in zip(positions,plan['ids'],strict=True):
        after[p]=t
    events,flags=event_map(tok,special,row['before'],after,{p:int(lp0[p].argmax()) for p in pos},positions)
    groups={p:dict(future=[row['g0']+k for k in future],
        cross_copy=sorted({row['g0']+i for event in flags[p]
            for i in (event['second'] if p in event['first'] else event['first'])
            if row['before'][i] not in special})) for p in positions}
    info=[]
    for p in positions:
        candidate=int(lp0[p].argmax())
        kinds=sorted({e['kind'] for e in flags[p]})
        info.append(dict(pos=p,view='V1_future',candidate_source='current V0',risk_kinds=kinds,
            risk_predicted=sorted({e['kind'] for e in events['D1'] if p in e['first']+e['second']}),
            risk_planned=sorted({e['kind'] for e in events['D2'] if p in e['first']+e['second']}),
            delta_logp_repeat=float(lp0[p,candidate]-lp1[p,candidate]) if kinds else None,
            raw_logit_max_abs=max_abs(raw[p],edited[p]),**probability_stats(lp0[p],lp1[p],MASK,candidate)))
    attention=[dict(view=name,**m) for name,rows in (('V0',[r for r in o0 if r['pos'] in positions]),('V1_future',o1))
               for m in metric(rows,groups)]
    return dict(control=check,effects=info,attention=attention,events=events)


def panel_a(model,prompt,geometry,row):
    q=row['query']
    full,mask,raw,o0,check=setup_reference(model,prompt,geometry,row,[q])
    assert check['same_view_exact'],check
    _,lp0=score(raw,mask)
    plan=sample(lp0,mask,0,128,len(row['archive_positions']))
    check['archive_plan_match']=plan['positions']==row['archive_positions'] and plan['ids']==row['archive_ids']
    check['local_plan']=plan
    check['archive_plan']=dict(positions=row['archive_positions'],ids=row['archive_ids'])
    assert q in plan['positions'],check
    copy,normal=row['copy_keys'],row['normal_keys']
    assert [abs(k-q) for k in copy]==[abs(k-q) for k in normal]
    assert all(not mask[k] for k in copy+normal)
    groups={q:{name:[row['g0']+k for k in keys] for name,keys in (('cross_copy',copy),('ordinary_matched',normal))}}
    info=[]
    attention=[dict(view='V0',**m) for m in metric(o0,groups)]
    candidate=int(lp0[q].argmax())
    for name,keys in (('V1_cross_copy',copy),('V1_ordinary_matched',normal)):
        edited,o1,audit,timing=evaluate(model,full,geometry,[q],name,[q],keys)
        same_dispatch(check['V0_timing'],timing)
        check[name]=dict(timing=timing,layers=audit,masked_keys=keys)
        _,lp1=score(edited,mask)
        info.append(dict(pos=q,view=name,candidate_source='current V0; retrospective cross-copy region',
            risk_kinds=None,risk_predicted=None,risk_planned=None,delta_logp_repeat=None,
            raw_logit_max_abs=max_abs(raw[q],edited[q]),**probability_stats(lp0[q],lp1[q],MASK,candidate)))
        attention.extend(dict(view=name,**m) for m in metric(o1,groups))
    return dict(control=check,effects=info,attention=attention)


@torch.inference_mode()
def main():
    OUT.mkdir(exist_ok=True)
    bundle=json.loads((HERE/'plan.json').read_bytes())
    assert digest(HERE/'plan.json')==json.loads((HERE/'seal.json').read_bytes())['plan_sha256']
    assert torch.cuda.device_count()==1
    torch.manual_seed(0)
    os.environ['LLADA_CONF_GEN_ONLY']='1'
    tokenizer,model,image_processor,_=load_pretrained_model(str(VIEW),None,'llava_llada',device_map='cuda:0',attn_implementation='sdpa')
    model.eval()
    assert model.model.config._attn_implementation=='sdpa'
    assert next(model.parameters()).dtype==torch.float16
    assert tokenizer.convert_tokens_to_ids('<|eot_id|>')==EOS
    assert digest(VIEW/'tokenizer.json')==bundle['tokenizer_sha256']
    for name,src in [('live_original_sampler_sha256',inspect.unwrap(model.generate_with_embeds)),
                     ('live_original_forward_sha256',type(model.model))]:
        assert digest(Path(inspect.getfile(src)))==bundle['source_lock'][name],name
    cls=type(image_processor)
    environment=dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,
        transformers=transformers_version,python=sys.version,dtype=str(next(model.parameters()).dtype),
        sdpa=model.model.config._attn_implementation,weights_view=str(VIEW),tokenizer_sha256=bundle['tokenizer_sha256'],
        preprocessing_class=f'{cls.__module__}.{cls.__name__}',preprocessing_source_sha256=digest(Path(inspect.getfile(cls))),
        preprocessing_config=vars(image_processor))
    save(OUT/'environment.json',environment)
    tok=Tokenizer.from_file(str(VIEW/'tokenizer.json'))
    special=set(bundle['specials'])
    freeze_cache={}
    def prep(row):
        case=row['case']
        if case not in freeze_cache:
            copy=dict(row,expanded_prompt_tokens=row['g0'])
            if copy['source_vision'] is None:
                del copy['source_vision']
            prompt,span=image_inputs(model,tokenizer,image_processor,copy)
            freeze_cache[case]=(prompt,dict(g0=row['g0'],length=row['g0']+128,vision=span))
        return freeze_cache[case]
    row=bundle['gate']
    prompt,geom=prep(row)
    checks=validate_first(model,prompt,geom,row,0.0034544794272666213)
    assert checks['paired_native_reference_passed'],checks
    print('B-R0 pass paired, archive equivalence',checks['archive_equivalence'],flush=True)
    # Preflight every B32 last-block identity before any early visibility intervention.
    for row in sorted(bundle['b32'],key=lambda s:(s['role']!='no_future',s['case'])):
        prompt,geom=prep(row)
        result=panel_b(model,prompt,geom,row,tok,special)
        save(OUT/(f'B32-{row["case"]}-{row["forward"]}.json'),result)
        print('B32',row['case'],row['forward'],flush=True)
    for row in bundle['b128']:
        prompt,geom=prep(row)
        result=panel_a(model,prompt,geom,row)
        save(OUT/(f'B128-{row["case"]}-{row["forward"]}.json'),result)
        print('B128',row['case'],row['forward'],flush=True)
    save(OUT/'complete.json',dict(counts=dict(COUNTS),b32_states=8,b128_states=2,
        peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
        peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,actual_language_model_forwards=sum(COUNTS.values())))


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        if OUT.is_dir():
            save(OUT/'failed.json',dict(error=repr(exc),counts=dict(COUNTS)))
        raise
