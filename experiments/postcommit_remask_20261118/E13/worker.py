"""Sealed same-shape visual probes and two-round re-denoising."""
from contextlib import contextmanager
import json
from pathlib import Path
from time import perf_counter

import torch

from base_worker import Engine,js,save
from ebr_runtime import EOS,MASK,canonical_sha,digest,tensor_sha
from repair_core_executed import full_forward_isolation
from runtime_cond import BASE,load,prefill


@contextmanager
def attention_signature(out):
    functional=torch.nn.functional
    native=functional.scaled_dot_product_attention
    hashes={}
    def passed(q,k,v,*args,**kw):
        m=kw.get('attn_mask',args[0] if args else None)
        causal=kw.get('is_causal',args[2] if len(args)>2 else False)
        drop=kw.get('dropout_p',args[1] if len(args)>1 else 0)
        assert not causal and drop==0
        sig=None
        if m is not None:
            key=(m.data_ptr(),tuple(m.shape),tuple(m.stride()),m.dtype)
            if key not in hashes:hashes[key]=tensor_sha(m)
            sig=[list(m.shape),str(m.dtype),hashes[key]]
        out.append([list(q.shape),list(k.shape),str(q.dtype),sig,causal,drop])
        return native(q,k,v,*args,**kw)
    functional.scaled_dot_product_attention=passed
    try:
        yield
        assert out
    finally:
        functional.scaled_dot_product_attention=native


def compare_prefills(original,other,g0,g1):
    keys=('g0','size','processed_shapes','vision_start','vision_end','raw_input_ids','full_prompt')
    assert all(g0[k]==g1[k] for k in keys)
    a,b=g0['vision_start'],g0['vision_end']
    assert original.shape==other.shape and original.dtype==other.dtype
    assert torch.equal(original[:,:a],other[:,:a]) and torch.equal(original[:,b:],other[:,b:])
    assert not torch.equal(original[:,a:b],other[:,a:b])
    return True


def initial_real_gate(s,e,d):
    src=s['first_diag']
    if isinstance(src,list):
        old={j['pos']:(j['top5_ids'],j['top5_p'],j['original_probability']) for j in src}
    else:
        old={int(k):(j['topk_ids'],j['topk_p'],j['old_probability']) for k,j in src.items()}
    got=e.detail(d,s['B'],{j:s['state'][j] for j in s['B']})
    assert set(got)==set(old)
    gap=max(abs(v['old_probability']-old[j][2]) for j,v in got.items())
    pgap=max(abs(a-b) for j,v in got.items() for a,b in zip(v['topk_p'],old[j][1],strict=True))
    top=all(v['topk_ids']==old[j][0] for j,v in got.items())
    f=s['archive_B1']['frames'][0]
    pos,ids,_,_=e.propose(s['initial'],d,s['quota'][0])
    sched=pos==f['positions'] and ids==f['ids']
    return dict(real_top5_exact=top,old_p_max_gap=gap,top5_p_max_gap=pgap,real_commit_exact=sched,
                passed=top and max(gap,pgap)<=1e-10 and sched)


def diag(s,d0,d1):
    rows=[]
    for j in s['B']:
        a=d0[0][j];b=d1[0][j]
        t0=a.topk(5).indices.tolist();t1=b.topk(5).indices.tolist()
        old=s['state'][j]
        ids=sorted(set([old]+t0+t1))
        candidate=[dict(id=v,logp_real=float(a[v]),logp_neutral=float(b[v]),delta=float(a[v]-b[v]),
                        rank_real=int((a>a[v]).sum())+1,rank_neutral=int((b>b[v]).sum())+1) for v in ids]
        entropy=lambda p:float(-(p.exp()*torch.where(p.isfinite(),p,0.)).sum())
        rows.append(dict(position=j,old_id=old,old_p_real=float(a[old].exp()),old_p_neutral=float(b[old].exp()),
                         old_logp_real=float(a[old]),old_logp_neutral=float(b[old]),old_delta=float(a[old]-b[old]),
                         real_top5=t0,neutral_top5=t1,entropy_real=entropy(a),entropy_neutral=entropy(b),js=js(a,b),
                         real_top1=int(d0[1][j]),neutral_top1=int(d1[1][j]),top1_flip=int(d0[1][j])!=int(d1[1][j]),
                         candidates=candidate))
    return rows


def steer(d,alt,positions,k,weight,temperature,rng):
    lp,native,_=d
    top=native.clone()
    choices=[]
    for j in positions:
        r=lp[j].topk(k)
        if alt is not None:
            other=alt[0][j,r.indices]
            score=r.values+weight*(r.values-other)
            selected=int(score.argmax())
            sample_prob=None
        else:
            distro=(r.values/temperature).softmax(-1)
            selected=int(torch.multinomial(distro.cpu(),1,generator=rng))
            other=None
            score=None
            sample_prob=distro.tolist()
        picked=int(r.indices[selected])
        assert picked in r.indices.tolist()
        top[j]=picked
        choices.append(dict(position=j,real_top5=r.indices.tolist(),logp_real=r.values.tolist(),
                            logp_condition=other.tolist() if other is not None else None,
                            contrast_score=score.tolist() if score is not None else None,sampling_probability=sample_prob,
                            selected_sampling_probability=sample_prob[selected] if sample_prob is not None else None,
                            selected_id=picked,selected_real_probability=float(r.values[selected].exp()),
                            native_id=int(native[j]),top1_changed=picked!=int(native[j])))
    return (lp,top,lp.gather(1,top[:,None]).squeeze(1).exp()),choices


def run_arm(s,p,engines,first,arm,seed=None):
    x=s['initial'].copy()
    alt_name={'B2':'neutral','B4':'donor'}.get(arm)
    group=arm if seed is None else f'{arm}_seed{seed}'
    suffix_cost={'real':0,'neutral':0,'donor':0}
    shared={'real':0,'neutral':0,'donor':0}
    applied=0
    scope=set(s['B'])
    old={j:s['state'][j] for j in scope}
    rounds=p['sampling_rounds'] if arm=='B3' else p['guide_rounds']
    rng=torch.Generator(device='cpu').manual_seed(seed) if seed is not None else None
    real=engines['real']
    out=[]
    t0=perf_counter()
    for i,q in enumerate(s['quota']):
        assert x.count(MASK)==sum(s['quota'][i:])
        active=sorted(j for j in scope if x[j]==MASK)
        if i==0:
            r=first['real'];shared['real']+=1
        else:
            r=real.raw(x,group)[0];suffix_cost['real']+=1
        d=real.prob(r,x)
        baseline=real.detail(d,active,old)
        selection=[]
        if i<rounds and active:
            alt=None
            if alt_name:
                e=engines[alt_name]
                if i==0:
                    y=first[alt_name];shared[alt_name]+=1
                else:
                    y=e.raw(x,group)[0];suffix_cost[alt_name]+=1
                alt=e.prob(y,x)
            dd,selection=steer(d,alt,active,p['top_k'],p['lambda_guidance'],p['sampling_temperature'],rng)
            applied+=1
        else:
            dd=d
        positions,ids,confidence,after=real.propose(x,dd,q)
        for j,v in zip(positions,ids,strict=True):
            assert v not in real.special and x[j]==MASK
            if j not in scope:
                assert v==int(d[1][j])
        out.append(dict(forward=s['forward']+i+1,before=x,after=after,positions=positions,ids=ids,quota=q,
                        commit_real_probability=confidence,active_target=active,real_diagnostics=baseline,choices=selection))
        x=after
    assert x[-1]==EOS and x.count(EOS)==1 and MASK not in x
    return dict(arm=arm,seed=seed,status='MEASURED',logical_nfe=s['limit'],active_intervention_rounds=applied,
                physical_suffix_calls=suffix_cost,shared_initial_calls=shared,
                standalone_full_real=s['limit'],
                standalone_full_extra=suffix_cost['neutral']+suffix_cost['donor']+shared['neutral']+shared['donor'],
                seconds=perf_counter()-t0,final_ids=x,frames=out)


@torch.inference_mode()
def main():
    Path('run').mkdir(exist_ok=False)
    p=json.loads((BASE/'plan.json').read_text())
    assert digest(BASE/'plan.json')==json.loads((BASE/'seal.json').read_text())['plan_sha256']
    assert p['lambda_guidance']==1 and p['top_k']==p['sampling_top_k']==5
    tok,m,proc=load(p)
    measurements={}
    pending=[]
    active=None
    try:
        with full_forward_isolation(m):
            for s in p['states']:
                active=s['case']
                start=prefill
                if canonical_sha(s['initial'])!=s['initial_sha256']:
                    raise RuntimeError('Frozen scope checksum mismatch')
                specs={'real':{},'neutral':{'neutral':s['neutral']},
                       'donor':dict(image_name=s['donor']['image'],image_sha=s['donor']['image_sha256'],
                                    cover_size=s['donor']['resize_cover_to'])}
                embeddings={};geometry={};vision_time={}
                for k,args in specs.items():
                    torch.cuda.synchronize();t=perf_counter()
                    emb,geom=start(m,tok,proc,s,**args)
                    torch.cuda.synchronize();vision_time[k]=perf_counter()-t
                    embeddings[k]=emb;geometry[k]=geom
                for key in ('raw_input_ids','g0','prompt_embedding_sha256','image_sha256','vision_start','vision_end'):
                    assert geometry['real'][key]==s['geometry'][key]
                for k in ('neutral','donor'):
                    compare_prefills(embeddings['real'],embeddings[k],geometry['real'],geometry[k])
                fs={};ds={};signatures={}
                engines={k:Engine(m,tok,v) for k,v in embeddings.items()}
                x=s['initial']
                for k,e in engines.items():
                    sig=[]
                    with attention_signature(sig):
                        raw,_=e.raw(x,'A_first')
                    fs[k]=raw;ds[k]=e.prob(raw,x);signatures[k]=sig
                assert signatures['real']==signatures['neutral']==signatures['donor']
                gate=initial_real_gate(s,engines['real'],ds['real'])
                state=dict(case=active,input_token_sha256=s['initial_sha256'],geometry=geometry,gate=gate,
                    status='PASS' if gate['passed'] else 'NOT_RUN_ARCHIVE_MISMATCH',
                    vision_time_seconds=vision_time,attention_kernel_signature=signatures['real'],
                    position_ids_sha256=tensor_sha(torch.arange(geometry['real']['g0']+s['gen_len'],device=fs['real'].device)[None]),
                    conditions_share_attention_masks=True,nonvisual_embeddings_exact=True)
                save(active+'_validation.json',state)
                if gate['passed']:
                    save(active+'_A.json',diag(s,ds['real'],ds['neutral']))
                    pending.append((s,engines,{k:v.cpu() for k,v in fs.items()}))
                for e in engines.values(): e.p=e.p.cpu()
                measurements[active]=dict(vision_time=vision_time,validation=state['status'])
                print(active,'A',state['status'],flush=True)
                del fs,ds,embeddings,engines,raw
            save('A_stage_finished.json',dict(cases=list(measurements),passed=[s['case'] for s,_,_ in pending]))
            for s,engines,first in pending:
                active=s['case'];device=next(m.parameters()).device
                for e in engines.values():e.p=e.p.to(device)
                first={k:v.to(device) for k,v in first.items()}
                rows=[]
                for arm,seed in [('B2',None),*(('B3',seed) for seed in p['sampling_seeds']),('B4',None)]:
                    r=run_arm(s,p,engines,first,arm,seed)
                    rows.append(r)
                    save(active+'_B.json',rows)
                    print(active,arm,seed,r['active_intervention_rounds'],flush=True)
                for e in engines.values():e.p=e.p.cpu()
            for s,engines,_ in pending:
                measurements[s['case']].update(calls={k:dict(e.calls) for k,e in engines.items()},
                    model_seconds={k:dict(e.elapsed) for k,e in engines.items()})
        save('complete.json',dict(cases=measurements,actual_calls=sum(sum(C.values()) for a in measurements.values() for C in a.get('calls',{}).values()),
                                  peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20))
    except Exception as exc:
        save('failed.json',dict(case=active,error=repr(exc),prior=measurements))
        raise

if __name__=='__main__':
    main()
