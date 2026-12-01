"""E8-B same text, position and native attention with a real donor image."""
import json
from pathlib import Path

import torch
from runtime_cond import BASE,load,prefill
from ebr_runtime import EOS,MASK,COUNTS,canonical_sha,digest,evaluate,score,sample,tensor_sha

def js(lp,lq):
    lm=torch.logaddexp(lp,lq)-torch.log(torch.tensor(2.,device=lp.device,dtype=lp.dtype))
    left=lp.exp()*torch.where(lp.isfinite(),lp-lm,0)
    right=lq.exp()*torch.where(lq.isfinite(),lq-lm,0)
    value=float(.5*(left.sum()+right.sum()))
    assert -1e-10<=value<=.693148
    return max(0.,value)

def entropy(p):
    return float(-(p.exp()*torch.where(p.isfinite(),p,0)).sum())

def compare(a,b,q):
    top0=int(a.argmax())
    top1=int(b.argmax())
    assert top0==q['top1']
    init=a[None,:].clone()
    swap=b[None,:].clone()
    init[:,EOS]=-torch.inf
    swap[:,EOS]=-torch.inf
    idx=q['top1']
    return dict(full_vocab_js_nats=js(a,b),
                non_eos_js_nats=js(init.log_softmax(-1)[0],swap.log_softmax(-1)[0]),
                entropy_original_nats=entropy(a),entropy_swap_nats=entropy(b),
                original_candidate_probability=float(a[idx].exp()),swapped_original_candidate_probability=float(b[idx].exp()),
                logp_shift_nats=float(b[idx]-a[idx]),original_top1=top0,swapped_top1=top1,top1_changed=top0!=top1,
                original_eos_probability=float(a[EOS].exp()),swapped_eos_probability=float(b[EOS].exp()))

def summarize_attention(state,geom,obs,label):
    table=[]
    n=geom['g0']
    a,b=geom['vision_start'],geom['vision_end']
    for row in obs:
        p=row['pos']
        q=next(q for q in state['queries'] if q['query']==p)
        prob=row['prob']
        access=row['visible']
        areas={'image':list(range(a,b)), 'committed_other_copy':[n+i for i in q['other_committed_copy']],
                 'committed_local_nonrepeat':[n+i for i in q['local_committed_nonrepeat']]}
        for name,keys in areas.items():
            use=[i for i in keys if bool(access[i])]
            for head,w in enumerate(prob):
                mass=float(w[use].sum()) if use else None
                table.append(dict(state_id=state['state_id'],forward=state['step'],condition=label,role=q['role'],
                    query=p,absolute_query=n+p,layer=row['layer'],head=head,region=name,
                    accessible_keys_from_region=len(use),available_sequence_keys=int(access.sum()),
                    mass=mass,mass_per_key=mass/len(use) if use else None))
    assert len(table)==len(state['queries'])*5*32*3
    return table

def write(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,allow_nan=False,ensure_ascii=False))
    tmp.replace(path)

@torch.inference_mode()
def main():
    out=Path.cwd()/'run'
    out.mkdir(exist_ok=False)
    plan=json.loads((BASE/'image_plan.json').read_text())
    assert digest(BASE/'image_plan.json')==json.loads((BASE/'image_seal.json').read_text())['plan_sha256']
    tok,m,proc=load(plan)
    prepared={}
    for state in plan['states']:
        key=state['case']
        donor=state['donor']
        path=out/(state['state_id']+'.json')
        if key not in prepared:
            p0,g0=prefill(m,tok,proc,state)
            p1,g1=prefill(m,tok,proc,state,donor['image'],donor['image_sha256'],donor['resize_cover_to'])
            keys=['g0','size','processed_shapes','vision_start','vision_end','raw_input_ids','full_prompt']
            diff={k:[g0[k],g1[k]] for k in keys if g0[k]!=g1[k]}
            if g0['g0']!=state['g0']:
                diff['archived_g0']=[state['g0'],g0['g0']]
            if diff:
                prepared[key]={'error':diff}
            else:
                a,b=g0['vision_start'],g0['vision_end']
                assert torch.equal(p0[:,:a],p1[:,:a]) and torch.equal(p0[:,b:],p1[:,b:])
                assert not torch.equal(p0[:,a:b],p1[:,a:b])
                if state['archived_vision']:
                    r=state['archived_vision']
                    assert g0['raw_input_ids']==r['input_ids'] and g0['full_prompt']==r['prompt']
                    assert b-a==r['vision_tokens']
                prepared[key]=(p0,p1,g0,g1)
        pair=prepared[key]
        if isinstance(pair,dict):
            write(path,dict(state_id=state['state_id'],status='NOT_RUN_geometry_mismatch',**pair))
            continue
        p0,p1,g0,g1=pair
        assert canonical_sha(state['before'])==state['state_sha256']
        ids=torch.tensor([state['before']],device=p0.device)
        embeddings=m.model.embed_tokens(ids)
        full0=torch.cat((p0,embeddings),dim=1)
        full1=torch.cat((p1,embeddings),dim=1)
        mask=ids[0].eq(MASK)
        geom=dict(length=full0.shape[1],g0=g0['g0'],vision=(g0['vision_start'],g0['vision_end']))
        qs=sorted(q['query'] for q in state['queries'])
        assert all(mask[q] for q in qs) and full0.shape==full1.shape
        assert all(g0['g0']+q['query']==q['absolute_query'] for q in state['queries'])
        raw0,rows0,_,t0=evaluate(m,full0,geom,qs,'I0_real',explicit=False)
        _,lp0=score(raw0,mask)
        live=sample(lp0,mask,0,128,len(state['archive_positions']))
        plan_eq=live['positions']==state['archive_positions'] and live['ids']==state['archive_ids']
        top_eq=all(int(lp0[q['query']].argmax())==q['top1'] for q in state['queries'])
        proof=dict(state_id=state['state_id'],case=key,step=state['step'],source_geometry=g0,swap_geometry=g1,
            resize_cover_to=donor['resize_cover_to'],full0_sha256=tensor_sha(full0),full1_sha256=tensor_sha(full1),
            absolute_position_ids_sha256=tensor_sha(torch.arange(full0.shape[1],device=p0.device)[None]),
            archive_slots_equal=plan_eq,archive_query_top1_equal=top_eq,source_runtime=t0,
            archived_confidence_max_abs_gap=max(abs(a-b) for a,b in zip(live['confidence'],state['archive_confidence'],strict=True)))
        if not (plan_eq and top_eq):
            write(path,dict(proof,status='NOT_RUN_native_gate_failed',observed=live,
                            observed_query_top1=[int(lp0[q].argmax()) for q in qs]))
            continue
        raw1,rows1,_,t1=evaluate(m,full1,geom,qs,'I1_donor',explicit=False)
        _,lp1=score(raw1,mask)
        effects=[]
        for q in state['queries']:
            pos=q['query']
            row=compare(lp0[pos],lp1[pos],q)
            row['raw_unfiltered_full_vocab_js_nats']=js(raw0[pos].double().log_softmax(-1),raw1[pos].double().log_softmax(-1))
            effects.append(dict(q,**row))
        attn=summarize_attention(state,g0,rows0,'I0_real')+summarize_attention(state,g1,rows1,'I1_donor')
        write(path,dict(proof,status='MEASURED',effects=effects,attention=attn,swap_runtime=t1))
        print(state['state_id'],len(effects),'paired',flush=True)
    write(out/'complete.json',dict(counts=dict(COUNTS),prefill_images=2*len(prepared),
           max_reserved_mib=torch.cuda.max_memory_reserved()/2**20))

if __name__=='__main__':main()
