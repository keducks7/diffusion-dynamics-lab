"""E8-A original sampler, with read-only observation of original logits and commits."""
import linecache
import json
import os
from pathlib import Path
import sys
import time

import torch
from runtime_e8 import BASE, load, prefill
from ebr_runtime import EOS, MASK, digest

class Trace:
    def __init__(self):
        self.n=0
        self.rows=[]
        self.pending=None
    def hit(self,*args):
        self.n+=1
    def dispatch(self,frame,event,arg):
        if frame.f_code.co_name!='generate_with_embeds':
            return None
        if event!='line':
            return self.dispatch
        loc=frame.f_locals
        if self.pending is not None:
            g,L=self.pending['g0'],loc['gen_length']
            self.pending['after']=loc['x'][0,g:g+L].tolist()
            self.rows.append(self.pending)
            self.pending=None
        if linecache.getline(frame.f_code.co_filename,frame.f_lineno).strip().startswith('x[transfer_index] ='):
            g=loc['inputs_embeds'].shape[1]
            L=loc['gen_length']
            before=loc['x'][0,g:g+L]
            pred=loc['x0'][0,g:g+L]
            current=(before==MASK).nonzero().flatten()
            logits=loc['logits'][0,g:g+L]
            eos_stats=[]
            # Observe the native post-filter vocabulary distribution for all still-masked rows.
            for selected in current.split(32):
                if not len(selected):continue
                l=logits.index_select(0,selected)
                v=l[:,EOS]
                rank=(l>v[:,None]).sum(-1)+1
                probabilities=(v.double()-l.double().logsumexp(-1)).exp()
                eos_stats.extend(zip(selected.tolist(),probabilities.tolist(),rank.tolist(),strict=True))
            positions=loc['transfer_index'][0,g:g+L].nonzero().flatten()
            all_positions=loc['transfer_index'][0].nonzero().flatten().tolist()
            outside=[p for p in all_positions if not g<=p<g+L]
            assert all(torch.equal(loc['x0_embeds'][0,p],loc['x_embeds'][0,p]) and
                       loc['x0'][0,p]==loc['x'][0,p] for p in outside)
            self.pending=dict(forward=self.n,g0=g,before=before.tolist(),mask_before=len(current),
               positions=positions.tolist(),proposed=pred.index_select(0,positions).tolist(),
               commit_confidence=[float(loc['x0_p'][0,g+i]) for i in positions.tolist()],
               eos_stats=eos_stats,predicted_eos_top1=[i for i in current.tolist() if int(pred[i])==EOS],
               absolute_transfer_indices=all_positions,outside_generation_noop_indices=outside)
        return self.dispatch

def generate(m,tok,prompt,c):
    L,B,S=(c[k] for k in ('L','B','S'))
    assert L==B and L%S==0
    trace=Trace()
    hook=m.model.register_forward_pre_hook(trace.hit)
    assert sys.gettrace() is None
    start=time.perf_counter()
    torch.cuda.synchronize()
    sys.settrace(trace.dispatch)
    try:
        out=m.generate_with_embeds(prompt,steps=S,gen_length=L,block_length=B,temperature=0.,
                                   tokenizer=tok,stopping_criteria=['<|eot_id|>'])
    finally:
        sys.settrace(None)
        hook.remove()
    torch.cuda.synchronize()
    raw=trace.rows[-1]['after']
    ids=out[0].tolist()
    first_eos=raw.index(EOS) if EOS in raw else L
    assert ids==raw[:first_eos] and MASK not in ids and len(raw)==L
    last=[MASK]*L
    assert 0<trace.n==len(trace.rows)<=S
    for i,f in enumerate(trace.rows,1):
        assert i==f['forward'] and last==f['before']
        p=f['positions']
        assert len(p)+len(f['outside_generation_noop_indices'])==L//S and len(p)==len(set(p))
        o=last.copy()
        for j,y in zip(p,f['proposed'],strict=True):
            # Native torch.topk may pick already-filled -inf positions once only
            # a few legal slots remain before the committed stop. Preserve no-ops.
            assert o[j]==MASK or o[j]==y
            o[j]=y
        assert o==f['after']
        last=o
    return dict(L=L,B=B,S=S,nfe=trace.n,ids=ids,raw_ids=raw,
                text=tok.decode(ids,skip_special_tokens=True),effective_length=len(ids),
                mask_in_returned_ids=ids.count(MASK),mask_in_raw_window=raw.count(MASK),
                eos_pos=first_eos if first_eos<L else None,trace=trace.rows,seconds=time.perf_counter()-start)

@torch.inference_mode()
def main():
    plan=json.loads((BASE/'panel.json').read_text())
    assert digest(BASE/'panel.json')==json.loads((BASE/'seal.json').read_text())['panel_sha256']
    shard=int((Path.cwd()/'shard.txt').read_text())
    out=Path.cwd()/'run'
    out.mkdir(exist_ok=False)
    tok,m,proc=load(plan)
    recovery=Path.cwd().name=='shard1_recovery'
    parent=BASE/'shard1'/'run'
    new_count=old_count=0
    for r in plan['panel']:
        if r['shard']!=shard:
            continue
        start=time.perf_counter()
        prompt=None
        for c in plan['configs']:
            if c['archived_only']:
                continue
            name=f"{r['panel_index']:02}_L{c['L']}_S{c['S']}.json"
            prior=parent/name
            if recovery and prior.exists():
                z=json.loads(prior.read_bytes())
                assert z['image_id']==r['image_id'] and all(z[k]==c[k] for k in ('L','B','S'))
                assert MASK not in z['ids'] and z['trace'][-1]['after']==z['raw_ids']
                old_count+=1
                continue
            if prompt is None:
                prompt,info=prefill(m,tok,proc,r)
                assert info['g0']==r['expanded_prompt_tokens']
            result=generate(m,tok,prompt,c)
            result.update(case=r['case'],image=r['image'],image_id=r['image_id'],
                          panel_index=r['panel_index'],geometry=info,source='native_GPU_observed',
                          gpu=os.environ['CUDA_VISIBLE_DEVICES'],
                          peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
            final=out/name
            tmp=final.with_suffix('.tmp')
            tmp.write_text(json.dumps(result,ensure_ascii=False,allow_nan=False))
            tmp.replace(final)
            new_count+=1
            print(r['case'],c['L'],c['S'],len(result['ids']),result['nfe'],round(result['seconds'],2),flush=True)
        print(r['case'],'paired new conditions complete in',round(time.perf_counter()-start,2),flush=True)
    assert new_count+old_count==48
    (out/'complete.json').write_text(json.dumps(dict(shard=shard,completed=48,new_count=new_count,reused_count=old_count)))

if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        d=Path.cwd()/'run'
        if d.exists():(d/'failed.json').write_text(json.dumps(dict(error=repr(exc))))
        raise
