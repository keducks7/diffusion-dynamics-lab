"""Observe unmodified native generation and execute the fixed E9 quota intervention."""
from contextlib import contextmanager
import hashlib
import json
import linecache
import os
from pathlib import Path
import sys
import time

import torch
from torch.nn import functional as F
from ebr_runtime import EOS,MASK,BANNED,tensor_sha,digest
from runtime_e8 import BASE,load,prefill

class StopAfterPlan(Exception):
    pass

def write(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,allow_nan=False,ensure_ascii=False))
    tmp.replace(path)

def finite_stats(raw,where):
    top=raw.argmax(-1)
    values=[]
    entropy=[]
    for part in where.split(32):
        logp=raw.index_select(0,part).double().log_softmax(-1)
        pr=logp.exp()
        values.extend(pr.gather(1,top[part,None]).squeeze(1).tolist())
        entropy.extend((-(pr*torch.where(logp.isfinite(),logp,0.)).sum(1)).tolist())
    return top,values,entropy

def snapshot(before,selected,proposed,logits,forward,confidence=None):
    remain=(before==MASK).nonzero().flatten()
    top,p,e=finite_stats(logits,remain)
    if confidence is None:
        by=dict(zip(remain.tolist(),p,strict=True))
        confidence=[by[i] for i in selected]
    return dict(forward=forward,before=before.tolist(),positions=selected,proposed=proposed,
                commit_confidence=confidence,masked_top1_ids=top.index_select(0,remain).tolist(),
                predicted_positions=remain.tolist(),masked_top1_probs=p,masked_entropy_nats=e,
                predicted_eos_top1=[int(x) for x in remain[top[remain]==EOS].tolist()])

class ObserveNative:
    def __init__(self,m,limit,forecasts,full_first):
        self.m=m
        self.limit=limit
        self.forecasts=forecasts
        self.full_first=full_first
        self.frames=[]
        self.pending=None
        self.forwards=0
        self.first={}
        self.first_logits=None
        self.seen_mask={}
        self.geometry=[]
    def hit(self,*args):
        self.forwards+=1
    def head(self,mod,args,output):
        if self.forwards!=1:return
        h=hashlib.sha256()
        for p in output[0].split(128):
            h.update(p.detach().contiguous().cpu().numpy().tobytes())
        self.first.update(raw_logit_sha256=h.hexdigest(),raw_logit_shape=list(output.shape),raw_logit_dtype=str(output.dtype))
        self.first_logits=output[0,-256:].float().clone()
    def positions(self,mod,args,kwargs):
        if self.forwards!=1:return
        ids=kwargs.get('position_ids')
        assert ids is not None
        self.first.update(position_ids_sha256=tensor_sha(ids),position_count=ids.numel(),first_position_id=int(ids.flatten()[0]),
                          last_position_id=int(ids.flatten()[-1]))
    def transfer(self,frame,event,arg):
        if frame.f_code.co_name!='generate_with_embeds':
            return None
        if event!='line':return self.transfer
        loc=frame.f_locals
        if self.pending is not None:
            g=loc['inputs_embeds'].shape[1]
            self.pending['after']=loc['x'][0,g:g+256].tolist()
            self.frames.append(self.pending)
            self.pending=None
        if linecache.getline(frame.f_code.co_filename,frame.f_lineno).strip().startswith('x[transfer_index] ='):
            g=loc['inputs_embeds'].shape[1]
            old=loc['x'][0,g:g+256]
            p=loc['transfer_index'][0,g:g+256].nonzero().flatten()
            z=loc['x0'][0,g:g+256]
            before=old.tolist()
            ll=loc['logits'][0,g:g+256]
            conf=loc['x0_p'][0,g:g+256]
            if self.forwards==1 and self.full_first:
                probs=ll.double().log_softmax(-1).exp()
                self.first.update(input_ids=before,top1=z.tolist(),top1_probabilities=conf.tolist(),
                    eos_probabilities=probs[:,EOS].tolist(),all_probabilities_sha256=tensor_sha(probs),
                    planned_positions=p.tolist(),planned_ids=z[p].tolist())
            if self.limit==self.forwards:
                assert self.full_first
                raise StopAfterPlan
            f=dict(forward=self.forwards,before=before,positions=p.tolist(),proposed=z[p].tolist(),
                   commit_confidence=conf[p].tolist())
            if self.forecasts:
                f.update(snapshot(old,p.tolist(),z[p].tolist(),ll,self.forwards,conf[p].tolist()))
            self.pending=f
        return self.transfer

    def run(self,tok,prompt,steps):
        hooks=[self.m.model.register_forward_pre_hook(self.hit)]
        orig=F.scaled_dot_product_attention
        def sdpa(q,k,v,attn_mask=None,dropout_p=0.,is_causal=False,**kw):
            if self.forwards==1:
                key=attn_mask.data_ptr() if attn_mask is not None else None
                if key not in self.seen_mask:
                    self.seen_mask[key]=dict(shape=list(attn_mask.shape),dtype=str(attn_mask.dtype),
                        mask_sha256=tensor_sha(attn_mask),nonzero=int(torch.count_nonzero(attn_mask))) if attn_mask is not None else None
                self.geometry.append(dict(mask=self.seen_mask[key],causal=is_causal,dropout_p=dropout_p,
                                          q_length=q.shape[-2],k_length=k.shape[-2]))
            return orig(q,k,v,attn_mask=attn_mask,dropout_p=dropout_p,is_causal=is_causal,**kw)
        if self.full_first:
            hooks.extend([self.m.lm_head.register_forward_hook(self.head),
                          self.m.model.layers[0].self_attn.register_forward_pre_hook(self.positions,with_kwargs=True)])
            F.scaled_dot_product_attention=sdpa
        assert sys.gettrace() is None
        start=time.perf_counter()
        try:
            sys.settrace(self.transfer)
            ids=self.m.generate_with_embeds(prompt,steps=steps,gen_length=256,block_length=256,temperature=0.,
                                           tokenizer=tok,stopping_criteria=['<|eot_id|>'])[0].tolist()
        except StopAfterPlan:
            assert self.limit==1 and self.forwards==1
            ids=None
        finally:
            sys.settrace(None)
            F.scaled_dot_product_attention=orig
            for h in hooks:h.remove()
        torch.cuda.synchronize()
        if self.full_first:
            assert len(self.geometry)==32 and len(self.first['input_ids'])==256 and self.first['position_count']==prompt.shape[1]+256
            self.first['attention']=self.geometry
        return ids,time.perf_counter()-start

def compare_frames(x,y):
    diffs=[]
    for a,b in zip(x,y,strict=True):
        d=[k for k in ('forward','before','after','positions','proposed') if a[k]!=b[k]]
        gap=max((abs(u-v) for u,v in zip(a['commit_confidence'],b['commit_confidence'],strict=True)),default=0.)
        diffs.append([a['forward'],d,gap])
    return diffs

@torch.inference_mode()
def continuation_logits(m,prompt,before):
    z=torch.tensor([before],device=prompt.device)
    x=torch.cat((prompt,m.model.embed_tokens(z)),dim=1)
    with torch.autocast('cuda',dtype=torch.float16):
        h=m.model(inputs_embeds=x,output_hidden_states=False)[0]
        raw=m.lm_head(h)[0,-256:].float()
    mask=(z[0]==MASK)
    for id in BANNED:raw[mask,id]=-torch.inf
    return raw

def choose(logits,before,quota,prompt_l,forward):
    states=torch.tensor(before,device=logits.device)
    avail=(states==MASK)
    p=avail.nonzero().flatten()
    if len(p)<quota:
        return dict(ineligible='insufficient_candidates',forward=forward,quota=quota)
    raw=logits.double()
    best=logits.argmax(-1)
    proba=raw.log_softmax(-1).exp()
    v=proba.gather(1,best[:,None]).squeeze(1)
    confidence=v.new_full((prompt_l+256,),-torch.inf)
    confidence[prompt_l:]=v.masked_fill(~avail,-torch.inf)
    ordered=torch.topk(confidence,quota).indices.sort().values-prompt_l
    assert bool(avail[ordered].all())
    indices=ordered.tolist()
    ids=best[ordered].tolist()
    b=snapshot(states,indices,ids,logits,forward,v[ordered].tolist())
    b['quota']=quota
    if any(x==EOS for x in ids) or MASK in ids:
        return dict(b,ineligible='early_native_EOS_or_nonfinal_MASK_candidate')
    after=before.copy()
    for p,y in zip(indices,ids,strict=True):after[p]=y
    return dict(b,after=after)

def branch(m,prompt,s,role,quota,first):
    start=time.perf_counter()
    original=s['baseline']['32']
    t=s['intervene_forward']
    init=original['trace'][t-1]['before'].copy()
    rows=[]
    nfe=0
    for f in range(t,33):
        logits=first if f==t else continuation_logits(m,prompt,init)
        nfe+=int(f!=t)
        step=choose(logits,init,quota[f-t] if f-t<2 else 8,prompt.shape[1],f)
        rows.append(step)
        if 'ineligible' in step:
            return dict(arm=role,status='INELIGIBLE',trace=rows,real_remaining_forwards_not_counting_shared=nfe)
        init=step['after']
    torch.cuda.synchronize()
    assert init[-1]==EOS and MASK not in init
    return dict(arm=role,status='MEASURED',trace=rows,raw_ids=init,ids=init[:-1],logical_generation_nfe=32,
                first_f= t,real_remaining_forwards_not_counting_shared=nfe,
                time_seconds_excludes_shared_first=time.perf_counter()-start)

def native_pair(m,tok,prompt,s):
    first={}
    audits={}
    replay={}
    full=s['case_study'] is not None
    for n in (32,64):
        obs=ObserveNative(m,limit=None if full else 1,forecasts=full,full_first=True)
        ids,t=obs.run(tok,prompt,n)
        first[n]=(obs.first,obs.first_logits)
        arc=s['baseline'][str(n)]
        assert obs.first['planned_positions']==arc['trace'][0]['positions'] and obs.first['planned_ids']==arc['trace'][0]['proposed']
        if full:
            pairs=compare_frames(obs.frames,arc['trace'])
            same=ids==arc['ids'] and obs.forwards==arc['actual_nfe'] and not any(r[1] for r in pairs)
            audits[n]=dict(passed=same,rows=pairs,forwards=obs.forwards,seconds=t)
            if same:replay[n]=obs.frames
        else:
            audits[n]=dict(passed=True,forwards=1,case_study_full_replay=False)
    r,l=first[32][0],first[64][0]
    independent=['raw_logit_sha256','raw_logit_dtype','raw_logit_shape','position_ids_sha256','attention',
                 'input_ids','top1','top1_probabilities','eos_probabilities','all_probabilities_sha256']
    fields={k:r[k]==l[k] for k in independent}
    maxdiff=float((first[32][1]-first[64][1]).abs().max())
    passed=all(fields.values()) and maxdiff==0
    return dict(passed=passed,equal_fields=fields,generation_logits_max_abs=maxdiff,
                native_fields={32:r,64:l},archive_audits=audits),replay

@torch.inference_mode()
def main():
    plan=json.loads((BASE/'plan.json').read_text())
    assert digest(BASE/'plan.json')==json.loads((BASE/'seal.json').read_text())['plan_sha256']
    out=Path.cwd()/'run'
    out.mkdir(exist_ok=False)
    cfg=(Path.cwd()/'mode.txt').read_text().strip()
    shard=int((Path.cwd()/'shard.txt').read_text())
    tok,m,proc=load(plan)
    actual=0
    if cfg=='AB':
        for s in plan['selected']:
            if s['shard']!=shard:continue
            prompt,geometry=prefill(m,tok,proc,s)
            assert geometry['g0']==s['expanded_prompt_tokens']
            a,r=native_pair(m,tok,prompt,s)
            a.update(case=s['case'],geometry=geometry)
            actual+=sum(x['forwards'] for x in a['archive_audits'].values())
            write(out/(s['case']+'_A.json'),dict(audit=a,native_replay=r))
            print(s['case'],'A',a['passed'],flush=True)
            if not a['passed'] or not all(v['passed'] for v in a['archive_audits'].values()):
                continue
            if s['intervene_forward'] is None:continue
            f=s['intervene_forward']
            init=s['baseline']['32']['trace'][f-1]['before']
            stamp=time.perf_counter()
            first=continuation_logits(m,prompt,init)
            torch.cuda.synchronize()
            shared_s=time.perf_counter()-stamp
            all_arms=[]
            b=branch(m,prompt,s,'native_8_8',[8,8],first)
            actual+=1+b['real_remaining_forwards_not_counting_shared']
            arc=s['baseline']['32']
            compare=compare_frames(b['trace'],arc['trace'][f-1:]) if b['status']=='MEASURED' else []
            matched=b.get('ids')==arc['ids'] and not any(r[1] for r in compare)
            all_arms.append(b)
            if matched:
                for role,q in [('conservative_first_4_12',[4,12]),('aggressive_first_12_4',[12,4])]:
                    z=branch(m,prompt,s,role,q,first)
                    all_arms.append(z)
                    actual+=z['real_remaining_forwards_not_counting_shared']
            write(out/(s['case']+'_B.json'),dict(case=s['case'],f=f,validated=matched,after_native_archive_audit=compare,
                    shared_forward_seconds=shared_s,shared_vocab_logits_sha256=tensor_sha(first),branches=all_arms))
            print(s['case'],'B',matched,[x['status'] for x in all_arms],flush=True)
    elif cfg=='C':
        gate=json.loads((BASE/'stage_c_gate.json').read_text())
        assert gate['authorized']
        for s in plan['panel']:
            if s['shard']!=shard:continue
            prompt,geometry=prefill(m,tok,proc,s)
            assert geometry['g0']==s['expanded_prompt_tokens']
            obs=ObserveNative(m,limit=None,forecasts=False,full_first=False)
            ids,elapsed=obs.run(tok,prompt,48)
            rows=obs.frames
            raw=rows[-1]['after']
            assert raw[:raw.index(EOS) if EOS in raw else len(raw)]==ids and MASK not in ids and obs.forwards==len(rows)<=48
            last=[MASK]*256
            for row in rows:
                assert row['before']==last and row['forward']<=48
                state=last.copy()
                for p,y in zip(row['positions'],row['proposed'],strict=True):state[p]=y
                assert state==row['after']
                last=state
            actual+=obs.forwards
            write(out/(s['case']+'_C.json'),dict(case=s['case'],image_id=s['image_id'],image=s['image'],
                    panel_index=s['panel_index'],L=256,B=256,S=48,ids=ids,raw_ids=raw,text=tok.decode(ids,skip_special_tokens=True),
                    nfe=obs.forwards,seconds=elapsed,trace=rows,geometry=geometry))
            print(s['case'],'C',obs.forwards,len(ids),flush=True)
    else:
        raise ValueError(cfg)
    write(out/'complete.json',dict(stage=cfg,actual_gpu_forwards=actual,
                                  peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20))
if __name__=='__main__':main()
