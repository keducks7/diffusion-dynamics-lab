"""Run sparse VEGR development interventions at sealed EXP12 active states."""
import argparse
import sys
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

ROOT=Path.cwd()
WORK=ROOT/'VEGR-v0'
sys.path.insert(0,str(ROOT/'EXP14-P'))
from worker import Admission, BEngine, MASK, EOT, append, pick, prefill, read, save, setup, sha, torch
sys.path.insert(0,str(ROOT/'EXP12'))
from engine import verify

def maps(item):
    def flatten(units,field):
        return {j:v for unit in units for j,v in zip(unit['positions'],unit[field],strict=True)}
    first=item['anchors'][:1]
    all_units=item['anchors']
    return [('C_single_hard',flatten(first,'ids'),{}),
            ('D_multiple_hard',flatten(all_units,'ids'),{}),
            ('E_soft',{},flatten(all_units,'ids')),
            ('F_single_hard',flatten(first,'control_ids'),{}),
            ('F_multiple_hard',flatten(all_units,'control_ids'),{}),
            ('F_soft',{},flatten(all_units,'control_ids'))]

def sparse_decode(case,item,m,tok,embedding,arm,hard,soft,policy):
    before=case['before']
    state=before.copy()
    span=case['positions']['D']
    revoked=case['remasked']['D']
    assert all(state[j]!=MASK for j in revoked)
    for j in revoked:state[j]=MASK
    assert all(state[j]==MASK for j in span)
    for j,t in hard.items():state[j]=t
    start_state=state.copy()
    old=dict(zip(span,item['old_ids'],strict=True))
    oracle=dict(zip(span,item['oracle_ids'],strict=True))
    t0=perf_counter()
    torch.cuda.reset_peak_memory_stats()
    engine=BEngine(m,embedding)
    trace=[]
    for lo in range(case['block_start'],256,32):
        used=case['used_in_active_block'] if lo==case['block_start'] else 0
        while used<32 and len(trace)<case['remaining_nfe']:
            eot=state.index(EOT) if EOT in state else 256
            eligible=[j for j in range(lo,min(lo+32,eot)) if state[j]==MASK]
            if not eligible:break
            target=[j for j in eligible if j in old]
            captured={}
            def hook(_,__,output):
                if target:
                    captured['raw']=output[0,engine.g+torch.tensor(target,device=output.device)].float()
            handle=m.lm_head.register_forward_hook(hook)
            try:
                top,probs,lp,conf=engine.predict(state,'VEGR')
            finally:
                handle.remove()
            original_writes,original_fallback=pick(top,conf,state,eligible)
            guided=[]; observations=[]
            new_top=top.clone()
            new_conf=conf.clone()
            for k,j in enumerate(target):
                raw=captured['raw'][k]
                ot,nt=old[j],oracle[j]
                vals,ids=raw.topk(5)
                l=lp[j]; p=probs[j]
                entropy=float(-(l.nan_to_num(neginf=0)*p).sum())
                row=dict(position=j,raw_top5_ids=ids.tolist(),raw_top5_logits=vals.tolist(),
                         old_id=ot,oracle_id=nt,old_logit=float(raw[ot]),oracle_logit=float(raw[nt]),
                         old_p=float(p[ot]),oracle_p=float(p[nt]),raw_entropy=entropy,
                         old_rank=int((l>l[ot]).sum())+1,oracle_rank=int((l>l[nt]).sum())+1,
                         top1=int(top[j]),top1_p=float(conf[j]))
                if j in soft:
                    aid=soft[j]; active=len(trace)<policy['soft_forward_limit']
                    row['anchor_candidate_id']=aid
                    row['anchor_orig_rank']=int((l>l[aid]).sum())+1
                    row['anchor_original_logit']=float(raw[aid])
                    offset=policy['soft_lambda_nats'] if active else 0.0
                    s=l.clone();s[aid]+=offset
                    normalized=s.log_softmax(0)
                    win=int(s.argmax())
                    new_top[j]=win
                    new_conf[j]=normalized[win].exp()
                    row.update(lambda_nats=offset,anchor_guided_rank=int((s>s[aid]).sum())+1,
                               anchor_guided_logit=float(raw[aid])+offset,anchor_guided_p=float(normalized[aid].exp()),
                               guided_top1=win,guided_top1_p=float(new_conf[j]))
                    if active:guided.append(j)
                observations.append(row)
            writes,fallback=pick(new_top,new_conf,state,eligible)
            trace.append(dict(step=len(trace)+1,block_start=lo,before=state.copy(),
                              old_plan=original_writes,old_fallback=original_fallback,
                              writes=writes,fallback=fallback,bias_active_positions=guided,observations=observations))
            for j,t in writes:
                assert state[j]==MASK and j in eligible
                state[j]=t
            used+=1
            del top,probs,lp,conf,new_top,new_conf,captured
        eot=state.index(EOT) if EOT in state else 256
        if MASK in state[lo:min(lo+32,eot)] or MASK not in state[:eot]:break
    torch.cuda.synchronize()
    text=tok.decode(state[:eot],skip_special_tokens=True)
    valid=all(j<eot and state[j]!=MASK for j in span)
    return dict(arm=arm,image_id=case['image_id'],frame=case['frame'],status='MEASURED' if MASK not in state[:eot] else 'BUDGET_INCOMPLETE',
                nfe=len(trace),continuation_s=perf_counter()-t0,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                span=span,revoked=revoked,hard=hard,soft=soft,start_state=start_state,trace=trace,raw_ids=state,
                ids=state[:eot],eot=eot,text=text,target_text=tok.decode([state[j] for j in span],skip_special_tokens=False),
                span_complete=valid,body_masks=state[:eot].count(MASK),
                native_prefix_calls=case['frame']-1)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--preflight',action='store_true')
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    path=WORK/'freeze.json'
    frozen=read(path)
    for item in frozen['rows']:
        verify(item['case'])
    if a.preflight:
        print('PREFLIGHT_OK',[(x['case']['image_id'],len(x['anchors'])) for x in frozen['rows']]);return
    a.out.mkdir(exist_ok=False)
    directory=ROOT/'run100'
    opt=SimpleNamespace(images=ROOT/'images',weight_receipt=ROOT/'profile/weight_verification.json')
    with (a.out/'admission.jsonl').open('x') as log,(a.out/'results.jsonl').open('x') as stream,Admission(ROOT/'gpu_locks',log),torch.inference_mode():
        tok,m,processor=setup(opt,directory,read(directory/'manifest.json'))
        for item in frozen['rows']:
            case=item['case']
            t=perf_counter()
            emb,geo=prefill(m,tok,processor,case['image_row'])
            torch.cuda.synchronize()
            sec=perf_counter()-t
            assert geo['prompt_embedding_sha256']==case['geometry']['prompt_embedding_sha256']
            for arm,hard,soft in maps(item):
                row=sparse_decode(case,item,m,tok,emb,arm,hard,soft,frozen['policy'])
                append(stream,dict(row,prefill_s_shared=sec,prefill_sha=geo['prompt_embedding_sha256']))
                stream.flush()
            del emb
    save(a.out/'complete.json',dict(freeze_sha=sha(path),images=len(frozen['rows']),branches=6*len(frozen['rows'])))

if __name__=='__main__':main()
