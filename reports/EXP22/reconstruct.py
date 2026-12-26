"""Replay legal historical states with a frozen protected-fact T2M set."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

ROOT=Path.cwd()
W=ROOT/'EXP22'
sys.path.insert(0,str(ROOT/'VEGR-v0'))
from run import Admission,BEngine,EOT,MASK,append,pick,prefill,read,save,setup,sha,torch
from engine import validate_path

def seal(ids):
    return hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()

def checked(row):
    i=row['image_id']
    native_path=W/'archives'/f'block32_threshold_090__{i}.json.gz'
    assert sha(native_path)==row['source_sha']
    n=validate_path(read(native_path))
    assert n['image_id']==i and n['text']==row['native_text']
    img=W/'images'/f'COCO_val2014_{i:012d}.jpg'
    assert sha(img)==row['image_sha']==n['image_sha256']
    c=row['selected']
    before=c['before']
    f=c['frame']
    observed=n['trace'][f-1]
    assert n['L']==(n['S'] or n['L'])==256 and n['B']==32 and n['tau']==.90
    assert before==observed['before']
    assert observed['block_start']==32*row['span_blocks'][0]
    assert len(observed['eligible'])==c['active_masks']
    assert sum(x['block_start']==observed['block_start'] for x in n['trace'][:f-1])==c['used']
    assert c['archive_remaining_nfe']==n['nfe']-f+1
    scope=set(row['scope'])
    committed={j for j in scope if before[j]!=MASK}
    sets={a:set(c[a]) for a in 'ABCG'}
    assert sets['A']==committed
    assert sets['B']<sets['C']<sets['A'] and len(sets['G'])==len(sets['B']) and sets['G']!=sets['B']
    assert sets['B'].isdisjoint(row['positive']) and sets['C'].isdisjoint(row['protected_core'])
    return n,before

def run_native_check(m,x,n,row):
    c=row['selected']
    stock=n['trace'][c['frame']-1]
    before=c['before']
    top,p,lp,conf=BEngine(m,x).predict(before,'parity')
    writes,fallback=pick(top,conf,before,stock['eligible'])
    ok=all(int(top[j])==stock['virtual'][j] for j,v in enumerate(before) if v==MASK)
    old_p=stock['commit_probabilities']
    delta=max((abs(float(conf[j])-p) for (j,_),p in zip(stock['writes'],old_p,strict=True)),default=0.)
    return dict(match=ok and writes==stock['writes'] and fallback==stock['fallback'] and delta<=1e-5,
                masked_top1_match=ok,planned_match=writes==stock['writes'],fallback_match=fallback==stock['fallback'],
                maximum_written_probability_delta=delta,nfe=1)

def span_run(m,tok,x,row,n,arm):
    c=row['selected']; scope=row['scope']; state=c['before'].copy()
    revoked=c[arm]
    for j in revoked:
        assert state[j]!=MASK
        state[j]=MASK
    start_state=state.copy()
    old=n['ids']
    engine=BEngine(m,x)
    block=row['span_blocks'][0]*32
    torch.cuda.reset_peak_memory_stats()
    start=perf_counter()
    trail=[]
    for lo in range(block,256,32):
        used=c['used'] if lo==block else 0
        while used<32 and len(trail)<c['remaining_nfe']:
            stop=state.index(EOT) if EOT in state else 256
            legal=[j for j in range(lo,min(lo+32,stop)) if state[j]==MASK]
            if not legal:
                break
            top,p,lp,conf=engine.predict(state,'exp22')
            writes,fallback=pick(top,conf,state,legal)
            watch=[j for j in scope if state[j]==MASK]
            virtual=[int(top[j]) if state[j]==MASK else state[j] for j in scope]
            signals=[]
            for j in watch:
                vals,ranked=lp[j].topk(5)
                signals.append(dict(position=j,old_id=old[j],old_p=float(p[j,old[j]]),
                                    old_rank=int((lp[j]>lp[j,old[j]]).sum())+1,
                                    top5_ids=ranked.tolist(),top5_p=vals.exp().tolist(),top1_p=float(conf[j])))
            trail.append(dict(forward=c['frame']+len(trail),block_start=lo,before=state.copy(),eligible=legal,
                              writes=writes,fallback=fallback,virtual_target=virtual,signals=signals))
            for j,t in writes:
                assert state[j]==MASK and j in legal
                state[j]=t
            del top,p,lp,conf
            used+=1
        stop=state.index(EOT) if EOT in state else 256
        if MASK in state[lo:min(lo+32,stop)] or MASK not in state[:stop]:
            break
    torch.cuda.synchronize()
    elapsed=perf_counter()-start
    body=state[:stop]
    complete=all(j<stop and state[j]!=MASK for j in scope)
    changes=[j for j,(a,b) in enumerate(zip(state,n['raw_ids'],strict=True)) if a!=b]
    assert all(c['before'][j]==MASK or j in revoked for j in changes)
    assert all(state[j]==c['before'][j] for j in row['protected_core'] if c['before'][j]!=MASK and arm in 'BC')
    return dict(key=row['key'],image_id=row['image_id'],arm=arm,record='continuation',state_sha=seal(c['before']),
                target_positions=scope,revoked=revoked,nfe=len(trail),logical_budget=c['remaining_nfe'],
                active_budget=c['block_budget'],latency_s=elapsed,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                start_state=start_state,trace=trail,status='COMPLETE' if complete and MASK not in body else 'BUDGET_INCOMPLETE',
                span_complete=complete,body_masks=body.count(MASK),effective_tokens=len(body),
                eot=stop,raw_ids=state,ids=body,changed_positions=changes,
                original_recovery=sum(state[j]==old[j] for j in revoked),recovery_denominator=len(revoked),
                target_text=tok.decode([state[j] for j in scope],skip_special_tokens=False),
                text=tok.decode(body,skip_special_tokens=True))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--preflight',action='store_true')
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    plan=W/'frozen_panel.json'
    doc=read(plan)
    assert sha(W/'protocol.json')==doc['protocol_sha']
    verified=[(r,*checked(r)) for r in doc['rows'] if r['status']=='ELIGIBLE']
    if a.preflight:
        print('PREFLIGHT',[(r['key'],r['selected']['frame'],r['selected']['block_budget']) for r,n,b in verified])
        return
    a.out.mkdir()
    directory=ROOT/'run100'
    opt=SimpleNamespace(images=W/'images',weight_receipt=ROOT/'profile/weight_verification.json')
    with (a.out/'admission.jsonl').open('x') as log,(a.out/'results.jsonl').open('x') as f,Admission(ROOT/'gpu_locks',log),torch.inference_mode():
        tok,m,proc=setup(opt,directory,read(directory/'manifest.json'))
        for row,n,b in verified:
            t=perf_counter()
            # Image parameters come from the frozen original run manifest, not replacement text.
            image=next(z for z in read(directory/'manifest.json')['panel'] if z['image_id']==row['image_id'])
            x,geo=prefill(m,tok,proc,image)
            torch.cuda.synchronize()
            ps=perf_counter()-t
            assert geo['prompt_embedding_sha256']==n['geometry']['prompt_embedding_sha256']
            start=perf_counter()
            parity=run_native_check(m,x,n,row)
            torch.cuda.synchronize()
            append(f,dict(key=row['key'],image_id=row['image_id'],record='parity',prefill_sha=geo['prompt_embedding_sha256'],
                          prefill_s=ps,parity_s=perf_counter()-start,**parity));f.flush()
            if parity['match']:
                for arm in 'ABCG':
                    r=span_run(m,tok,x,row,n,arm)
                    append(f,dict(r,prefill_sha=geo['prompt_embedding_sha256']));f.flush()
            del x
    save(a.out/'complete.json',dict(freeze_sha=sha(plan),images=len(verified)))

if __name__=='__main__':
    main()
