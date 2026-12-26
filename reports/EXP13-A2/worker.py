"""Run a fixed-state Oracle experiment with the archived LLaDA-V native scheduler."""
import argparse
import hashlib
import math
import sys
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

ROOT=Path.cwd()
sys.path.insert(0,str(ROOT/'EXP12'))
from engine import BEngine, Admission, MASK, EOT, append, read, runtime_e8, save, setup, sha, torch, validate_path, selection

ARMS=('A','B','C','D','E')
LOG_PENALTY=math.log(4)

def verify(case,manifest):
    i=case['image_id']
    src=ROOT/f'run100/groups/block32_threshold_090/measured/block32_threshold_090__{i}.json.gz'
    assert sha(src)==case['source_sha']
    native=validate_path(read(src))
    frame=native['trace'][case['frame']-1]
    state=frame['before']
    digest=hashlib.sha256(__import__('json').dumps(state,separators=(',',':')).encode()).hexdigest()
    assert digest==case['state_sha']
    assert native['image_sha256']==case['image_sha']
    assert frame['writes']==case['native_planned'] and frame['eligible']==case['active_writable']
    assert all(state[j]!=MASK for j in case['reference_span'])
    assert set(case['target_pending'])<set(frame['eligible'])
    image=next(x for x in manifest['panel'] if x['image_id']==i)
    return native,image

def select(top,exact,state,available):
    restricted=exact.new_full((len(state),),-torch.inf)
    restricted[available]=exact[available]
    chosen,fallback=selection(restricted,top,state,.90)
    return [[j,top[j].item()] for j in chosen.nonzero().flatten().tolist()],fallback

def target_inspection(logs,top,state,target,old):
    records=[]
    for j in target:
        if state[j]!=MASK:continue
        log=logs[j]
        prob=log.exp()
        best,ix=log.topk(5)
        records.append(dict(position=j,top1=int(top[j]),old_id=old[j],old_p=float(prob[old[j]]),
                            old_rank=int((log>log[old[j]]).sum())+1,entropy=float(-(prob*log).nan_to_num().sum()),
                            top5_ids=ix.tolist(),top5_p=best.exp().tolist()))
    return records

@torch.inference_mode()
def run(model,tok,embedding,case,native,arm,hold):
    start=perf_counter()
    first=case['frame']
    end_fact=case['native_fact_complete_at']
    trace=native['trace']
    state=trace[first-1]['before'].copy()
    closed_block=case['block']
    target=case['target_span']
    old=dict(zip(target,case['target_token_ids'],strict=True))
    affected=case['target_pending']
    control=list(case['matched'].values())
    blocks_since_trigger=0
    records=[]; prior={}; status='MEASURED'; remasked=False
    engine=BEngine(model,embedding)
    torch.cuda.reset_peak_memory_stats()
    for block in range(closed_block,8):
        used=case['prior_block_forwards'] if block==closed_block else 0
        while used<32:
            stop=state.index(EOT) if EOT in state else 256
            eligible=[j for j in range(block*32,min((block+1)*32,stop)) if state[j]==MASK]
            if not eligible:break
            round_number=first+len(records)
            banned=[]
            if block==closed_block and blocks_since_trigger<hold and arm in ('B','C'):
                banned=control if arm=='B' else affected
            available=[j for j in eligible if j not in banned]
            if not available:
                status='INCOMPLETE_EMPTY_ELIGIBLE_AFTER_VETO'
                break
            top,probabilities,log,exact=engine.predict(state,'a2')
            observations=target_inspection(log,top,state,target,old)
            for p in observations:
                j=p['position']
                p['previous_top1_same']=p['top1']==prior[j] if j in prior else None
                prior[j]=p['top1']
            planned,native_fallback=select(top,exact,state,eligible)
            if arm=='A' or arm=='E' and not remasked:
                archived=trace[round_number-1]
                assert state==archived['before'] and block*32==archived['block_start']
                assert planned==archived['writes'] and native_fallback==archived['fallback']
                assert all(int(top[j])==archived['virtual'][j] for j,k in enumerate(state) if k==MASK)
                assert all(abs(float(exact[j])-p)<1e-5 for (j,_),p in zip(planned,archived['commit_probabilities'],strict=True))
            modified=[]
            if arm=='D' and block==closed_block and blocks_since_trigger<hold:
                for j in affected:
                    if j not in eligible:continue
                    edited=log[j].clone()
                    edited[old[j]]-=LOG_PENALTY
                    norm=edited-torch.logsumexp(edited,dim=-1)
                    best,ix=norm.topk(5)
                    modified.append(dict(position=j,old_id=old[j],delta_logit=-LOG_PENALTY,
                                         old_post_p=float(norm[old[j]].exp()),native_top1=int(top[j]),
                                         edited_top1=int(ix[0]),edited_top5_ids=ix.tolist(),edited_top5_p=best.exp().tolist()))
                    top[j]=ix[0]
                    exact[j]=best[0].exp()
            actual,fallback=select(top,exact,state,available)
            assert not (set(banned)&{j for j,_ in actual})
            if round_number==first and arm in ('B','C'):
                assert set(banned)<={j for j,_ in planned}
            for j,t in actual:state[j]=t
            revoked=[]
            if arm=='E' and round_number==end_fact:
                assert block==closed_block and all(state[j]==old[j] for j in affected)
                for j in affected:state[j]=MASK
                revoked=affected
                remasked=True
            records.append(dict(t=round_number,block=block,planned=planned,writes=actual,eligible=eligible,veto=banned,
                                blocked_planned=[a for a in planned if a[0] in banned],modifications=modified,
                                fallback=fallback,native_fallback=native_fallback,revoked=revoked,target_predictions=observations))
            blocks_since_trigger+=1
            used+=1
            del log,top,exact,probabilities
        stop=state.index(EOT) if EOT in state else 256
        if MASK in state[block*32:min((block+1)*32,stop)] or not status=='MEASURED':break
        if MASK not in state[:stop]:break
    torch.cuda.synchronize()
    visible=state[:stop]
    baseline_stop=len(native['ids'])
    if arm=='A':assert state==native['raw_ids'] and len(records)==native['nfe']-first+1
    if arm=='E':assert remasked
    if MASK in visible:status='INCOMPLETE_MASK'
    elif stop<baseline_stop:status='EARLY_EOT_INELIGIBLE_FOR_QUALITY_WIN'
    return dict(image_id=case['image_id'],split=case['split'],arm=arm,hold=hold,status=status,
                eot=stop,mask_count=visible.count(MASK),logical_budget=case['remaining_nominal'],nfe=len(records),
                peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,latency_s=perf_counter()-start,
                trace=records,raw_ids=state,ids=visible,text=tok.decode(visible,skip_special_tokens=True),
                exact_full_ids=visible==native['ids'],exact_target_ids=all(j<stop and state[j]==old[j] for j in target))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--panel',type=Path,required=True)
    p.add_argument('--stage',choices=['smoke','dev','test'],required=True)
    p.add_argument('--hold',type=int,choices=[1,2,4])
    p.add_argument('--smoke-results',type=Path)
    args=p.parse_args()
    if args.stage=='dev' and args.smoke_results is None:p.error('dev requires a completed --smoke-results')
    if args.stage=='dev':
        receipt=read(args.smoke_results.parent/'complete.json')
        assert receipt['stage']=='smoke' and receipt['panel_sha']==sha(args.panel)
    if args.stage=='test' and args.hold is None:p.error('test requires development-selected --hold')
    panel=read(args.panel)
    cases=[c for c in panel['cases'] if (c['image_id'] in panel['smoke_ids'] if args.stage=='smoke' else c['split']==args.stage)]
    manifest=read(ROOT/'run100/manifest.json')
    args.out.mkdir(exist_ok=False)
    with (args.out/'admission.jsonl').open('x') as log, (args.out/'results.jsonl').open('x') as out, Admission(ROOT/'gpu_locks',log):
        receipt=ROOT/'profile/weight_verification.json'
        tok,model,processor=setup(SimpleNamespace(weight_receipt=receipt,images=ROOT/'images'),ROOT/'run100',manifest)
        for case in cases:
            native,image=verify(case,manifest)
            with torch.inference_mode():
                emb,geo=runtime_e8.prefill(model,tok,processor,image)
            assert geo['prompt_embedding_sha256']==native['geometry']['prompt_embedding_sha256']
            if args.stage=='dev':
                prior=args.smoke_results
                previous=[__import__('json').loads(line) for line in prior.open()]
                assert any(r['arm']=='A' and r['image_id']==case['image_id'] and r['status']=='MEASURED' for r in previous)
                tasks=[(arm,h) for h in (2,4) for arm in ('B','C','D')]
            else:
                tasks=[(arm,args.hold or 1) for arm in ARMS]
            for arm,h in tasks:
                if arm=='E' and not case['post_feasible']:
                    row=dict(image_id=case['image_id'],arm=arm,status='NOT_FEASIBLE',hold=h,nfe=0)
                else:row=run(model,tok,emb,case,native,arm,h)
                append(out,dict(row,prefill_sha=geo['prompt_embedding_sha256']))
                out.flush()
    save(args.out/'complete.json',dict(stage=args.stage,cases=len(cases),panel_sha=sha(args.panel)))

if __name__=='__main__':main()
