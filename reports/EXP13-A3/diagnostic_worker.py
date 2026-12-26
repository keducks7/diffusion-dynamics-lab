"""Run a fixed-state Oracle experiment with the archived LLaDA-V native scheduler."""
import argparse
import hashlib
import math
import json
import sys
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

ROOT=Path.cwd()
sys.path.insert(0,str(ROOT/'EXP12'))
from engine import BEngine, Admission, MASK, EOT, append, read, runtime_e8, save, setup, sha, torch, validate_path, selection

ARMS=('A','B','C','D','E','F')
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
def run(model,tok,embedding,case,native,arm,hold,context=()):
    start=perf_counter()
    first=case['frame']
    trace=native['trace']
    state=trace[first-1]['before'].copy()
    closed_block=case['block']
    target=case['target_span']
    old=dict(zip(target,case['target_token_ids'],strict=True))
    affected=case['target_pending']
    control=list(case['matched'].values())
    if arm=='E':
        affected=[j for j in target if j in case['active_writable']]
        if len(affected)<2:
            return dict(image_id=case['image_id'],arm=arm,hold=hold,status='NOT_FEASIBLE_MULTI_TOKEN',nfe=0)
    intervention_positions=control if arm=='B' else affected
    watch=sorted(set(target)|set(control))
    old.update({j:trace[first-1]['virtual'][j] for j in control})
    generator=torch.Generator(device='cuda').manual_seed(131303+case['image_id'])
    rounds=0
    records=[]; prior={}; status='MEASURED'
    engine=BEngine(model,embedding)
    raw={}
    def capture(module,inputs,output):
        raw['scores']=output[0,[engine.g+j for j in watch]].float().detach().clone()
    hook=model.lm_head.register_forward_hook(capture)
    torch.cuda.reset_peak_memory_stats()
    for block in range(closed_block,8):
        used=case['prior_block_forwards'] if block==closed_block else 0
        while used<32:
            stop=state.index(EOT) if EOT in state else 256
            eligible=[j for j in range(block*32,min((block+1)*32,stop)) if state[j]==MASK]
            if not eligible:break
            round_number=first+len(records)
            observed_state=state.copy()
            for j in context:
                assert state[j]!=MASK
                observed_state[j]=MASK
            top,probabilities,log,exact=engine.predict(observed_state,'a3')
            observations=target_inspection(log,top,state,watch,old)
            for q in observations:
                j=q['position']
                q['previous_top1_same']=q['top1']==prior[j] if j in prior else None
                prior[j]=q['top1']
            planned,native_fallback=select(top,exact,state,eligible)
            mask_predictions=[[j,int(top[j]),float(exact[j])] for j,value in enumerate(state) if value==MASK]
            if arm=='A':
                archived=trace[round_number-1]
                assert state==archived['before'] and block*32==archived['block_start']
                assert planned==archived['writes'] and native_fallback==archived['fallback']
                assert all(int(top[j])==archived['virtual'][j] for j,k in enumerate(state) if k==MASK)
                assert all(abs(float(exact[j])-p)<1e-5 for (j,_),p in zip(planned,archived['commit_probabilities'],strict=True))
            modified=[]
            if arm!='A' and block==closed_block and rounds<hold:
                for j in intervention_positions:
                    if j not in eligible:
                        continue
                    initial=int(top[j])
                    pooled=log[j]
                    best,order=pooled.topk(5)
                    delta=float(best[0]-best[1])+.01 if arm in ('B','D','E') else LOG_PENALTY
                    edited=pooled.clone()
                    if arm=='F':
                        sampled=torch.multinomial(torch.softmax(best,0),1,generator=generator)
                        winner=int(order[sampled].item())
                        post_p=float(pooled[winner].exp())
                        scores=pooled
                        delta=0.
                    else:
                        edited[initial]-=delta
                        scores=edited-torch.logsumexp(edited,dim=-1)
                        winner=int(scores.argmax())
                        post_p=float(scores[winner].exp())
                    ids=sorted(set(order.tolist())|{winner})
                    raw_values=raw['scores'][watch.index(j),ids].double()
                    raw_after=raw_values.clone()
                    raw_after[ids.index(initial)]-=delta
                    if arm in ('B','D','E'):
                        assert winner!=initial
                    modified.append(dict(position=j,original_top1=initial,edited_top1=winner if arm!='F' else initial,
                                         sampled_candidate=winner if arm=='F' else None,selected_candidate=winner,logit_delta=-delta,
                                         logits_ids=ids,raw_before=raw_values.tolist(),raw_after=raw_after.tolist(),
                                         candidate_p=post_p,old_native_logp=float(pooled[initial]),old_post_logp=float(scores[initial])))
                    top[j]=winner
                    exact[j]=post_p
            actual,fallback=select(top,exact,state,eligible)
            write_map=dict(actual)
            for edit in modified:
                edit['actual_commit']=write_map.get(edit['position'])
                edit['changed_candidate_committed']=edit['selected_candidate']!=edit['original_top1'] and edit['actual_commit']==edit['selected_candidate']
            for j,t in actual:state[j]=t
            records.append(dict(t=round_number,block=block,planned=planned,writes=actual,eligible=eligible,
                                modifications=modified,fallback=fallback,native_fallback=native_fallback,
                                target_predictions=observations,mask_predictions=mask_predictions))
            rounds+=1
            used+=1
            del log,top,exact,probabilities
        stop=state.index(EOT) if EOT in state else 256
        if MASK in state[block*32:min((block+1)*32,stop)] or not status=='MEASURED':break
        if MASK not in state[:stop]:break
    torch.cuda.synchronize()
    visible=state[:stop]
    baseline_stop=len(native['ids'])
    if arm=='A':assert state==native['raw_ids'] and len(records)==native['nfe']-first+1
    hook.remove()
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
    args=p.parse_args()
    panel=read(args.panel)
    cases=panel['cases']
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
            tasks=[(arm,args.hold or 1) for arm in ARMS] if args.stage!='dev' else [(arm,h) for h in (2,4) for arm in ('B','C','D','E','F')]
            for arm,h in tasks:
                row=run(model,tok,emb,case,native,arm,h)
                append(out,dict(row,prefill_sha=geo['prompt_embedding_sha256']))
                out.flush()
    save(args.out/'complete.json',dict(stage=args.stage,cases=len(cases),panel_sha=sha(args.panel)))

if __name__=='__main__':main()
