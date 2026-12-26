"""Frozen-state continuation with the archived blockwise threshold and a fixed NFE cap."""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter
import sys

ROOT=Path.cwd()
HERE=Path(__file__).resolve().parent
STUDY=ROOT/'checkout/experiments/postcommit_remask_20261118'
sys.path[:0]=[str(STUDY/'DVLM-Repetition'),str(STUDY/'PR3')]
from generate import Admission,setup,selection,measurement
from records import MASK,EOT,read,validate_path,sha,append,save
from importlib.util import spec_from_file_location, module_from_spec
worker_spec=spec_from_file_location("exp11_pr3_worker", STUDY/"PR3/worker.py")
pr3_worker=module_from_spec(worker_spec)
worker_spec.loader.exec_module(pr3_worker)
BEngine=pr3_worker.BEngine
import runtime_e8
import torch

@torch.inference_mode()
def continue_from(engine, native, case, arm, tok, limit, diagnostic=None):
    archived=native['trace']; idx=case['frame_index']; seed=archived[idx]['before']; state=seed.copy()
    for p in arm['remasked']:
        assert state[p]!=MASK
        state[p]=MASK
    first=case['block_start']
    used_in_block=sum(x['block_start']==first for x in archived[:idx])
    steps=[]
    probes=None
    start=perf_counter()
    for lo in range(first,256,32):
        used=used_in_block if lo==first else 0
        while len(steps)<limit and used<32:
            stop=state.index(EOT) if EOT in state else 256
            if lo>=stop:break
            eligible=[j for j in range(lo,min(lo+32,stop)) if state[j]==MASK]
            if not eligible:break
            top,p,lp,confidence=engine.predict(state,'same_state')
            if not steps and diagnostic is not None:
                queries, tokens=diagnostic
                chosen=lp[queries,tokens]
                probes=dict(queries=queries,token_ids=tokens,
                            logp=chosen.tolist(),rank=(lp[queries]>chosen[:,None]).sum(-1).add(1).tolist())
                probes['distribution']=lp[queries].cpu()
            scores=confidence.new_full((256,),-torch.inf)
            scores[eligible]=confidence[eligible]
            chosen,fallback=selection(scores,top,state,.90)
            pos=chosen.nonzero().flatten().tolist()
            ids=top[pos].tolist()
            if arm['arm']=='A':
                prior=archived[idx+len(steps)]
                pred=[top[j].item() for j,t in enumerate(state) if t==MASK]
                ref=[prior['virtual'][j] for j,t in enumerate(state) if t==MASK]
                assert prior['before']==state and prior['block_start']==lo and pred==ref,(case['image_id'],prior['forward'],'virtual')
                assert list(map(list,zip(pos,ids)))==prior['writes'] and fallback==prior['fallback'],(case['image_id'],prior['forward'],'writes')
                assert all(abs(v-u)<1e-5 for v,u in zip(confidence[pos].tolist(),prior['commit_probabilities'],strict=True))
            for j,t in zip(pos,ids,strict=True):
                state[j]=t
            steps.append(dict(block_start=lo,writes=list(map(list,zip(pos,ids))),fallback=fallback,probabilities=confidence[pos].tolist()))
            del top,p,lp,confidence,scores,chosen
            used+=1
        stop=state.index(EOT) if EOT in state else 256
        if lo>=stop or MASK not in state[:stop]:break
        if MASK in state[lo:min(lo+32,stop)]:break
    torch.cuda.synchronize()
    ids=state[:stop]
    valid=MASK not in ids
    if arm['arm']=='A':
        assert valid and ids==native['ids'] and state==archived[-1]['after'] and len(steps)==limit
    changed=[j for j,(x,y) in enumerate(zip(archived[-1]['after'],state,strict=True)) if x!=y]
    result=dict(image_id=case['image_id'],frame=case['frame'],arm=arm['arm'],ids=ids,raw_ids=state,
                text=tok.decode(ids,skip_special_tokens=True),status='MEASURED' if valid else 'BUDGET_INCOMPLETE',
                requested_span=arm['positions'],remasked_positions=arm['remasked'],changed_vs_native=changed,
                changes_outside_span=[j for j in changed if j not in arm['positions']],
                changed_committed_on_entry=[j for j in changed if seed[j]!=MASK],nfe=len(steps),budget=limit,
                new_prefills=0,remaining_mask=ids.count(MASK),eot=stop if stop<256 else None,
                effective_length=len(ids),trace=steps,generation_s=perf_counter()-start,
                peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    return result,probes

def add_case(m,tok,proc,c,stream,only_a=False,dry_marker=None):
    path=Path(c['native_path']);assert sha(path)==c['native_sha256']
    native=validate_path(read(path))
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        tic=perf_counter()
        embeds,geo=runtime_e8.prefill(m,tok,proc,c['image_row'])
        torch.cuda.synchronize()
    prefill_s=perf_counter()-tic
    assert geo['prompt_embedding_sha256']==native['geometry']['prompt_embedding_sha256']
    limit=c['original_nfe']-c['frame_index']
    engine=BEngine(m,embeds)
    values={}
    for plan in c['arms'][:1] if only_a else c['arms']:
        arm=plan['arm']
        if plan['status']=='NO_COMMITTED_TOKENS':
            out=dict(values['A'],arm=arm,status='REUSED_IDENTICAL_INPUT',requested_span=plan['positions'],
                     generation_s=0,nfe=0,logical_reused_nfe=limit)
        elif plan['status']!='READY':
            out=dict(image_id=c['image_id'],frame=c['frame'],arm=arm,status=plan['status'],
                     requested_span=plan['positions'],closed_block_positions=plan['closed_block_positions'],nfe=0,budget=limit)
        else:
            torch.cuda.reset_peak_memory_stats()
            out,_=continue_from(engine,native,c,plan,tok,limit)
        if arm=='A':
            values['A']=out.copy()
            out.update(new_prefills=1,prefill_s=prefill_s,native_parity=True)
        append(stream,out);stream.flush()
        if arm=='A' and dry_marker is not None:
            save(dry_marker,dict(image_id=c['image_id'],card=measurement(),verified_native_nfe=out['nfe']))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--dry-only',action='store_true')
    args=parser.parse_args()
    config=read(HERE/'experiment_config.json')
    run=ROOT/'run100'
    assert sha(ROOT/'profile/weight_verification.json')==config['weight_receipt_sha256']
    args.out.mkdir(exist_ok=False)
    options=SimpleNamespace(weight_receipt=ROOT/'profile/weight_verification.json',images=ROOT/'images')
    with (args.out/'run_log.txt').open('x') as log, (args.out/'reconstruction_results.jsonl').open('x') as stream, Admission(ROOT/'gpu_locks',log):
        tok,m,proc=setup(options,run,read(run/'manifest.json'))
        # Cases ordered by remaining native budget for earliest closed-loop failure.
        cases=sorted(config['cases'],key=lambda c:c['original_nfe']-c['frame_index'])
        add_case(m,tok,proc,cases[0],stream,only_a=args.dry_only,dry_marker=args.out/'dry_passed.json')
        if not args.dry_only:
            for c in cases[1:]:
                add_case(m,tok,proc,c,stream)
        save(args.out/'complete.json',dict(dry_only=args.dry_only,cases=1 if args.dry_only else len(cases),config_sha256=sha(HERE/'experiment_config.json')))
