"""Measure original model support and offline equal-coordinate recovery."""
import argparse
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import sys

ROOT = Path.cwd()
HERE = ROOT / 'EXP23'
sys.path.insert(0,str(ROOT / 'VEGR-v0'))
from run import Admission, BEngine, MASK, EOT, append, pick, prefill, read, save, setup, sha, torch
from engine import validate_path

def checked(row):
    i = row['image_id']
    name = f'block32_threshold_090__{i}.json.gz'
    path = ROOT / 'EXP22/archives' / name if i==139623 else ROOT / 'run100/groups/block32_threshold_090/measured' / name
    assert sha(path) == row['source_sha']
    n = validate_path(read(path))
    img = HERE / 'images' / f'COCO_val2014_{i:012d}.jpg'
    assert sha(img) == row['image_sha'] == n['image_sha256']
    assert (n['S'] or n['L']) == n['L'] == 256 and n['B'] == 32 and n['tau'] == .90
    raw = n['trace'][-1]['after']
    assert raw[:255] == n['ids'] and raw[-1] == EOT and MASK not in raw
    assert [raw[j] for j in row['target']] == row['candidates']['Y0']['ids']
    return n

def measure(model, x, tok, row, n, stream, metadata):
    engine = BEngine(model,x)
    positions = row['target']
    known = {k: dict(zip(positions, v['ids'],strict=True)) for k,v in row['candidates'].items()}
    raw = n['trace'][-1]['after'].copy()
    start = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    cache = {}
    total = 0

    def emit(**fields):
        append(stream,dict(image_id=row['image_id'],**fields))
        stream.flush()

    def forward(state,eligible):
        nonlocal total
        cache_key = (tuple(state),tuple(eligible))
        if cache_key in cache:
            records, writes, fallback = cache[cache_key]
            return records,writes,fallback,0
        cap = {}
        indices = torch.tensor(eligible,device=x.device) + engine.g
        def capture(_module,_inputs,output):
            cap['logits'] = output[0,indices].float()
        hook = model.lm_head.register_forward_hook(capture)
        try:
            top,p,lp,confidence = engine.predict(state,'EXP23')
        finally:
            hook.remove()
        writes,fallback = pick(top,confidence,state,eligible)
        records=[]
        for k,j in enumerate(eligible):
            if j not in known['Y0']:
                continue
            logits = cap['logits'][k]
            vals, ids = logits.topk(5)
            candidates={}
            for title,ids_by_pos in known.items():
                v = ids_by_pos[j]
                candidates[title] = dict(id=v,logit=float(logits[v]),p=float(p[j,v]),
                                         logp=float(lp[j,v]),rank=int((lp[j]>lp[j,v]).sum())+1,
                                         raw_rank=int((logits>logits[v]).sum())+1)
            records.append(dict(position=j,candidates=candidates,
                                actual_top1=int(top[j]),actual_top1_p=float(confidence[j]),
                                raw_top5_ids=ids.tolist(),raw_top5_logits=vals.tolist()))
        cache[cache_key]=records,writes,fallback
        total+=1
        return records,writes,fallback,1

    archived = n['trace'][row['frame']-1]
    _,writes,fallback,cost = forward(archived['before'],archived['eligible'])
    assert writes==archived['writes'] and fallback==archived['fallback']
    emit(stage='parity',frame=row['frame'],writes=writes,fallback=fallback,nfe=cost,**metadata)
    state=archived['before'].copy()
    for j in positions:
        state[j]=MASK
    records,_,_,cost=forward(state,positions)
    emit(stage='support',context='FROZEN_REAL_REMASK',strength='full',seed='SHARED',
         state=state,observations=records,nfe=cost)
    for level,masks in row['strengths'].items():
        seeds=['Y0'] if level=='full' else list(known)
        for seed in seeds:
            state=raw.copy()
            for j,t in known[seed].items():
                state[j]=MASK if j in masks else t
            records,_,_,cost=forward(state,masks)
            emit(stage='support',context='OFFLINE_FIXED_NATIVE_OUTSIDE',strength=level,
                 seed=seed if level!='full' else 'SHARED',state=state,observations=records,nfe=cost)
            if level!='full' and seed not in ('Y0','Y1'):
                continue
            trace=[]
            for step in range(1,row['budget']+1):
                eligible=[j for j in masks if state[j]==MASK]
                if not eligible:
                    break
                rec,writes,fallback,cost=forward(state,eligible)
                assert writes and all(j in eligible and t!=MASK for j,t in writes)
                trace.append(dict(step=step,before=state.copy(),writes=writes,fallback=fallback,
                                  observations=rec,nfe=cost))
                for j,t in writes:
                    state[j]=t
                if any(t==EOT for _,t in writes):
                    break
            assert all(state[j]==raw[j] for j in range(len(raw)) if j not in positions)
            target=[state[j] for j in positions]
            valid=all(t not in (MASK,EOT) for t in target)
            emit(stage='recovery',strength=level,seed=seed if level!='full' else 'SHARED',
                 mask=masks,trace=trace,nfe=sum(x['nfe'] for x in trace),logical_steps=len(trace),
                 target_ids=target,target_text=tok.decode(target,skip_special_tokens=False),
                 terminal_ids=state,complete=valid,body_outside_unchanged=True,
                 exact_matches=[k for k,q in known.items() if list(q.values())==target])
    torch.cuda.synchronize()
    emit(stage='case_cost',total_nfe=total,latency_s=perf_counter()-start,
         peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--out',type=Path)
    cli.add_argument('--panel',choices=('smoke','expand'),required=True)
    cli.add_argument('--preflight',action='store_true')
    args=cli.parse_args()
    path=HERE/('frozen.json' if args.panel=='smoke' else 'frozen_expanded.json')
    plan=read(path)
    panel=plan[:1] if args.panel=='smoke' else plan[1:]
    cases=[(row,checked(row)) for row in panel]
    if args.preflight:
        print('PREFLIGHT',[(r['image_id'],r['budget']) for r,_ in cases])
        return
    args.out.mkdir()
    directory=ROOT/'run100'
    manifest=read(directory/'manifest.json')
    opt=SimpleNamespace(images=HERE/'images',weight_receipt=ROOT/'profile/weight_verification.json')
    with (args.out/'admission.jsonl').open('x') as log, (args.out/'results.jsonl').open('x') as stream,Admission(ROOT/'gpu_locks',log),torch.inference_mode():
        tok,m,proc=setup(opt,directory,manifest)
        for row,n in cases:
            start=perf_counter()
            image=next(z for z in manifest['panel'] if z['image_id']==row['image_id'])
            embeds,geo=prefill(m,tok,proc,image)
            torch.cuda.synchronize()
            assert geo['prompt_embedding_sha256']==n['geometry']['prompt_embedding_sha256']
            measure(m,embeds,tok,row,n,stream,dict(prefill_sha=geo['prompt_embedding_sha256'],prefill_s=perf_counter()-start))
    save(args.out/'complete.json',dict(freeze_sha=sha(path),cases=len(cases)))

if __name__=='__main__':
    main()
