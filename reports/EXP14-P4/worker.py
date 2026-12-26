"""One-frame planned commitment decoupling with full native continuation."""
import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT/'EXP14-P'))
from worker import BEngine, Admission, EOT, MASK, append, pick, prefill, read, save, setup, sha, torch, validate_path

def first_prediction(engine, m, before, eligible):
    captured = {}
    def capture(_, __, logits):
        subset = logits[0, engine.g + torch.tensor(eligible,device=logits.device)].float()
        captured['logits'] = subset.topk(10)
    handle = m.lm_head.register_forward_hook(capture)
    start = perf_counter()
    try:
        top, prob, log, confidence = engine.predict(before, 'shared_trigger')
        torch.cuda.synchronize()
        elapsed = perf_counter()-start
    finally:
        handle.remove()
    values, ids = captured['logits']
    return top,prob,log,confidence,dict(zip(eligible,[
        list(zip([int(t) for t in row_ids],[float(v) for v in row_values]))
        for row_ids,row_values in zip(ids.tolist(),values.tolist(),strict=True)
    ],strict=True)),elapsed

def alternative_draw(log, top, scope, seed, conditioned, banned):
    rng = torch.Generator(device='cuda').manual_seed(seed)
    result = []
    for j in scope:
        scores, ids = log[j].topk(5)
        candidates = [(int(token),score) for token,score in zip(ids.tolist(),scores,strict=True)
                      if token not in banned and torch.isfinite(score) and (not conditioned or token!=int(top[j]))]
        if not candidates:
            return None
        sample = int(torch.multinomial(torch.softmax(torch.stack([score for _,score in candidates])/.7,0),1,generator=rng))
        token = candidates[sample][0]
        result.append((j,token))
    return result

def match_control(row, focus, writes, confidence):
    ordinary = sorted(j for j,t in writes if j not in row['target_span'] and t not in (EOT,MASK))
    choices = []
    for group in itertools.combinations(ordinary,len(focus)):
        if len(group)>1 and group[-1]-group[0]+1!=len(group):
            continue
        delta = [abs(float(confidence[j]-confidence[k])) for j,k in zip(focus,group,strict=True)]
        if max(delta) <= .10:
            choices.append((sum(delta),sum(abs(j-k) for j,k in zip(focus,group,strict=True)),group))
    return min(choices)[2] if choices else ()

def continue_path(engine, tok, before, first, row, archive, focus):
    state = before.copy()
    for j,token in first:
        assert state[j]==MASK
        state[j] = token
    first_state = state.copy()
    previous = state.copy()
    later = []
    start = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for block in range(row['block'],8):
        used = row['prior_block_forwards']+1 if block==row['block'] else 0
        while used<32:
            stop = state.index(EOT) if EOT in state else 256
            eligible = [j for j in range(block*32,min(stop,(block+1)*32)) if state[j]==MASK]
            if not eligible:
                break
            frame = row['frame']+len(later)+1
            top,prob,log,confidence = engine.predict(state,'continuation')
            writes,fallback = pick(top,confidence,state,eligible)
            reference = archive[frame-1] if frame<=len(archive) and archive[frame-1]['block_start']==block*32 else None
            changed = [[j,int(top[j]),reference['virtual'][j]] for j in eligible if reference
                       and j not in focus and reference['before'][j]==MASK and int(top[j])!=reference['virtual'][j]]
            later.append(dict(frame=frame,block=block,before=state.copy(),writes=writes,fallback=fallback,
                              other_top1_changes_same_frame=changed,archive_frame_aligned=reference is not None))
            for j,token in writes:
                assert previous[j]==MASK
                state[j]=token
            previous=state.copy()
            used+=1
            del prob,log,confidence,top
        stop = state.index(EOT) if EOT in state else 256
        if MASK in state[block*32:min(stop,(block+1)*32)] or MASK not in state[:stop]:
            break
    torch.cuda.synchronize()
    eligible_text=state[:stop]
    return dict(ids=eligible_text,text=tok.decode(eligible_text,skip_special_tokens=True),first_after=first_state,
                continuation=later,continuation_forward=len(later),end_to_end_nfe=row['frame']+len(later),
                effective_tokens=stop,mask_count=eligible_text.count(MASK),eot=stop,
                latency_s=perf_counter()-start,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                exact_native=eligible_text==row['native_ids'])

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--images',type=int,nargs='+',required=True)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=False)
    panel=read(ROOT/'EXP14-P4/frozen_panel.json')
    manifest=read(ROOT/'run100/manifest.json')
    images={r['image_id']:r for r in manifest['panel']}
    cases=[r for r in panel['rows'] if r['image_id'] in args.images]
    assert len(cases)==len(args.images)
    opt=SimpleNamespace(images=ROOT/'images',weight_receipt=ROOT/'profile/weight_verification.json')
    with (args.out/'admission.jsonl').open('x') as log, (args.out/'results.jsonl').open('x') as out, Admission(ROOT/'gpu_locks',log), torch.inference_mode():
        tok,m,processor=setup(opt,ROOT/'run100',manifest)
        banned=set(getattr(tok,'all_special_ids',()))|{EOT,MASK}
        for row in cases:
            i=row['image_id']
            path=ROOT/f'run100/groups/block32_threshold_090/measured/block32_threshold_090__{i}.json.gz'
            assert sha(path)==row['source_sha'] and sha(ROOT/'images'/images[i]['image'])==row['image_sha']
            native=validate_path(read(path));record=native['trace'][row['frame']-1]
            before=record['before']; eligible=record['eligible']
            assert hashlib.sha256(json.dumps(before,separators=(',',':')).encode()).hexdigest()==row['state_sha']
            prep=perf_counter()
            embedding,geo=prefill(m,tok,processor,images[i])
            torch.cuda.synchronize()
            prefill_s=perf_counter()-prep
            assert geo['prompt_embedding_sha256']==native['geometry']['prompt_embedding_sha256']
            engine=BEngine(m,embedding)
            top,prob,lp,confidence,raw,first_s=first_prediction(engine,m,before,eligible)
            plans,fallback=pick(top,confidence,before,eligible)
            assert plans==record['writes']==row['native_planned']
            assert all(int(top[j])==record['virtual'][j] for j,t in enumerate(before) if t==MASK)
            targets=sorted(j for j,t in plans if t!=EOT and j in row['target_span'])
            singleton=targets[:1]
            pairs=[(j,k) for j,k in zip(targets,targets[1:]) if k==j+1]
            pair=list(pairs[0]) if pairs else []
            def emit(**entry):
                append(out,dict(image_id=i,frame=row['frame'],block=row['block'],state_sha=row['state_sha'],**entry))
                out.flush()
            emit(arm='TRIGGER',native_planned=plans,raw_top10_logits=raw,before=before,focus=targets,
                 full_target=row['target_span'],visual_prefill_s=prefill_s,shared_forward=1,shared_s=first_s,fallback=fallback)
            for arm, variant, scope, seeds in [
                ('A','native',[],[None]),('B','single',singleton,panel['seeds']),
                ('C','single',singleton,panel['seeds']),('D','joint',pair,panel['seeds']),
                ('E','single',match_control(row,singleton,plans,confidence) if singleton else [],panel['seeds']),
                ('E','joint',match_control(row,pair,plans,confidence) if pair else [],panel['seeds']),
                ('F','single',singleton,panel['seeds']),('F','joint',pair,panel['seeds'])]:
                if arm!='A' and not scope:
                    emit(arm=arm,variant=variant,status='NOT_FEASIBLE_SCOPE_OR_MATCH')
                    continue
                for seed in seeds:
                    samples=alternative_draw(lp,top,scope,seed,conditioned=arm!='F',banned=banned) if scope else []
                    if samples is None:
                        emit(arm=arm,variant=variant,seed=seed,status='NOT_FEASIBLE_TOPK')
                        continue
                    changed=dict(samples); confidence_changes=[]
                    if arm in ('B','F'):
                        pt=top.clone(); cf=confidence.clone()
                        for j,token in samples:
                            pt[j]=token;cf[j]=prob[j,token]
                        writes,_=pick(pt,cf,before,eligible)
                    elif arm in ('C','D','E'):
                        writes=[[j,changed.get(j,token)] for j,token in plans]
                        assert [j for j,_ in plans]==[j for j,_ in writes]
                    else:
                        writes=plans
                    for j,token in samples:
                        confidence_changes.append(dict(position=j,original_id=int(top[j]),sample=token,p=float(prob[j,token]),
                            topk=[[int(t),float(raw_logp.exp())] for raw_logp,t in zip(*lp[j].topk(5),strict=True)],
                            written=dict(writes).get(j)==token,non_native=token!=int(top[j])))
                    child=continue_path(engine,tok,before,writes,row,native['trace'],scope)
                    if arm=='A':
                        assert child['exact_native'] and child['end_to_end_nfe']==row['native_nfe']
                    emit(arm=arm,variant=variant,seed=seed,scope=list(scope),status='MEASURED' if not child['mask_count'] else 'INCOMPLETE',
                         planned=plans,first_writes=writes,samples=confidence_changes,explicit_override=arm in ('C','D','E'),**child)
            del embedding,engine,top,prob,lp,confidence
    save(args.out/'complete.json',dict(cases=[r['image_id'] for r in cases],freeze_sha=sha(ROOT/'EXP14-P4/frozen_panel.json')))
if __name__=='__main__':main()
