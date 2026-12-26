"""EXP14-P native scheduling, prompt baselines, and finite block interventions."""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from PIL import Image

ROOT=Path.cwd()
W=ROOT/'EXP14-P'
sys.path.insert(0,str(ROOT/'EXP12'))
from engine import BEngine, Admission, MASK, EOT, append, read, runtime_e8, save, setup, sha, torch, validate_path, selection

INSTRUCTION='Rewrite the description in English. Express each fact only once. Preserve supported visual details and do not infer or invent details. Return only the revised description.'
PROMPT_ONLY='Please describe the image in detail. Express each visual fact only once and avoid restating it in a closing summary.'
SEEDS=(14141,14143,14147)

def memory(text):
    """Extract distinct declarative clauses from model text alone, as unverified memory."""
    clauses=re.split(r'(?<=[.!?])\s+|;|\n+',text)
    output={}
    for clause in clauses:
        clause=clause.strip()
        if len(clause.split())<4 or re.match(r'(?i)^(overall|in summary|this image captures)',clause):continue
        match=re.search(r'(?i)\b(is|are|has|have|wears|holds|shows|stands|sits|contains)\b',clause)
        if not match:continue
        subject=clause[:match.start()].strip()
        predicate=clause[match.start():].strip(' .')
        key=' '.join(re.findall(r'[a-z0-9]+',f'{subject} {predicate}'.lower()))
        output.setdefault(key,f'{subject} | {predicate}')
    return list(output.values())

def instruction(arm,case):
    if arm=='B':return PROMPT_ONLY,[]
    facts=memory(case['native']) if arm=='F' else []
    prompt=f'{INSTRUCTION}\nOriginal description:\n{case["native"]}'
    if arm=='F':prompt+='\nUnverified facts extracted from that description:\n'+'\n'.join(facts)
    return prompt,facts

def prefill(model,tok,processor,image,blank=None):
    if blank is None:return runtime_e8.prefill(model,tok,processor,image)
    original=runtime_e8.IMAGES
    with Image.open(original/image['image']) as im:
        Image.new('RGB',im.size).save(blank)
    runtime_e8.IMAGES=blank.parent
    try:
        return runtime_e8.prefill(model,tok,processor,image,image_name=blank.name,image_sha=sha(blank))
    finally:runtime_e8.IMAGES=original

def pick(top,confidence,state,eligible):
    restricted=confidence.new_full((256,),-torch.inf)
    restricted[eligible]=confidence[eligible]
    selected,fallback=selection(restricted,top,state,.90)
    return [[j,int(top[j])] for j in selected.nonzero().flatten().tolist()],fallback

def make_branch(case,native,arm):
    b=case['block'];idx=b['frame']-1
    ref=native['trace'][idx]
    state=ref['before'].copy();start=32*b['block']
    if b['state_sha']!=hashlib.sha256(json.dumps(state,separators=(',',':')).encode()).hexdigest():
        raise ValueError('State SHA mismatch')
    focus=[j for j in b['target_span'] if start<=j<start+32 and (EOT not in state or j<state.index(EOT))]
    pending=[j for j in focus if state[j]==MASK]
    assert pending and set(pending)<=set(ref['eligible'])
    assert all(state[j]!=MASK for j in b['reference_span'])
    revoked=[j for j in focus if arm=='C' and state[j]!=MASK and state[j]!=EOT]
    if arm=='C' and (len(focus)<2 or len(ref['eligible'])+len(revoked)>32-b['prior_block_forwards']):
        return None
    for j in revoked:state[j]=MASK
    return state,focus,pending,revoked

@torch.inference_mode()
def decode(model,tok,emb,case,arm,seed,native=None,condition=None):
    p2=native is not None
    b=case['block'] if p2 else None
    definition=make_branch(case,native,arm) if p2 else ([MASK]*256,[],[],[])
    if definition is None:return dict(status='NOT_FEASIBLE_JOINT_BUDGET',trace=[],nfe=0)
    state,focus,pending,revoked=definition
    first=b['frame'] if p2 else 1
    start_block=b['block'] if p2 else 0
    prior_used=b['prior_block_forwards'] if p2 else 0
    scope=focus if arm=='C' else pending
    history=[]
    rng=torch.Generator(device='cuda').manual_seed(seed)
    engine=BEngine(model,emb)
    torch.cuda.reset_peak_memory_stats()
    clock=perf_counter()
    stop=256
    for block in range(start_block,8):
        used=prior_used if block==start_block else 0
        while used<32:
            stop=state.index(EOT) if EOT in state else 256
            eligible=[j for j in range(block*32,min(block*32+32,stop)) if state[j]==MASK]
            if not eligible:break
            before=state.copy()
            top,prob,log,exact=engine.predict(state,'exp14p')
            native_writes,fallback=pick(top,exact,state,eligible)
            if p2 and not history and not revoked:
                ref=native['trace'][first-1]
                assert native_writes==ref['writes']
                assert all(int(top[j])==ref['virtual'][j] for j,t in enumerate(state) if t==MASK)
            options=[]
            force=None
            if p2 and block==start_block and len(history)<(2 if arm=='C' else 1):
                for j in sorted(set(scope)&set(eligible)):
                    scores,ids=log[j].topk(5)
                    values=[(int(k),float(x.exp())) for k,x in zip(ids,scores) if int(k)!=EOT]
                    if not values:continue
                    if arm in ('B','C'):
                        sample=int(torch.multinomial(torch.softmax(scores/0.7,dim=0),1,generator=rng))
                        token=int(ids[sample])
                        if token==EOT:continue
                        options.append(dict(position=j,native=int(top[j]),sampled=token,prob=float(prob[j,token]),top5=values))
                        top[j]=token
                        exact[j]=prob[j,token]
                if arm=='D' and not history:
                    candidates=[j for j,_ in native_writes if j in pending and int(top[j])!=EOT]
                    if candidates:
                        j=candidates[0]
                        ordinary=[k for k,_ in native_writes if k not in focus and int(top[k])!=EOT and abs(float(exact[j]-exact[k]))<=.1]
                        if ordinary:
                            matched=min(ordinary,key=lambda k:(abs(float(exact[j]-exact[k])),abs(j-k),k))
                            anchor=j if condition=='target' else matched
                            raw,int_ids=log[anchor].topk(5)
                            alt=next((int(v) for v in int_ids if int(v) not in (EOT,int(top[anchor]))),None)
                            if alt is not None:force=(anchor,alt)
                    if force is None:
                        return dict(status='NOT_FEASIBLE_MATCHED_COMMIT',trace=[dict(before=before,native_writes=native_writes)],nfe=1,
                                    latency_s=perf_counter()-clock,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
            writes,fallback=pick(top,exact,state,eligible)
            if force is not None:
                assert any(j==force[0] for j,_ in writes)
                writes=[[j,force[1] if j==force[0] else token] for j,token in writes]
            for j,t in writes:state[j]=t
            history.append(dict(t=first+len(history),block=block,before=before,writes=writes,native_writes=native_writes,
                                fallback=fallback,samples=options,forced=force))
            used+=1
            del top,prob,log,exact
        stop=state.index(EOT) if EOT in state else 256
        if MASK in state[block*32:min(block*32+32,stop)] or MASK not in state[:stop]:break
    torch.cuda.synchronize()
    ids=state[:stop]
    return dict(status='MEASURED' if MASK not in ids else 'INCOMPLETE_MASK',trace=history,nfe=len(history),eot=stop,
                visible_tokens=len(ids),mask_count=ids.count(MASK),ids=ids,text=tok.decode(ids,skip_special_tokens=True),
                exact_original=ids==case['ids'],revoked=revoked,latency_s=perf_counter()-clock,
                peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--phase',choices=['p1','p2'],required=True)
    parser.add_argument('--panel',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=False)
    mpath=ROOT/'run100'
    manifest=read(mpath/'manifest.json')
    images={r['image_id']:r for r in manifest['panel']}
    cases=read(args.panel)['cases']
    opt=SimpleNamespace(images=ROOT/'images',weight_receipt=ROOT/'profile/weight_verification.json')
    with (args.out/'admission.jsonl').open('x') as log,(args.out/'results.jsonl').open('x') as f,Admission(ROOT/'gpu_locks',log),torch.inference_mode():
        tok,m,processor=setup(opt,mpath,manifest)
        for case in cases:
            i=case['image_id']; img=images[i]
            assert sha(ROOT/'images'/img['image'])==case['image_sha']
            def emit(**row):
                append(f,dict(image_id=i,phase=args.phase,split=case['split'],stratum=case['stratum'],**row))
                f.flush()
            if args.phase=='p1':
                emit(arm='A',status='ARCHIVE_NATIVE',text=case['native'],ids=case['ids'],nfe=0,total_nfe=case['native_nfe'],
                     total_latency_s=case['native_latency_s'],visible_tokens=len(case['ids']))
                if case['deletion']:emit(arm='C',nfe=0,**case['deletion'])
                for arm in ('B','D','E','F'):
                    prompt,facts=instruction(arm,case)
                    png=args.out/f'{i}_blank.png' if arm=='D' else None
                    before=perf_counter()
                    emb,geo=prefill(m,tok,processor,dict(img,prompt=prompt),png)
                    seconds=perf_counter()-before
                    row=decode(m,tok,emb,case,arm,SEEDS[0])
                    base_calls=0 if arm=='B' else case['native_nfe']
                    base_s=0 if arm=='B' else case['native_latency_s']
                    emit(arm=arm,prompt=prompt,fact_memory_unverified=facts,visual='blank_same_size' if png else 'real',
                         prefill_sha=geo['prompt_embedding_sha256'],prefill_s=seconds,visual_tokens=geo['vision_end']-geo['vision_start'],
                         total_nfe=base_calls+row['nfe'],total_latency_s=base_s+seconds+row['latency_s'],**row)
                    del emb
            elif case['block']:
                path=ROOT/f'run100/groups/block32_threshold_090/measured/block32_threshold_090__{i}.json.gz'
                assert sha(path)==case['source_sha']
                native=validate_path(read(path));assert native['ids']==case['ids']
                emb,geo=prefill(m,tok,processor,img)
                assert geo['prompt_embedding_sha256']==native['geometry']['prompt_embedding_sha256']
                emit(arm='A',status='ARCHIVE_NATIVE',text=case['native'],ids=case['ids'],nfe=0,total_nfe=case['native_nfe'])
                for arm in ('B','C','D'):
                    conditions=('target','ordinary') if arm=='D' and case['split']=='dev' else ('sample',) if arm!='D' else ()
                    for condition in conditions:
                        for seed in (SEEDS[0],) if arm=='D' else SEEDS:
                            emit(arm=arm,seed=seed,condition=condition,**decode(m,tok,emb,case,arm,seed,native,condition))
                del emb
    save(args.out/'complete.json',dict(phase=args.phase,panel_sha=sha(args.panel),images=len(cases)))

if __name__=='__main__':main()
