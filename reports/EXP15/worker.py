"""Training-free visual fact acquisition and active-block reconstruction."""
import argparse
import re
import sys
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

ROOT=Path.cwd()
WORK=ROOT/'EXP15-visual'
sys.path.insert(0,str(ROOT/'EXP14-P'))
from worker import Admission, append, decode, prefill, read, save, setup, sha, torch
sys.path.insert(0,str(ROOT/'EXP12'))
from engine import run_state,verify

ACQUIRE=('Based on what is visibly present in the image, give up to three short, different visual facts. '
         'Avoid repeating any supplied observation. Each fact should name its entity and one visible '
         'attribute, action, or spatial relation. Use one line per fact. Omit uncertain facts and do not return analysis.')
REVISE=('Continue the image description. In the sentence being rewritten, prefer a visually supported detail '
        'that has not already been described. Preserve grammar and all distinct correct information. '
        'Write the description only, with no heading or copied instruction.')
EOT=126348
MASK=126336

def memory_text(case):
    records=[]
    for item in case['fact_memory']:
        fields=[f'{key}: {item[key]}' for key in ('Entity','Attribute','Action','Relation','Location') if item[key]]
        records.append('; '.join(fields))
    return '\n'.join(records)

def acquisition_prompt(case,arm):
    observed=''
    if arm=='B':observed='\nObserved text:\n'+'\n'.join(r['text'] for r in case['visible_clauses'])
    if arm in ('C','D'):observed='\nObserved structured facts, which may contain errors:\n'+memory_text(case)
    return ACQUIRE+observed

def reconstruction_prompt(case,arm,conditions):
    base=case['image_row']['prompt']
    if arm=='C0':return base
    info='None.'
    observed='None.'
    if arm in ('C2','C4'):observed=memory_text(case)
    if arm in ('C3','C4'):info=conditions['autonomous']['text']
    if arm=='C5':info=conditions['oracle']
    if arm=='C6':info=conditions['already_expressed']
    return f'{base}\n{REVISE}\nCandidate visual information: {info}\nPreviously expressed facts: {observed}'

def extract_lines(text):
    # The entire raw output is saved. Evaluation covers every distinct emitted candidate.
    items={}
    for line in re.split(r'[\r\n]+|(?<=[.!?])\s+',text):
        line=re.sub(r'^\s*(?:[-*•]|\d+[.)])\s*','',line).strip()
        if line:
            normalized=' '.join(re.findall(r"[^\W_]+",line.casefold()))
            if normalized:items.setdefault(normalized,line)
    return list(items.values())

def checked_probe(tok,case,native):
    scope=case['positions']['D']
    return scope,[native['ids'][j] for j in scope]

def acquire(case,model,tok,processor,folder,emit):
    img=case['image_row']
    paired={}
    for arm in ('A','B','C','D'):
        prompt=acquisition_prompt(case,arm)
        img_arg=dict(img,prompt=prompt)
        path=folder/f'blank_{case["image_id"]}.png' if arm=='D' else None
        torch.cuda.reset_peak_memory_stats()
        t=perf_counter()
        emb,geometry=prefill(model,tok,processor,img_arg,path)
        torch.cuda.synchronize()
        prefill_s=perf_counter()-t
        result=decode(model,tok,emb,dict(ids=[]),arm,15015)
        state=dict(prefill_sha=geometry['prompt_embedding_sha256'],
                   vision_tokens=geometry['vision_end']-geometry['vision_start'],input_tokens=emb.shape[1])
        if arm=='C':paired=state
        if arm=='D':
            assert state['vision_tokens']==paired['vision_tokens'] and state['input_tokens']==paired['input_tokens']
            assert state['prefill_sha']!=paired['prefill_sha']
        emit(arm=arm,prompt=prompt,prefill_s=prefill_s,visual='blank_same_geometry' if path else 'real',
             candidates=extract_lines(result['text']),**state,**result)
        del emb

def reconstruct(case,native,conditions,model,tok,processor,emit):
    # Numeric positions are within the fixed output window. Expanded prompt lengths are logged.
    for arm in ('C0','C1','C2','C3','C4','C5','C6'):
        if arm in ('C3','C4') and not conditions.get('autonomous'):
            emit(arm=arm,status='NOT_RUN_NO_QUALIFIED_CANDIDATE')
            continue
        img=case['image_row']
        prompt=reconstruction_prompt(case,arm,conditions)
        start=perf_counter()
        emb,geometry=prefill(model,tok,processor,dict(img,prompt=prompt))
        torch.cuda.synchronize()
        prefill_s=perf_counter()-start
        prefill_sha=geometry['prompt_embedding_sha256']
        if arm=='C0':assert prefill_sha==native['geometry']['prompt_embedding_sha256']
        scope=case['positions']['D']
        result,dist=run_state(model,tok,emb,case,native,'D',positions=scope,
                              reuse_suffix=False,probe=checked_probe(tok,case,native))
        alternatives=[]
        # Shared reference vocabulary for descriptive comparisons, never used for selection.
        words=re.findall(r"[A-Za-z]{3,}", (conditions.get('autonomous') or {}).get('text',''))
        probe_ids=sorted({int(t) for word in words if word.casefold() not in
                          {'the','and','with','this','that','has','have','there','are','was','were'}
                          for t in tok.encode(' '+word,add_special_tokens=False)
                          if int(t) not in (MASK,EOT)})
        if dist is not None:
            for j,lp in zip(scope,dist,strict=True):
                values,ids=lp.topk(5)
                reference={}
                if probe_ids:
                    ref_lp=lp[probe_ids]
                    best=float(ref_lp.max())
                    reference=dict(shared_candidate_ids=probe_ids,reference_token_mass=float(ref_lp.exp().sum()),
                                   best_reference_token_rank=int((lp>best).sum())+1)
                alternatives.append(dict(position=j,ids=ids.tolist(),p=values.exp().tolist(),**reference,
                   text=[tok.decode([i],skip_special_tokens=False) for i in ids.tolist()]))
        assert result['forced'] is None and result['revoked']==case['remasked']['D']
        assert all(case['before'][j]==MASK or j in result['revoked'] for j in result['changed_positions'])
        result['arm']=arm
        emit(**result,prompt=prompt,input_tokens=emb.shape[1],prefill_sha=prefill_sha,prefill_s=prefill_s,
             output_coordinate_shift=emb.shape[1]-int(native['geometry']['g0']),
             first_top5=alternatives,native_prefix_calls=case['frame']-1)
        del emb,dist

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--phase',choices=('B','C'),required=True)
    cli.add_argument('--out',type=Path)
    cli.add_argument('--preflight',action='store_true')
    args=cli.parse_args()
    frozen=read(WORK/'frozen_dev.json')
    cases=frozen['cases']
    if args.phase=='C' and not args.preflight:
        gate=read(WORK/'c_frozen_conditions.json')
        assert gate['frozen_dev_sha']==sha(WORK/'frozen_dev.json')
        conditions={r['image_id']:r for r in gate['conditions']}
        assert set(conditions)=={r['image_id'] for r in cases}
    archived={}
    for c in cases:
        assert c['image_sha']==sha(ROOT/'images'/c['image_row']['image'])
        archived[c['image_id']]=verify(c)
    if args.preflight:
        print('STATE_PREFLIGHT_OK',[(r['image_id'],r['frame'],len(r['remasked']['D'])) for r in cases])
        return
    args.out.mkdir(exist_ok=False)
    run=ROOT/'run100'
    options=SimpleNamespace(images=ROOT/'images',weight_receipt=ROOT/'profile/weight_verification.json')
    with (args.out/'admission.jsonl').open('x') as log,(args.out/'results.jsonl').open('x') as out,Admission(ROOT/'gpu_locks',log),torch.inference_mode():
        tok,model,processor=setup(options,run,read(run/'manifest.json'))
        for case in cases:
            def emit(**entry):
                envelope=dict(entry,image_id=case['image_id'],frame=case['frame'],phase=args.phase)
                append(out,envelope);out.flush()
            if args.phase=='B':
                acquire(case,model,tok,processor,args.out,emit)
            else:
                reconstruct(case,archived[case['image_id']],conditions[case['image_id']],model,tok,processor,emit)
    save(args.out/'complete.json',dict(phase=args.phase,case_count=len(cases),freeze_sha=sha(WORK/'frozen_dev.json')))

if __name__=='__main__':main()
