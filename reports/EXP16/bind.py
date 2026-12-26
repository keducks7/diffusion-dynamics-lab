"""Gated offline gap and native active-window semantic binding comparisons."""
import argparse
import sys
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from run import ROOT,W,Admission,append,decode,prefill,read,save,setup,sha,torch,verify
from engine import run_state

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    src=W/'frozen_dev.json'
    cases={r['image_id']:r for r in read(src)['cases']}
    freeze=read(W/'c_conditions.json')
    assert freeze['frozen_sha']==sha(src)
    assert freeze['b_review_sha'] and freeze['cases']
    a.out.mkdir(exist_ok=False)
    directory=ROOT/'run100'
    options=SimpleNamespace(images=ROOT/'images',weight_receipt=ROOT/'profile/weight_verification.json')
    with (a.out/'admission.jsonl').open('x') as log,(a.out/'results.jsonl').open('x') as out,Admission(ROOT/'gpu_locks',log),torch.inference_mode():
        tok,m,processor=setup(options,directory,read(directory/'manifest.json'))
        for approved in freeze['cases']:
            case=cases[approved['image_id']]
            image=case['image_row']
            native=verify(case)
            span=case['positions']['D']
            # This stage cannot take a human witness as a passed model replacement.
            assert approved['b_model_arm'] in ('A','B','C','D','E') and approved['b_model_result_sha']
            fact=approved['condition_fact']
            common=f"{image['prompt']}\nRelevant visual information: {fact}"
            local=common+(f'\nIn the next reconstruction, express the relevant observation in the specified local sentence '
                          f'covering output positions {span[0]} through {span[-1]}. '
                          'Preserve the surrounding description and avoid repeating its facts.')
            gap='Fill the missing span with exactly one sentence. Output only the sentence.\nPrefix:\n'+case['prefix']+'\n[MISSING SENTENCE]'
            def emit(**r):
                append(out,dict(r,image_id=case['image_id'],frame=case['frame']));out.flush()
            for arm, prompt in [('C3_prefix',gap),('C3_suffix',gap+'\nSuffix:\n'+case['suffix']),
                                ('C3_visual',gap+'\nSuffix:\n'+case['suffix']+'\nRelevant visual information: '+fact)]:
                t=perf_counter()
                emb,geo=prefill(m,tok,processor,dict(image,prompt=prompt))
                torch.cuda.synchronize()
                prefill_s=perf_counter()-t
                row=decode(m,tok,emb,dict(ids=[]),arm,16016)
                emit(arm=arm,prompt=prompt,geometry=geo,protocol='OFFLINE_INDEPENDENT_INFILL',
                     prefill_s=prefill_s,**row)
                del emb
            arm_configs=[('C2_global',common,None),('C4_joint',local,None)]
            if approved.get('anchor'):
                gr=approved['anchor']
                q=gr['positions']
                assert len(q)==len(gr['correct_ids'])==len(gr['control_ids'])<len(span)
                assert q and set(q)<=set(span)
                assert all(t not in (126336,126348) for t in gr['correct_ids']+gr['control_ids'])
                # Prompt-only arms have the same target scope and use no extra writes.
                arm_configs.extend([('C5_prompt_base',local+'\nAnchor: none.',None),
                                    ('C5_prompt_correct',local+'\nAnchor: '+gr['correct_text'],None),
                                    ('C5_prompt_control',local+'\nAnchor: '+gr['control_text'],None),
                                    ('C5_fixed_correct',local,(q,gr['correct_ids'])),
                                    ('C5_fixed_control',local,(q,gr['control_ids']))])
            else:
                emit(arm='C5',status='NOT_FEASIBLE_MATCHED_ANCHOR')
            for arm,prompt,anchor in arm_configs:
                t=perf_counter()
                emb,geo=prefill(m,tok,processor,dict(image,prompt=prompt))
                torch.cuda.synchronize()
                prefill_s=perf_counter()-t
                row,_=run_state(m,tok,emb,case,native,'D',positions=span,anchor=anchor,reuse_suffix=False)
                row['arm']=arm
                emit(**row,prompt=prompt,geometry=geo,protocol='ACTIVE_BLOCK_CONDITIONED',
                     prefill_s=prefill_s,forced_positions=anchor[0] if anchor else [])
                del emb
    save(a.out/'complete.json',dict(phase='C',freeze_sha=sha(src),conditions_sha=sha(W/'c_conditions.json')))
if __name__=='__main__':
    main()
