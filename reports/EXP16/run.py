"""EXP16 independent QA and sentence generation, using the pinned threshold decoder."""
import argparse
import json
import sys
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

ROOT=Path.cwd()
W=ROOT/'EXP16'
sys.path.insert(0,str(ROOT/'EXP14-P'))
from worker import Admission,append,decode,prefill,read,save,setup,sha,torch
sys.path.insert(0,str(ROOT/'EXP12'))
from engine import verify

REPLACE=("Replace the specified repetitive sentence with one coherent sentence that introduces relevant "
         "visual information supported by the image. Preserve the surrounding meaning and do not repeat "
         "facts already expressed. Output only the replacement sentence.")

def planned_a(case):
    q=case['a_questions']
    for arm in ('B','C'):
        for picture in ('real','blank'):
            yield f'{arm}_{picture}',q[arm],picture

def planned_b(case,conditions):
    base=f"{REPLACE}\nPrefix:\n{case['prefix']}\nSpecified repetitive sentence:\n{case['sentence']}\nSuffix:\n{case['suffix']}"
    yield 'A',base,'blank'
    yield 'B',base,'real'
    if conditions.get('qa'):
        yield 'C',base+'\nVisual information: '+conditions['qa'],'real'
    yield 'D',base+'\nVisual information: '+conditions['oracle'],'real'
    yield 'E',base+'\nVisual information: '+conditions['irrelevant'],'real'

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--phase',choices=('A','B'),required=True)
    p.add_argument('--preflight',action='store_true')
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    panel=W/'frozen_dev.json'
    cases=read(panel)['cases']
    for c in cases:verify(c)
    if a.preflight:
        print('PREFLIGHT_OK',[c['image_id'] for c in cases])
        return
    choices={}
    if a.phase=='B':
        selected=read(W/'b_conditions.json')
        assert selected['frozen_sha']==sha(panel)
        choices={c['image_id']:c for c in selected['rows']}
        assert set(choices)=={c['image_id'] for c in cases}
    a.out.mkdir(exist_ok=False)
    directory=ROOT/'run100'
    options=SimpleNamespace(images=ROOT/'images',weight_receipt=ROOT/'profile/weight_verification.json')
    with (a.out/'admission.jsonl').open('x') as log,(a.out/'results.jsonl').open('x') as out,Admission(ROOT/'gpu_locks',log),torch.inference_mode():
        tok,model,processor=setup(options,directory,read(directory/'manifest.json'))
        for case in cases:
            i=case['image_id']
            methods=planned_a(case) if a.phase=='A' else planned_b(case,choices[i])
            pairs={}
            for arm,prompt,picture in methods:
                t=perf_counter()
                blank=a.out/f'{i}_blank.png' if picture=='blank' else None
                embedding,geo=prefill(model,tok,processor,dict(case['image_row'],prompt=prompt),blank)
                torch.cuda.synchronize()
                pp=perf_counter()-t
                vision=geo['vision_end']-geo['vision_start']
                prefill_sha=geo['prompt_embedding_sha256']
                geometry=(embedding.shape[1],vision,prefill_sha)
                pair=arm.split('_')[0] if a.phase=='A' else 'text_image' if arm in 'AB' else arm
                if pair in pairs:
                    assert pairs[pair][:2]==geometry[:2] and pairs[pair][2]!=geometry[2]
                pairs[pair]=geometry
                row=decode(model,tok,embedding,dict(ids=[]),arm,16016)
                append(out,dict(image_id=i,arm=arm,prompt=prompt,visual=picture,prefill_s=pp,
                                visual_token_count=vision,input_tokens=embedding.shape[1],prefill_sha=prefill_sha,**row))
                out.flush()
                del embedding
    save(a.out/'complete.json',dict(phase=a.phase,case_count=len(cases),freeze_sha=sha(panel)))

if __name__=='__main__':main()
