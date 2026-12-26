"""Run the fixed EXP9-B QA comparison after native-input checks and GPU admission."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[2]
STUDY=ROOT/'checkout/experiments/postcommit_remask_20261118'
sys.path[:0]=[str(STUDY/'DVLM-Repetition'),str(STUDY/'E8')]
from generate import Admission, setup, measurement
from records import read, rows, validate_path, sha, append, save, MASK
from length_worker import generate
import runtime_e8
import torch

parser=argparse.ArgumentParser()
parser.add_argument('--preflight',action='store_true')
parser.add_argument('--out',type=Path)
args=parser.parse_args()
run=ROOT/'run100'
manifest=read(run/'manifest.json')
panel={r['image_id']:r for r in manifest['panel']}
frozen=ROOT/'exp7_exp10/exp9/frozen_states.jsonl'
cases=[]
for state in rows(frozen):
    image=state['image_id']
    image_row=panel[image]
    native_path=ROOT/'exp7_exp10/native'/f'block32_threshold_090__{image}.json.gz'
    assert sha(native_path)==state['native_sha256']
    native=validate_path(read(native_path))
    assert state['image_sha256']==native['image_sha256']==image_row['image_sha256']
    before=native['trace'][state['frame']-1]['before']
    assert hashlib.sha256(json.dumps(before,separators=(',',':')).encode()).hexdigest()==state['state_sha256']
    assert image_row['prompt']==state['Q0']
    assert any(before[p]==MASK for p in state['positions'])
    cases.append((state,image_row))
assert len(cases)==len({r['image_id'] for r,_ in cases})==6
if args.preflight:
    print('6 fixed states and source SHA values verified. No inference.')
    sys.exit(0)
if args.out is None:
    parser.error('--out is required for GPU execution')
if not args.out.resolve().is_relative_to(ROOT):
    parser.error('--out must be inside the experiment directory')
args.out.mkdir(parents=True,exist_ok=False)
options=SimpleNamespace(weight_receipt=ROOT/'profile/weight_verification.json',images=ROOT/'images')
with (args.out/'results.jsonl').open('x',encoding='utf-8') as stream, Admission(ROOT/'gpu_locks',stream):
    tok,model,processor=setup(options,run,manifest)
    for case,image_row in cases:
        question=case['review']['Q1']
        # Keep gaps, so removing MASK does not fabricate new completed clauses.
        context=case['real_before'].replace('<|mdm_mask|>','[gap]').replace('<|eot_id|>','')
        prompts={'Q1':question,'Q2':case['review']['Q2'],
                 'Q3':f'Description so far (gaps indicate unwritten text):\n{context}\n\n{question}'}
        for arm,prompt in prompts.items():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            start=perf_counter()
            embedding,geometry=runtime_e8.prefill(model,tok,processor,dict(image_row,prompt=prompt))
            torch.cuda.synchronize()
            prefill_s=perf_counter()-start
            geometry={k:geometry[k] for k in ('size','processed_shapes','vision_start','vision_end','g0')}
            start=perf_counter()
            with torch.inference_mode():
                generated=generate(model,tok,embedding,dict(L=32,B=32,S=32))
            result={k:generated[k] for k in ('ids','text','nfe','effective_length')}
            append(stream,dict(**result,arm=arm,image_id=case['image_id'],prompt=prompt,
                               geometry=geometry,visual_prefills=1,prefill_s=prefill_s,
                               generation_s=perf_counter()-start,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                               gpu=measurement()['uuid'],quality='PENDING'))
            stream.flush()
            del embedding
save(args.out/'complete.json',dict(expected_new_qa_paths=18,quality='PENDING',freeze_sha256=sha(frozen)))
