"""EXP17-A/B: six live arms per verified grid, and offline edits."""
import argparse
import sys
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

ROOT=Path.cwd()
sys.path.insert(0,str(ROOT/'EXP12'))
from v0_engine import Admission, append, prefill, read, save, setup, sha, torch, verify, sparse_decode
from engine import NativeParityError,run_state

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--preflight',action='store_true')
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    source=ROOT/'EXP17/frozen_plan.json'
    plan=read(source)
    cases=[]
    for row in plan['rows']:
        case=row['case']
        native=verify(case)
        s=case['positions']['D']
        assert [native['ids'][j] for j in s]==case['baseline_span_ids']
        if row['status']=='ELIGIBLE':
            cases.append((row,case,native))
    if a.preflight:
        print('PREFLIGHT',[(c['image_id'],c['frame'],len(c['positions']['D'])) for _,c,_ in cases])
        return
    a.out.mkdir()
    directory=ROOT/'run100'
    opt=SimpleNamespace(images=ROOT/'images',weight_receipt=ROOT/'profile/weight_verification.json')
    with (a.out/'admission.jsonl').open('x') as log,(a.out/'results.jsonl').open('x') as out,Admission(ROOT/'gpu_locks',log),torch.inference_mode():
        tok,m,proc=setup(opt,directory,read(directory/'manifest.json'))
        count=0
        def put(row):
            nonlocal count
            append(out,row)
            out.flush()
            count+=1
        def make_prefill(image):
            begin=perf_counter()
            x,geo=prefill(m,tok,proc,image)
            torch.cuda.synchronize()
            return x,geo,perf_counter()-begin
        for row,c,native in cases:
            span=c['positions']['D']
            for j,t in enumerate(row['oracle_ids']):
                assert 0<=t<tok.vocab_size,(j,t)
            emb,geo,elapsed=make_prefill(c['image_row'])
            assert geo['prompt_embedding_sha256']==c['geometry']['prompt_embedding_sha256']
            common=dict(prefill_sha=geo['prompt_embedding_sha256'],prefill_s_shared=elapsed,input_tokens=geo['g0'],
                        absolute_target_shift=0,oracle_fact=row['oracle_fact'],
                        original_nfe=c['frame']-1+c['archive_remaining_nfe'])
            try:
                r,_=run_state(m,tok,emb,c,native,'A',reuse_suffix=False)
            except NativeParityError as e:
                put(dict(image_id=c['image_id'],status='NATIVE_PARITY_FAILED',arm='Native',
                         nfe=e.nfe,reason=str(e),**common))
                continue
            put(dict(r,**common)|dict(arm='Native'))
            for arm in ('A','D','E','F'):
                hard={int(j):t for j,t in row.get(arm,{}).items()}
                assert all(j in span for j in hard)
                r=sparse_decode(c,row,m,tok,emb,arm,hard,{}, {})
                assert all(r['raw_ids'][j]==t for j,t in hard.items())
                assert all(c['before'][j]==126336 or j in c['remasked']['D'] or t==c['before'][j]
                           for j,t in enumerate(r['raw_ids']))
                put(dict(r,**common))
            del emb
            prompt=c['image_row']['prompt']+'\nFor the reconstructed sentence, use this visual fact: '+row['oracle_fact']
            emb,bgeo,bs=make_prefill(dict(c['image_row'],prompt=prompt))
            r=sparse_decode(c,row,m,tok,emb,'B',{}, {}, {})
            b=dict(common,prefill_sha=bgeo['prompt_embedding_sha256'],prefill_s_shared=bs,
                   input_tokens=bgeo['g0'],absolute_target_shift=bgeo['g0']-geo['g0'])
            put(dict(r,prompt=prompt,**b))
            del emb
    save(a.out/'complete.json',dict(freeze_sha=sha(source),rows=count))

if __name__=='__main__':
    main()
