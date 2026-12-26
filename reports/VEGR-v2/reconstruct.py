"""Run the frozen V2 comparisons with the verified EXP12/V0 engines."""
import argparse
import sys
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

ROOT=Path.cwd()
sys.path.insert(0,str(ROOT/'VEGR-v0'))
from run import Admission,append,prefill,read,save,setup,sha,torch,verify,sparse_decode
from engine import run_state, NativeParityError

def add_common(row,c,geo,t,source):
    return dict(row,image_id=c['image_id'],frame=c['frame'],input_tokens=geo['g0'],prefill_sha=geo['prompt_embedding_sha256'],
                prefill_s=t,absolute_position_shift=geo['g0']-c['geometry']['g0'],
                native_prefix_calls=c['frame']-1,native_full_nfe=c['frame']-1+c['archive_remaining_nfe'],source=source)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    rows=read(a.plan)['rows']
    cases=[r for r in rows if (r.get('review') or {}).get('eligible')=='YES' and r.get('layout')]
    a.out.mkdir()
    if not cases:
        save(a.out/'complete.json',dict(plan_sha=sha(a.plan),images=0,branches=0))
        return
    directory=ROOT/'run100'
    opt=SimpleNamespace(images=ROOT/'images',weight_receipt=ROOT/'profile/weight_verification.json')
    count=0
    with (a.out/'admission.jsonl').open('x') as log,(a.out/'results.jsonl').open('x') as stream,Admission(ROOT/'gpu_locks',log),torch.inference_mode():
        tok,m,proc=setup(opt,directory,read(directory/'manifest.json'))
        def encode(row):
            start=perf_counter()
            emb,geo=prefill(m,tok,proc,row)
            torch.cuda.synchronize()
            return emb,geo,perf_counter()-start
        def emit(row):
            nonlocal count
            append(stream,row)
            stream.flush()
            count+=1
        for item in cases:
            c=item['case']
            native=verify(c)
            if tuple(native['ids'])[c['positions']['D'][0]:c['positions']['D'][-1]+1]!=tuple(c['baseline_span_ids']):
                emit(dict(image_id=c['image_id'],status='NATIVE_TARGET_TOKENIZATION_MISMATCH'))
                continue
            emb,geo,t=encode(c['image_row'])
            assert geo['prompt_embedding_sha256']==c['geometry']['prompt_embedding_sha256']
            try:
                r,_=run_state(m,tok,emb,c,native,'A',reuse_suffix=False)
            except NativeParityError as error:
                emit(dict(image_id=c['image_id'],status='NATIVE_PARITY_FAILED',nfe=error.nfe,reason=str(error)))
                continue
            emit(add_common(dict(r,arm='Native'),c,geo,t,'LIVE_PARITY'))
            old=c['baseline_span_ids']
            engine_item=dict(old_ids=old,oracle_ids=old)
            d={int(j):v for j,v in item['layout']['single'].items()}
            e={int(j):v for j,v in item['layout']['joint'].items()}
            g={j:old[j-c['positions']['D'][0]] for j in e}
            arms=[('A',{}),('D',d),('E',e),('G',g)]
            for name in ('F','H'):
                if item.get(name):
                    arms.append((name,{int(j):i for j,i in item[name].items()}))
            for arm,hard in arms:
                assert set(hard)<=set(c['positions']['D']) and len(hard)<len(old)
                r=sparse_decode(c,engine_item,m,tok,emb,arm,hard,{}, {})
                emit(add_common(r,c,geo,t,'LIVE_ORIGINAL_PREFILL'))
            del emb
            prompt=c['image_row']['prompt']+'\nVisual detail for the target revision: '+item['sentence']
            conditioned,bgeo,bt=encode(dict(c['image_row'],prompt=prompt))
            r=sparse_decode(c,engine_item,m,tok,conditioned,'B',{}, {}, {})
            emit(add_common(dict(r,prompt=prompt),c,bgeo,bt,'LIVE_CONDITIONED_PREFILL'))
            del conditioned
    save(a.out/'complete.json',dict(plan_sha=sha(a.plan),images=len(cases),branches=count))

if __name__=='__main__':
    main()
