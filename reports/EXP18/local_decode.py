"""Diagnose sparse Oracle Anchor with the complete native outside-span IDs frozen."""
import argparse
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

ROOT=Path.cwd()
sys.path.insert(0,str(ROOT/'VEGR-v0'))
from run import Admission, EOT, MASK, append, prefill, read, save, setup, sha, sparse_decode, torch, verify

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--preflight',action='store_true')
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    plan=ROOT/'EXP18/frozen_panel.json'
    rows=[]
    for row in read(plan)['rows']:
        c=row['case']
        if not Path(c['source_path']).is_file():
            source=ROOT/'run100/groups/block32_threshold_090/measured'/Path(c['source_path']).name
            c=dict(c,source_path=str(source))
        native=verify(c)
        raw=native['trace'][-1]['after']
        s=c['positions']['D']
        hard={int(j):t for j,t in row['hard'].items()}
        assert native['ids']==raw[:255] and raw[255]==EOT and MASK not in raw
        assert [raw[j] for j in s]==row['old_ids']
        assert set(hard)<=set(s)
        assert len(s)-len(hard)<=min(c['block_budget'],c['remaining_nfe'])
        rows.append((row,c,raw,hard))
    if a.preflight:
        print('PREFLIGHT',[(c['image_id'],len(c['positions']['D'])-len(hard)) for _,c,_,hard in rows])
        return
    a.out.mkdir()
    directory=ROOT/'run100'
    opt=SimpleNamespace(images=ROOT/'images',weight_receipt=ROOT/'profile/weight_verification.json')
    with (a.out/'admission.jsonl').open('x') as log,(a.out/'results.jsonl').open('x') as f,Admission(ROOT/'gpu_locks',log),torch.inference_mode():
        tok,m,proc=setup(opt,directory,read(directory/'manifest.json'))
        for row,c,raw,hard in rows:
            t=perf_counter()
            x,meta=prefill(m,tok,proc,c['image_row'])
            torch.cuda.synchronize()
            ps=perf_counter()-t
            assert meta['prompt_embedding_sha256']==c['geometry']['prompt_embedding_sha256']
            s=set(c['positions']['D'])
            proxy=dict(c,before=raw.copy(),remasked=dict(c['remasked'],D=sorted(s)))
            result=sparse_decode(proxy,row,m,tok,x,'C',hard,{}, {})
            assert all(raw[j]==v for j,v in enumerate(result['raw_ids']) if j not in s)
            assert all(j in s and j not in hard for z in result['trace'] for j,v in z['writes'])
            append(f,dict(result,offline_terminal_outside=True,prefill_s=ps,prefill_sha=meta['prompt_embedding_sha256'],
                          original_state_sha=c['state_sha'],source_trace_sha=c['trace_sha'],
                          original_native_nfe=c['frame']-1+c['archive_remaining_nfe']))
            f.flush()
            del x
    save(a.out/'complete.json',dict(freeze_sha=sha(plan),images=len(rows)))

if __name__=='__main__':
    main()
