"""Run frozen V1 subsets using exactly the V0 intervention engine."""
import argparse
import sys
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

ROOT=Path.cwd()
W=ROOT/'VEGR-v1'
sys.path.insert(0,str(ROOT/'VEGR-v0'))
from run import Admission,append,prefill,read,save,setup,sha,torch,verify,sparse_decode

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--phase',choices=('ab','auto'),required=True)
    p.add_argument('--preflight',action='store_true')
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    path=W/f'freeze_{a.phase}.json'
    sheet=read(path)
    for item in sheet['rows']:
        case=item['case']
        verify(case)
        for arm in item['arms']:
            assert {int(j) for j in arm['hard']}<=set(case['positions']['D'])
            assert len(arm['hard'])<len(case['positions']['D'])
    if a.preflight:
        print('PREFLIGHT_OK',a.phase,[(r['case']['image_id'],len(r['arms'])) for r in sheet['rows']])
        return
    a.out.mkdir(exist_ok=False)
    directory=ROOT/'run100'
    opt=SimpleNamespace(images=ROOT/'images',weight_receipt=ROOT/'profile/weight_verification.json')
    count=0
    with (a.out/'admission.jsonl').open('x') as log,(a.out/'results.jsonl').open('x') as f,Admission(ROOT/'gpu_locks',log),torch.inference_mode():
        tok,m,processor=setup(opt,directory,read(directory/'manifest.json'))
        for item in sheet['rows']:
            c=item['case']
            t=perf_counter()
            emb,pre=prefill(m,tok,processor,c['image_row'])
            torch.cuda.synchronize()
            dt=perf_counter()-t
            assert pre['prompt_embedding_sha256']==c['geometry']['prompt_embedding_sha256']
            for arm in item['arms']:
                if arm.get('source'):continue
                hard={int(j):v for j,v in arm['hard'].items()}
                res=sparse_decode(c,item,m,tok,emb,arm['arm'],hard,{},sheet['policy'])
                append(f,dict(res,prefill_shared_s=dt,prefill_sha=pre['prompt_embedding_sha256'],
                              components=arm.get('components'),origin=arm.get('origin','oracle_ablation')))
                f.flush()
                count+=1
            del emb
    save(a.out/'complete.json',dict(phase=a.phase,freeze_sha=sha(path),branches=count))
if __name__=='__main__':main()
