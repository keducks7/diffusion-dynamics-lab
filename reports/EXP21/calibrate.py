"""Select thresholds on development images only; publish fixed operating points."""
import json
from time import perf_counter

from common import H,jl,write
from decision import METHODS,decisions,prepare,reference_tables

FALSE_RATES=(0.,.01,.03,.05)
COVERS=(.10,.25,.50)
PRIMARY='FPR_.01'

def main():
    t=perf_counter()
    rows=[r for r in jl(H/'evidence/runtime_candidates.jsonl') if r['split']=='dev']
    truth={(r['image_id'],r['j']):r['safe'] for r in jl(H/'EXP-A/development_labels.jsonl')}
    assert set(truth)=={(r['image_id'],r['j']) for r in rows}
    tables=reference_tables(rows)
    by=prepare(rows,tables)
    gold=sum(truth.values());neg=len(truth)-gold
    limits=[];frozen={}
    for method in METHODS:
        thresholds=sorted({2.,*(r['actions'][method][0] for xs in by.values() for r in xs
                              if method in r['actions'] and r['actions'][method][1]['guard'])})
        path=[]
        for tau in thresholds:
            hit=miss=0
            for r,_,action in decisions(by,method,tau):
                if action=='DELETE':
                    if truth[r['image_id'],r['j']]:
                        hit+=1
                    else:
                        miss+=1
            path.append(dict(threshold=tau,safe_actions=hit,harm_actions=miss,
                             dev_safe_coverage=hit/gold,dev_normal_harm=miss/neg))
        chosen={}
        for cap in FALSE_RATES:
            suffix=f'{cap:.2f}'.removeprefix('0')
            name=f'FPR_{suffix}'
            chosen[name]=max((r for r in path if r['dev_normal_harm']<=cap),
                             key=lambda r:(r['safe_actions'],-r['harm_actions'],r['threshold']))
        for goal in COVERS:
            name=f'COVER_{goal:.2f}'
            chosen[name]=min(path,key=lambda r:(abs(r['dev_safe_coverage']-goal),r['harm_actions'],-r['threshold']))
        frozen[method]={k:v['threshold'] for k,v in chosen.items()}
        limits.extend(dict(method=method,operating_point=k,**v) for k,v in chosen.items())
    output=dict(primary=PRIMARY,thresholds=frozen,reference_rank_tables=tables,dev_safe_candidates=gold,dev_other_candidates=neg,
                dev_image_ids=sorted(by),cpu_calibration_s=perf_counter()-t)
    (H/'evidence/frozen_thresholds.json').write_text(json.dumps(output,indent=2)+'\n')
    write(H/'EXP-A/development_operating_points.csv',limits)
    print(len(by),gold,neg,'development only')

if __name__=='__main__':
    main()
