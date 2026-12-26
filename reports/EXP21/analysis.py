"""Separate detection ranking from action quality and audit paired dynamic increments."""
from collections import Counter,defaultdict
import json
import math
from random import Random
from statistics import mean,median
from time import perf_counter

from common import H,csv_rows,jl,read,write
from decision import METHODS,prepare
from gold import load,mapped

def rank_metrics(rows):
    count=Counter()
    for score,label in rows:
        count[score,label]+=1
    values=sorted({s for s,y in count},reverse=True)
    pos=sum(y for _,y in rows); neg=len(rows)-pos
    hit=miss=0
    area=ap=0.0
    for t in values:
        p,n=count[t,True],count[t,False]
        area+=n*(hit+.5*p)
        hit+=p;miss+=n
        if p:
            ap+=p/pos*hit/(hit+miss)
    return area/(pos*neg),ap

def percentile(samples,fraction):
    v=sorted(samples)
    return v[round((len(v)-1)*fraction)]

def pearson(a,b):
    ma,mb=mean(a),mean(b)
    aa=sum((x-ma)**2 for x in a);bb=sum((y-mb)**2 for y in b)
    return sum((x-ma)*(y-mb) for x,y in zip(a,b,strict=True))/math.sqrt(aa*bb)

def main():
    start=perf_counter()
    docs=load()
    rows=jl(H/'evidence/runtime_candidates.jsonl')
    thresholds=read(H/'evidence/frozen_thresholds.json')
    groups=prepare(rows,thresholds['reference_rank_tables'])
    ranks=defaultdict(list)
    corr=defaultdict(list)
    availability=Counter()
    for ix,xs in groups.items():
        for row in xs:
            mapped_rows=mapped(docs[ix],row)
            if not mapped_rows or not row['actions']:
                continue
            rep=any(x['repeated_determinate'] for x in mapped_rows)
            safe=all(x['safe_content'] for x in mapped_rows)
            s=row['split']
            for m,(score,_) in row['actions'].items():
                ranks[s,m,'SEMANTIC_REPEAT_PRESENT'].append((score,rep))
                ranks[s,m,'WHOLE_CLAUSE_SAFE_ORACLE'].append((score,safe))
            for group,value in row['groups'].items():
                availability[s,group,'candidate']+=1
                availability[s,group,'available']+=value is not None
            if row.get('dynamic',{}).get('commit') is not None:
                ref=row['best']['M4']['reference']['j']
                if row['positions'] and xs[ref]['positions']:
                    static=(mean(row['positions'])-mean(xs[ref]['positions']))/255
                    corr[s].append((static,row['dynamic']['commit']))
    metrics=[]
    for (s,m,target),xs in sorted(ranks.items()):
        auc,ap=rank_metrics(xs)
        metrics.append(dict(split=s,method=m,target=target,aligned_candidate_rows=len(xs),
                            positives=sum(y for _,y in xs),AUROC=auc,AUPRC=ap))
    write(H/'EXP-A/detection_rank_metrics.csv',metrics)
    write(H/'EXP-B/dynamic_coverage.csv',[dict(split=s,group=g,aligned_candidate_n=availability[s,g,'candidate'],
                available_n=availability[s,g,'available']) for s,g in sorted({(s,g) for s,g,b in availability})])
    write(H/'EXP-B/commit_position_diagnostic.csv',[dict(split=s,n=len(xs),pearson_commit_distance_vs_static_distance=pearson(*zip(*xs)))
                                                 for s,xs in corr.items()])
    given=csv_rows(H/'EXP-D/per_image_operating_results.csv')
    pair=defaultdict(dict)
    for r in given:
        if r['split']=='test' and r['operating_point']==thresholds['primary']:
            pair[r['method']][int(r['image_id'])]=r
    baseline=pair['D0']
    ids=sorted(baseline)
    random=Random(21000)
    indices=[[random.randrange(len(ids)) for _ in ids] for _ in range(10000)]
    result=[]
    for m in ('D1','D2','D3','D4','D5'):
        d=[]
        for metric in ('valid_redundant_removed','protected_or_unknown_actions','supported_lost','strict_faithful_improvement'):
            if metric=='strict_faithful_improvement':
                per=[int(pair[m][i][metric]=='True')-int(baseline[i][metric]=='True') for i in ids]
            else:
                per=[int(pair[m][i][metric])-int(baseline[i][metric]) for i in ids]
            means=[sum(per[j] for j in p) for p in indices]
            d.append(dict(delta=sum(per),low=percentile(means,.025),high=percentile(means,.975),images_nonzero=sum(x!=0 for x in per)))
        result.extend(dict(method=m,metric=metric,**r) for metric,r in zip(('safe_redundant_removed','protected_or_unknown_actions','supported_lost','strict_faithful_improvement'),d,strict=True))
    write(H/'EXP-B/paired_bootstrap.csv',result)
    # Preserve the test-endpoint equality check without searching new thresholds.
    a=jl(H/'evidence/sealed_outputs.jsonl')
    for selection in ('FPR_.01','FPR_.03'):
        state={(r['image_id'],r['method']):r['text'] for r in a if r['operating_point']==selection}
        print(selection,'D1 vs M3 identical test texts',
              sum(state[i,'D1']==state[i,'M3'] for i in ids),'/',len(ids))
    (H/'evidence/analysis_wall_s.txt').write_text(f'{perf_counter()-start:.5f}\n')

if __name__=='__main__':
    main()
