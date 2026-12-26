"""Compare observable confidence, entropy and sampled visual features on common rows."""
from collections import defaultdict
import csv
import math
from statistics import mean
import numpy as np
from sklearn.metrics import average_precision_score
import evaluate as ev
from build import HERE, rows,write_csv

def auc_ap(group,scores):
    y=[r['label']=='Persistent' for r in group]
    return average_precision_score(y,scores) if len(set(y))==2 else None

def normalize(values,ref):
    refs=sorted(ref)
    lower=np.searchsorted(refs,values,side='left')
    upper=np.searchsorted(refs,values,side='right')
    return (lower+upper)/(2*len(ref))

def main():
    items,dev,test=ev.main()
    visual={}
    for r in rows(HERE/'attention_projection.jsonl.gz'):
        for t,q,layer,mass,entropy,top,drift in r['queries']:
            visual.setdefault((r['image_id'],t,q),[]).append((mass,entropy,top,drift))
    for r in items:
        queries=[visual.get((r['image_id'],r['denoising_step'],q),[]) for q in r['prediction_positions']]
        present=[x for x in queries if x]
        r['visual_query_coverage']=len(present)/len(queries)
        for idx,key in enumerate(('visual_mass','visual_entropy','visual_top05','visual_drift')):
            buf=[mean(z[idx] for z in x if z[idx] is not None) for x in present if any(z[idx] is not None for z in x)]
            r[key]=mean(buf) if buf else None
    print('visual source images',len({i for i,t,q in visual}),flush=True)
    result=[]
    for key in ('mean_confidence','neg_entropy','visual_mass','visual_entropy','visual_top05','visual_drift'):
        a=[r for r in dev if r[key] is not None]
        b=[r for r in test if r[key] is not None]
        if len({r['label'] for r in a})<2 or len({r['label'] for r in b})<2:
            result.append(dict(feature=key,status='BLOCKED_SINGLE_CLASS',development_rows=len(a),test_rows=len(b)))
            continue
        ref=[r[key] for r in a]; bval=[r[key] for r in b]
        da=normalize(ref,ref); tb=normalize(bval,ref)
        direction=1 if auc_ap(a,da)>=auc_ap(a,-da) else -1
        if direction==-1: da,tb=1-da,1-tb
        lex=[r['scores']['M0'] for r in a]
        blex=normalize([r['scores']['M0'] for r in b],lex)
        m4=[r['scores']['M4'] for r in a]; bm4=normalize([r['scores']['M4'] for r in b],m4)
        result.append(dict(feature=key,status='MEASURED_COMMON_SUPPORT',development_rows=len(a),test_rows=len(b),
                           test_images=len({r['image_id'] for r in b}),test_positive=sum(r['label']=='Persistent' for r in b),
                           direction=direction,feature_ap=auc_ap(b,tb),m0_ap=auc_ap(b,blex),m0_plus_ap=auc_ap(b,(blex+tb)/2),
                           m4_ap=auc_ap(b,bm4),m4_plus_ap=auc_ap(b,(bm4+tb)/2),
                           mean_query_coverage=mean(r['visual_query_coverage'] for r in b) if key.startswith('visual_') else None))
    fields=list(dict.fromkeys(k for r in result for k in r))
    write_csv('feature_ablation.csv',result,fields)
    event=defaultdict(lambda:defaultdict(list))
    for r in test:
        for k in ('R1','R2','R3'):
            if k in r['lexical_flags']:
                event[k][r['image_id']].append(r)
    table=[]
    from collections import Counter
    for kind in ('R1','R2','R3'):
        flat=[r for v in event[kind].values() for r in v]
        for key in ev.CLASSES:
            table.append(dict(flag=kind,label=key,rows=sum(r['label']==key for r in flat),
                             images=len({r['image_id'] for r in flat if r['label']==key})))
    write_csv('lexical_subgroups.csv',table)
    rng=np.random.default_rng(1313)
    by=defaultdict(list)
    for r in test:by[r['image_id']].append(r)
    blocks=list(by.values())
    delta=defaultdict(list)
    for _ in range(1000):
        sample=[r for j in rng.integers(len(blocks),size=len(blocks)) for r in blocks[j]]
        y=[r['label']=='Persistent' for r in sample]
        if len(set(y))<2:continue
        base=average_precision_score(y,[r['scores']['M0'] for r in sample])
        for m in ('M1','M2','M3','M4'):
            delta[m].append(average_precision_score(y,[r['scores'][m] for r in sample])-base)
    write_csv('image_bootstrap.csv',[dict(method=k,delta_low=np.quantile(v,.025),delta_high=np.quantile(v,.975),replicates=len(v)) for k,v in delta.items()])
if __name__=='__main__':main()
