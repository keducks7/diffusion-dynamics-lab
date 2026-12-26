"""Only compare on pairs with verified final outputs for both thresholds."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
import random
from statistics import mean

from threshold500 import write_atomic

def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))

def delta(values):
    if not values:
        return (None,None,None)
    if len(values)==1:
        return (values[0],None,None)
    rng=random.Random(248090)
    z=sorted(mean(rng.choices(values,k=len(values))) for _ in range(3000))
    return mean(values),z[74],z[2924]

def main(root):
    src={c:root/(c+'-results') for c in ('C6','C7')}
    if not all((p/'image_results.csv').exists() for p in src.values()):
        return
    records={c:{int(x['image_id']):x for x in read(p/'image_results.csv') if x['status']=='COMPLETE'} for c,p in src.items()}
    rows=[]
    a,b=records['C6'],records['C7']
    shared=sorted(a.keys()&b.keys())
    for metric in ('R1','R2','R3','actual_nfe','fallback_forwards','multiwrite_forwards'):
        pairs=[]
        for i in shared:
            x,y=a[i],b[i]
            if metric=='R3' and (x['R3_evaluable']!='True' or y['R3_evaluable']!='True'):
                continue
            if metric in ('R1','R2') and (int(x['contents'])==0 or int(y['contents'])==0):
                continue
            if metric.startswith('R'):
                bx,by=int(x[metric]=='True'),int(y[metric]=='True')
            else:
                bx,by=int(x[metric]),int(y[metric])
            pairs.append((bx,by))
        values=[y-x for x,y in pairs]
        d,lo,hi=delta(values)
        rows.append(dict(metric=metric,n_images=len(pairs),threshold_090=mean(x for x,_ in pairs) if pairs else None,
                         threshold_080=mean(y for _,y in pairs) if pairs else None,delta_080_minus_090=d,
                         ci_low=lo,ci_high=hi,up=sum(v>0 for v in values),down=sum(v<0 for v in values)))
    dyn={}
    for c,p in src.items():
        f=p/'repeat_commit_events.csv'
        by=defaultdict(list)
        if f.exists():
            for r in read(f):
                if r['status']=='ORDERED' and r['ref_complete_before_target_start']=='True':
                    by[int(r['image_id'])].append(r)
        dyn[c]=by
    both=sorted(set(shared)&dyn['C6'].keys()&dyn['C7'].keys())
    for k in ('mean_p','own_last','total_last','joint_same_frame','joint_at_completion'):
        values=[]
        for i in both:
            x=[r['late_'+k] for r in dyn['C6'][i] if r['late_'+k]!='']
            y=[r['late_'+k] for r in dyn['C7'][i] if r['late_'+k]!='']
            if x and y:
                convert=lambda v:float(v=='True') if v in ('True','False') else float(v)
                values.append((mean(map(convert,x)),mean(map(convert,y))))
        d,lo,hi=delta([y-x for x,y in values])
        rows.append(dict(metric='LATE_COPY_R3_BOTH_ARMS_'+k,n_images=len(values),
                         threshold_090=mean(x for x,_ in values) if values else None,
                         threshold_080=mean(y for _,y in values) if values else None,
                         delta_080_minus_090=d,ci_low=lo,ci_high=hi))
    q=root/'threshold_comparison.csv'
    tmp=q.with_name(q.name+'.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(q)
    write_atomic(root/'threshold_comparison_status.txt',f'Paired complete images: {len(shared)}/500\nImages with strictly ordered R3 in both arms: {len(both)}\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',required=True,type=Path)
    main(p.parse_args().root)
