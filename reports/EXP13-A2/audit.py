"""Reconcile EXP13-A estimands and freeze outcome-blind score-stratified review rows."""
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score
HERE=Path(__file__).resolve().parent
PRE=HERE.parent/'EXP13-A'
sys.path.insert(0,str(PRE))
from build import rows, TOK, MASK, EOT, text_segments, aligned_annotations

def save(name,obj):
    (HERE/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2))

def table(name,items):
    with (HERE/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]))
        w.writeheader()
        w.writerows(items)

def interval(draw):
    return list(map(float,np.quantile(draw,[.025,.975])))

def bootstrap(items,scores):
    grouped=defaultdict(list)
    for row in items:
        grouped[row['image_id']].append(row)
    blocks=list(grouped.values())
    def metrics(group):
        y=[v['label']=='Persistent' for v in group]
        if len(set(y))!=2:return None
        return np.array([average_precision_score(y,[scores[r['candidate_id']][m] for r in group]) for m in METHODS])
    macro=np.array([point for block in blocks if (point:=metrics(block)) is not None])
    pooled=metrics(items)
    rng=np.random.default_rng(1313)
    boot=defaultdict(list)
    for _ in range(1000):
        pick=rng.integers(0,len(blocks),size=len(blocks))
        p=metrics([r for ix in pick for r in blocks[ix]])
        if p is not None:boot['pooled'].append(p-p[0])
        valid=[v for ix in pick if (v:=cached[ix]) is not None]
        if valid:
            m=np.mean(valid,axis=0)
            boot['macro'].append(m-m[0])
    data=[]
    for j,m in enumerate(METHODS):
        for name,point,n in [('pooled',pooled,len(blocks)),('macro',macro.mean(axis=0),len(macro))]:
            lo,hi=interval(np.array(boot[name])[:,j])
            data.append(dict(method=m,statistic=name,images=n,rows=len(items),ap=point[j],delta=point[j]-point[0],low=lo,high=hi))
    return data

METHODS=('M0','M1','M2','M3','M4')
records=list(rows(PRE/'candidate_dataset.jsonl'))
score={r['candidate_id']:r['scores'] for r in rows(PRE/'detector_scores.jsonl')}
paths={s['image_id']:s for s in rows(PRE/'native_projection.jsonl.gz')}
core=[r for r in records if r['label_grade']=='REUSED_FACT_REVIEW']
by=defaultdict(list)
for r in core:
    if r['split']=='test':by[r['image_id']].append(r)
cached=[]
for group in by.values():
    y=[r['label']=='Persistent' for r in group]
    cached.append(np.array([average_precision_score(y,[score[r['candidate_id']][m] for r in group]) for m in METHODS]) if len(set(y))==2 else None)
table('bootstrap_audit.csv',bootstrap([r for r in core if r['split']=='test'],score))
witness={w['image_id']:w for w in rows(HERE.parent/'EXP7_EXP10_SEMANTIC/exp7/retrospective.jsonl')}
atomic=defaultdict(list)
for row in rows(HERE.parent/'EXP4_EXP6_COCO100/atomic_mentions.jsonl'):atomic[row['image_id']].append(row)
annotations={i:aligned_annotations(p,atomic[i]) for i,p in paths.items()}
stability={}
staged=defaultdict(list)
for r in records:staged[r['image_id']].append(r)
for i,group in staged.items():
    for r in group:
        pp=r['token_positions']
        fs=paths[i]['frames']
        now=r['denoising_step']-1
        span=tuple(r['virtual_token_ids'][j] for j in pp)
        stable=0
        for f in fs[now:min(now+5,len(fs))]:
            if tuple(f['virtual'][j] for j in pp)!=span:break
            stable+=1
        stability[r['candidate_id']]=stable

def order(r):
    return hashlib.sha256(('A2-20261216:'+r['candidate_id']).encode()).digest()

def score_bin(r):
    return min(3,int(score[r['candidate_id']]['M4']*4))

def terminal_exact(r):
    final=paths[r['image_id']]['ids']
    return all(j<len(final) and final[j]==r['virtual_token_ids'][j] for j in r['token_positions'])

buckets=defaultdict(list)
for r in records:
    if r['label']!='Ambiguous':continue
    i=r['image_id']
    stage=min(2,3*(r['denoising_step']-1)//len(paths[i]['frames']))
    key=(r['split'],'R3' in r['lexical_flags'],score_bin(r),min(stability[r['candidate_id']],3),stage)
    buckets[key].append(r)
for v in buckets.values():v.sort(key=order,reverse=True)
sample=[]; count=Counter()
while len(sample)<200:
    for key in sorted(buckets):
        pool=buckets[key]
        while pool and count[pool[-1]['image_id']]>=4:pool.pop()
        if pool and len(sample)<200:
            r=pool.pop()
            count[r['image_id']]+=1
            sample.append(r)
    if not any(buckets.values()):break

def before(path,t):
    ids=[MASK]*256
    for f in path['frames'][:t-1]:
        for j,v in f['writes']:ids[j]=v
    return ids

save('review_sample.json',[r['candidate_id'] for r in sample])
with (HERE/'review_source.jsonl').open('w') as f:
    for r in sample:
        i=r['image_id']; t=r['denoising_step']; p=paths[i]; state=before(p,t)
        pos=r['token_positions']; end=p['ids']
        history=[dict(t=h['t'],text=TOK.decode([h['virtual'][j] for j in pos],skip_special_tokens=False),
                      writes=[v for v in h['writes'] if v[0] in pos]) for h in p['frames'][t-1:] if h['block']==r['block_id']]
        matchfacts=[(x,annotations[i][tuple(x['positions'])]) for x in r['reference_pool'] if tuple(x['positions']) in annotations[i]]
        obj=dict(candidate_id=r['candidate_id'],image_id=i,split=r['split'],frame=t,virtual_span=r['candidate_span'],
                 committed_reference_pool=r['reference_pool'],reference_fact_labels=matchfacts,
                 candidate_positions=pos,writable_mask=r['prediction_positions'],
                 planned=p['frames'][t-1]['writes'],final_local=TOK.decode(end[max(0,pos[0]-2):pos[-1]+4]),
                 final_output=p['text'],same_ids_at_termination=terminal_exact(r),source_sentence_atoms=annotations[i].get(tuple(pos),[]),
                 evolution=history,first_observed=t,native_commit_step=r['native_commit_step'],span_ids=[r['virtual_token_ids'][j] for j in pos],
                 m4_score=score[r['candidate_id']]['M4'],candidate_exact_R3='R3' in r['lexical_flags'],stability=stability[r['candidate_id']],
                 trajectory_nfe=len(p['frames']))
        f.write(json.dumps(obj,ensure_ascii=False)+'\n')
save('selection_bias.json',dict(total=len(records),reused_review=len(core),exact_terminal_total=sum(terminal_exact(r) for r in records),
    by_label=[dict(label=k,rows=len(g),exact_teminal=sum(terminal_exact(r) for r in g),r3_signal=sum('R3' in r['lexical_flags'] for r in g))
              for k in ('Persistent','Transient','Normal','Ambiguous') if (g:=[r for r in records if r['label']==k])],
    sample_images=len(count),sample_rows=len(sample),sample_strata=len(buckets)))
