"""Freeze C only after B is complete and every distinct candidate has a review."""
import csv
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
frozen=HERE/'frozen_dev.json'
panel=json.loads(frozen.read_text())['cases']
b=HERE/'evidence/B_results.jsonl'
complete=HERE/'evidence/B_complete.json'
assert json.loads(complete.read_text())['freeze_sha']==sha(frozen)
observed={}
for line in b.read_text().splitlines():
    row=json.loads(line)
    assert row['status']=='MEASURED'
    observed[row['image_id'],row['arm']]=row['candidates']
assert set(observed)=={(c['image_id'],arm) for c in panel for arm in ('A','B','C','D')}
review=HERE/'b_candidate_review.csv'
data={}
with review.open() as f:
    for r in csv.DictReader(f):
        key=int(r['image_id']), r['arm'], int(r['candidate_rank'])
        assert key not in data
        assert r['candidate']==observed[key[:2]][key[2]-1]
        assert all(r[k] and r[k]!='PENDING' for k in ('visual_support','novelty','relevance','span_compatibility','echo'))
        data[key]=r
assert set(data)=={(*key,k) for key,items in observed.items() for k in range(1,len(items)+1)}
with (HERE/'freeze_validation.csv').open() as stream:
    metadata={int(row['image_id']):row for row in csv.DictReader(stream)}
conditions=[]
for c in panel:
    i=c['image_id']
    qualifying=[
        r for (ident,arm,_),r in data.items() if ident==i and arm in ('A','B','C')
        and (r['visual_support'],r['novelty'],r['relevance'],r['span_compatibility'],r['echo'])==
        ('SUPPORTED','NOVEL','RELEVANT','COMPATIBLE','NO')]
    priority={'C':0,'B':1,'A':2}
    ranked=sorted(qualifying,key=lambda r:(priority[r['arm']],int(r['candidate_rank'])))
    top=ranked[0] if ranked else None
    selected=dict(text=top['candidate'],arm=top['arm'],rank=int(top['candidate_rank'])) if top else None
    conditions.append(dict(image_id=i,autonomous=selected,oracle=metadata[i]['original_verified_answer'],
                           already_expressed=c['fact_memory'][0]['source_text']))
manifest=dict(frozen_dev_sha=sha(frozen),b_sha=sha(b),review_sha=sha(review),conditions=conditions,
              automatic_claim=False,selection_rule='First visually reviewed legitimate novel fact; order C, B, A, then emitted rank',
              controlled_method='Independent prefill with shared output window, no forced tokens, C0 native conditions')
with (HERE/'c_frozen_conditions.json').open('x') as f:json.dump(manifest,f,ensure_ascii=False,indent=2)
