"""Summarize outcome-aligned span visibility and a strict-lead lexical baseline."""
import csv
import gzip
import json
import re
from collections import Counter
from pathlib import Path

HERE=Path(__file__).resolve().parent
PREVIOUS=HERE.parent/'EXP4_EXP6_COCO100'

def write(name, rows):
    with (HERE/name).open('w',newline='') as stream:
        csv_writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        csv_writer.writeheader()
        csv_writer.writerows(rows)

witnesses=[json.loads(l) for l in (HERE/'exp7/retrospective.jsonl').read_text().splitlines()]
assert len(witnesses)==80 and len({r['image_id'] for r in witnesses})==80
views=[]
for r3 in [False,True]:
    group=[r for r in witnesses if r['formal_R3']==r3]
    for view in ['planned','virtual','active_virtual']:
        observed=[r['lead'][view] for r in group if view in r.get('lead',{})]
        views.append(dict(repetition_type='R3-positive request' if r3 else 'pure semantic request',
                          view=view,events=len(group),observable=len(observed),lead0=observed.count(0),
                          **{f'lead_ge_{n}':sum(lead>=n for lead in observed) for n in (1,2,4,8)},
                          missing=sum(r['status']=='MISSING_MAPPING' for r in group),
                          method='ORACLE_RETROSPECTIVE'))
write('exp7/observability.csv',views)

first=[]
for path in (PREVIOUS/'events').glob('[0-9]*.gz'):
    with gzip.open(path,'rt') as stream:
        doc=json.load(stream)
    seen=set()
    for row in sorted(doc['candidates'],key=lambda r:r['forward']):
        if row['event_id'] not in seen:
            first.append(row)
            seen.add(row['event_id'])
results=[]
for kind in ('R3','PARTIAL_PHRASE'):
    subset=[r for r in first if r['kind']==kind]
    y=Counter()
    for r in subset:
        gap=None if r['label_time'] is None else r['label_time']-r['forward']
        if r['candidate_status']=='NATURALLY_DISAPPEARED':
            category='disappeared'
        elif gap==0:
            category='same_round'
        elif gap is not None and gap>0:
            category='strict_early'
        else:
            category='unresolved'
        y[category]+=1
    results.append(dict(kind=kind,images=len({r['image_id'] for r in subset}),candidates=len(subset),
                         same_round=y['same_round'],strict_early=y['strict_early'],disappeared=y['disappeared'],
                         unresolved=y['unresolved'],
                         **{f'within_{n}_strict_future':sum(r['label_time'] is not None and 1<=r['label_time']-r['forward']<=n for r in subset) for n in (1,2,4)}))
write('exp7/m0_lexical_candidates.csv',results)

def normalize(text):
    return ' '.join(re.findall(r"[^\W_]+",text.casefold()))
same=Counter()
with gzip.open(PREVIOUS/'paths.jsonl.gz','rt') as stream:
    paths=[json.loads(l) for l in stream]
primary={r['image_id']:r for r in paths if r['config']=='block32_threshold_090'}
queue=[]
for r in paths:
    if r['config'] not in ('full_top1','full_fixed_s128'):
        continue
    other=primary[r['image_id']]
    assert r['image_sha256']==other['image_sha256']
    status='REUSE_EXACT' if r['text']==other['text'] else 'NEEDS_VISUAL_REVIEW'
    same[r['config'],status]+=1
    queue.append(dict(image_id=r['image_id'],config=r['config'],image_sha256=r['image_sha256'],
                      review_status=status,text=r['text'],ids=r['ids']))
with (HERE/'exp8/b256_review_queue.jsonl').open('w') as stream:
    for row in queue:
        stream.write(json.dumps(row,ensure_ascii=False)+'\n')
print(views,results,same,sep='\n')
