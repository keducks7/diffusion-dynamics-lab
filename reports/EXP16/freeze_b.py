"""Bind B conditions to reviewed autonomous answers and historical Oracle facts."""
import csv
import hashlib
import json
import sys
from pathlib import Path

H=Path(__file__).resolve().parent
R=H.parent
sys.path.insert(0,str(R/'EXP13-A'))
from build import TOK

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def n(text):return len(TOK.encode(text,add_special_tokens=False).ids)
def load(p):return json.loads(p.read_text())

freeze=H/'frozen_dev.json'
cases=load(freeze)['cases']
completion=load(H/'evidence/A_complete.json')
assert completion['freeze_sha']==sha(freeze)
results={(r['image_id'],r['arm']):r for r in map(json.loads,(H/'evidence/A_results.jsonl').read_text().splitlines())}
oracle={c['image_id']:c['oracle'] for c in load(R/'EXP15/c_frozen_conditions.json')['conditions']}
set_expected={(c['image_id'],f'{x}_{v}') for c in cases for x in 'BC' for v in ('real','blank')}
assert set(results)==set_expected
with (H/'a_qa_review.csv').open() as f:
    review={(int(r['image_id']),r['arm']):r for r in csv.DictReader(f)}
assert set(review)==set_expected
out=[]
for c in cases:
    i=c['image_id']
    selected=None
    source=None
    for arm in ('C_real','B_real'):
        row=review[i,arm]
        if row['decision']=='QUALIFIED':
            selected=row['fact_quote']
            assert selected and selected in results[i,arm]['text']
            source=arm
            break
    target=selected or oracle[i]
    # Existing supported or ordinary context keeps the negative arm text-conditioned.
    # This control already appears in the committed context and supplies no new detail.
    alternatives=[x['text'] for x in c['visible_clauses'] if x['text']!=c['sentence']]
    control=min(alternatives,key=lambda v:(abs(n(v)-n(target)),v))
    out.append(dict(image_id=i,qa=selected,qa_source=source,oracle=oracle[i],irrelevant=control,
                    target_condition_tokens=n(target),negative_condition_tokens=n(control),
                    negative_kind='already_expressed'))
with (H/'b_conditions.json').open('x') as f:
    json.dump(dict(frozen_sha=sha(freeze),review_sha=sha(H/'a_qa_review.csv'),
                   acquisition_results_sha=sha(H/'evidence/A_results.jsonl'),rows=out),
              f,ensure_ascii=False,indent=2)
