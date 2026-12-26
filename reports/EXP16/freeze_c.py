"""Freeze model-generated B successes for later span-binding, independently of Oracle F."""
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'EXP13-A'))
from build import TOK

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())

panel=H/'frozen_dev.json'
a=H/'evidence/B_results.jsonl'
complete=H/'evidence/B_complete.json'
audit=H/'b_edit_audit.jsonl'
review=H/'b_edit_review.csv'
assert read(complete)['freeze_sha']==sha(panel)
source={(r['image_id'],r['arm']):r for r in map(json.loads,a.read_text().splitlines())}
edits={(r['image_id'],r['arm']):r for r in map(json.loads,audit.read_text().splitlines())}
cases={r['image_id']:r for r in read(panel)['cases']}
with review.open() as f:
    judgments={(int(r['image_id']),r['arm']):r for r in csv.DictReader(f)}
assert set(source)==set(edits)==set(judgments)
selected=[]
for i,c in cases.items():
    approved=None
    for arm in ('C','D','B','A','E'):
        key=i,arm
        if judgments.get(key,{}).get('decision')=='VALID_REPLACEMENT':
            approved=key
            break
    if not approved:
        continue
    row=edits[approved]
    r=judgments[approved]
    raw=source[approved]
    assert raw['status']=='MEASURED' and row['single_complete_sentence'] and row['edited_full']
    fact=r['condition_fact_quote'].strip()
    assert fact and fact.casefold() in candidate.casefold(),(approved,fact)
    anchor=None
    if exact_grid and r.get('anchor_quote'):
        phrase=r['anchor_quote']
        if re.fullmatch(r"[A-Za-z]+(?:[ -][A-Za-z]+){0,2}",phrase):
            native=TOK.encode(c['native_text'],add_special_tokens=False)
            replacement=TOK.encode(edited,add_special_tokens=False)
            offset=c['native_span_chars'][0]
            m=re.search(r'(?<!\w)'+re.escape(phrase)+r'(?!\w)',edited[offset:],re.I)
            if m:
                lo,hi=offset+m.start(),offset+m.end()
                j=[k for k,(x,y) in enumerate(replacement.offsets) if x<y and x<hi and y>lo]
                valid=bool(j) and set(j)<=set(c['positions']['D']) and 0<len(j)<=3
                if valid:
                    alts=[replacement.ids[k] for k in j]
                    old=[native.ids[k] for k in j]
                    if alts!=old and TOK.decode(alts,skip_special_tokens=False).strip().casefold()==phrase.casefold():
                        anchor=dict(positions=j,correct_ids=alts,control_ids=old,correct_text=phrase,
                                    control_text=TOK.decode(old,skip_special_tokens=False),control_type='already_expressed_native_at_same_slot')
    selected.append(dict(image_id=i,b_model_arm=approved[1],b_model_result_sha=sha(a),
                         condition_fact=fact,anchor=anchor,b_output_basis=mode))
manifest=dict(frozen_sha=sha(panel),b_review_sha=sha(review),cases=selected,
              decision='RUN_MINIMAL_C' if selected else 'NOT_RUN_NO_QUALIFIED_MODEL_REPLACEMENT')
with (H/'c_conditions.json').open('x') as f:json.dump(manifest,f,ensure_ascii=False,indent=2)
