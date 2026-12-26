"""Verify frozen edits and actual state transitions; never score an injected token as autonomous."""
import csv
import hashlib
import json
import sys
from pathlib import Path

H=Path(__file__).resolve().parent
phase=sys.argv[1]
local=H/f'freeze_{phase}.json'
sheet=json.loads(local.read_text())
cases={x['case']['image_id']:x for x in sheet['rows']}
expected={(i,a['arm']):a for i,x in cases.items() for a in x['arms'] if not a.get('source')}
ev=H/'evidence'
marker=ev/f'{phase}_complete.json'
if marker.exists():
    seal=json.loads(marker.read_text())
    assert seal['freeze_sha']==hashlib.sha256(local.read_bytes()).hexdigest()
    assert seal['branches']==len(expected)
seen=set()
rows=[]
for line in (ev/f'{phase}_results.jsonl').read_text().splitlines():
    r=json.loads(line)
    i=r['image_id']; key=i,r['arm']
    assert key not in seen
    seen.add(key)
    a=expected[key]
    hard={int(j):v for j,v in a['hard'].items()}
    assert hard=={int(j):v for j,v in r['hard'].items()}
    item=cases[i]; c=item['case']; span=c['positions']['D']
    state=c['before'].copy()
    assert r['revoked']==c['remasked']['D'] and r['span']==span
    for j in r['revoked']:state[j]=126336
    assert all(state[j]==126336 for j in span)
    for j,v in hard.items():state[j]=v
    assert state==r['start_state'] and len(r['trace'])==r['nfe']<=c['remaining_nfe']
    per_block={}
    for step in r['trace']:
        assert step['before']==state
        lo=step['block_start']
        assert lo>=c['block_start']
        per_block[lo]=per_block.get(lo,0)+1
        assert per_block[lo]<=32-(c['used_in_active_block'] if lo==c['block_start'] else 0)
        for j,v in step['writes']:
            assert state[j]==126336 and j not in hard and lo<=j<lo+32
            state[j]=v
    assert state==r['raw_ids'] and state[:r['eot']]==r['ids']
    assert r['body_masks']==r['ids'].count(126336)
    assert all(state[j]==t for j,t in enumerate(c['before']) if t!=126336 and j not in span)
    rows.append(dict(image_id=i,arm=r['arm'],status=r['status'],anchor_count=len(hard),span_n=len(span),
                     anchor_ratio=len(hard)/len(span),forced_positions=list(hard),nfe=r['nfe'],
                     seconds=r['continuation_s'],shared_prefill_s=r['prefill_shared_s'],
                     eot=r['eot'],body_masks=r['body_masks'],peak_reserved_mib=r['peak_reserved_mib'],
                     unforced_ids=[state[j] for j in span if j not in hard],
                     exact_native_text=r['text']==c['native_text'],target=r['target_text']))
if marker.exists():assert seen==set(expected)
with (H/f'{phase}_metrics.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print('Verified',phase,len(rows),sum(r['nfe'] for r in rows))
