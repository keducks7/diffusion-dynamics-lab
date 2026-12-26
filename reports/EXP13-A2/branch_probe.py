"""Check first-round mechanics exactly when enough archived probability information exists."""
import csv
import gzip
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
panel=json.loads((HERE/'frozen_panel.json').read_text())
with gzip.open(HERE.parent/'EXP13-A/native_projection.jsonl.gz','rt') as f:
    native={r['image_id']:r for line in f if (r:=json.loads(line))}
rows=[]
for c in panel['cases']:
    i=c['image_id']
    frame=native[i]['frames'][c['frame']-1]
    confidence={j:p for j,p,h in frame['stats']}
    eligible=frame['eligible']
    virtual=frame['virtual']
    target=set(c['target_pending'])
    matched=set(c['matched'].values())
    for arm in ('A','B','C','D'):
        adjustment=target if arm=='D' else set()
        excluded=matched if arm=='B' else target if arm=='C' else set()
        probs={j:p if j not in adjustment else p/(4-3*p) for j,p in confidence.items()}
        assert all(probs[j]>.5 for j in adjustment), 'The archived Top-1 would require verification against the runner-up'
        pool=[j for j in eligible if j not in excluded]
        selected=[j for j in pool if probs[j]>=.90]
        fallback=not selected
        if fallback:selected=[max(pool,key=lambda j:(probs[j],-j))]
        writes=[[j,virtual[j]] for j in sorted(selected)]
        if arm=='A':assert writes==frame['writes']
        rows.append(dict(image_id=i,split=c['split'],frame=c['frame'],arm=arm,archive_online_readout='FIRST_FRAME_ONLY',
                         exact_original_planned=json.dumps(frame['writes']),projected_writes=json.dumps(writes),
                         projected_fallback=fallback,excluded=json.dumps(sorted(excluded)),
                         native_target_probability=json.dumps({j:confidence[j] for j in sorted(target)}),
                         resulting_target_probability=json.dumps({j:probs[j] for j in sorted(target)}),
                         target_actually_omitted=len(target-set(selected)),nfe=0))
with (HERE/'cpu_first_frame_audit.csv').open('w',newline='') as f:
    csvw=csv.DictWriter(f,fieldnames=list(rows[0]));csvw.writeheader();csvw.writerows(rows)
print('Verified first-frame rows',len(rows))
