"""Freeze two geometry-matched, QA-positive cases after reading A-E results."""
import json
from pathlib import Path
from hashlib import sha256

P=Path(__file__).resolve().parent
def sha(p):return sha256(p.read_bytes()).hexdigest()
src=P/'span_attempt1/results.jsonl'
assert (src.parent/'complete.json').exists()
rows=[json.loads(l) for l in src.open()]
qualified=json.loads((P/'qualified_selection.json').read_text())
controls={x['image_id']:x for l in (P/'extra_controls.jsonl').open() if (x:=json.loads(l))}
preferred=[386912,405444,261757,394199,504977,181446,131019,522613]
lookup={(x['image_id'],x.get('arm')):x for x in rows}
ids=[]
for i in preferred:
    r=lookup.get((i,'D')); c=controls[i]
    if r and r.get('raw_ids') and c['status']=='SAME_GRID_HUMAN_WITNESS' and c.get('donor') and c.get('occlusion_box'):
        ids.append(i)
    if len(ids)==2:break
assert ids
out=[]
for i in ids:
    c=controls[i]
    b=next(dict(x) for x in qualified['qualified'] if x['image_id']==i)
    b.update(visual_arm='D',real_raw_ids=lookup[i,'D']['raw_ids'],probe_phrase=c['probe_phrase'],full_witness=c['full_witness'],
             donor=c['donor'],donor_reason=c['donor_reason'],occlusion_box=c['occlusion_box'])
    out.append(b)
d=dict(qualified,qualified=out,span_results_file=str(src),span_results_sha256=sha(src),
       selection_rule='QA positive and A parity; D measured; exact grid human witness plus a reviewed donor and occlusion box; prioritize pre-frozen lowest-budget short states with both visual controls.')
(P/'visual_selection.json').write_text(json.dumps(d,ensure_ascii=False,indent=2))
print('Visual selection:',ids)
