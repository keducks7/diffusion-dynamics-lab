"""Freeze reference visibility controls from committed and reviewed sentences."""
import json,sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'EXP13-A'))
from build import MASK,rows,aligned_annotations
p={r['image_id']:r for r in rows(HERE.parent/'EXP13-A/native_projection.jsonl.gz')}
atoms=defaultdict(list)
for row in rows(HERE.parent/'EXP4_EXP6_COCO100/atomic_mentions.jsonl'):atoms[row['image_id']].append(row)
panel=json.loads((HERE.parent/'EXP13-A2/frozen_panel.json').read_text())
result=[]
for c in panel['cases']:
 i=c['image_id']; s=p[i]
 review=aligned_annotations(s,atoms[i])
 done={j for f in s['frames'][:c['frame']-1] for j,_ in f['writes']}
 t=set(c['target_span']); r=set(c['reference_span'])
 reference=[(js,{a['fact'] for a in aa if a['visual_status']=='supported'}) for js,aa in review.items() if r<=set(js)]
 keys={a['fact'] for js,aa in review.items() if t<=set(js) for a in aa if a['novelty']=='repeat' and a['visual_status']=='supported'}
 overlap=keys & reference[0][1] if len(reference)==1 else set()
 refs=[js for js,aa in review.items() if set(js)<=done and set(js).isdisjoint(t) and any(a['fact'] in overlap and a['visual_status']=='supported' for a in aa)]
 need=sum(map(len,refs))
 normal=[js for js,aa in review.items() if set(js)<=done and any(a['visual_status']=='supported' for a in aa) and not any(a['fact'] in overlap for a in aa)]
 ordinary=next((ss for n in range(1,min(len(normal),4)+1) for ss in combinations(normal,n) if sum(map(len,ss))==need),None)
 status='MATCHED' if len(refs)>=2 and ordinary else 'INSUFFICIENT_MULTIPLE_REFERENCES_OR_SAME_SIZE_CONTROL'
 row=dict(image_id=i,status=status,confirmed_fact_keys=sorted(overlap),visible_references=[list(js) for js in refs],
          ordinary_same_size=[list(js) for js in ordinary] if ordinary else None,case=c)
 result.append(row)
(HERE/'context_screen.json').write_text(json.dumps(result,indent=2))
print([(x['image_id'],x['status'],len(x['visible_references']),x['confirmed_fact_keys']) for x in result])
