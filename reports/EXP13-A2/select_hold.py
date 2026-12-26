"""Select the shortest hold when every completed development intervention exactly recovers."""
import json
from pathlib import Path

W=Path.cwd()/'EXP13-A2'
sources=[W/'smoke_attempt2',W/'dev_attempt1']
records=[]
for d in sources:
    assert (d/'complete.json').is_file()
    records.extend(json.loads(line) for line in (d/'results.jsonl').open())
images={197350,308160,532503}
arms={'C','D'}
required={(i,a,h) for i in images for a in arms for h in (1,2,4)}
selected=[r for r in records if (r['image_id'],r['arm'],r['hold']) in required]
assert len(selected)==len(required)
assert {(r['image_id'],r['arm'],r['hold']) for r in selected}==required
if any(r['status']!='MEASURED' or not r['exact_full_ids'] for r in selected):
    raise SystemExit('Development changed the terminal output or an arm was incomplete; semantic review required.')
receipt={'hold':1,'rule':'All C/D development arms fully recovered native IDs; choose the shortest equal-quality hold.',
         'development_images':sorted(images),'arms_reviewed':len(selected)}
with (W/'hold_selection.json').open('x') as f:
    json.dump(receipt,f,indent=2)
