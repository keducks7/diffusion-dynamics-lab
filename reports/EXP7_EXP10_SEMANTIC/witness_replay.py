"""Read native saved IDs. Outcome coordinates are used only for retrospective observability."""
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

SOURCE=Path.cwd()
STUDY=SOURCE/'checkout/experiments/postcommit_remask_20261118/DVLM-Repetition'
sys.path.insert(0,str(STUDY))
from records import MASK, read, validate_path, sha
from tokenizers import Tokenizer

tokenizer=Tokenizer.from_file(str(SOURCE/'profile/paper_model/tokenizer.json'))
panel=read(SOURCE/'summaries_20261212/per_image.json')['block32_threshold_090']
by_id={r['image_id']:r for r in panel}
annotations=defaultdict(dict)
for r in read(Path(sys.argv[1])):
    annotations[r['image_id']][r['role']]=r
group='block32_threshold_090'
for image, values in sorted(annotations.items()):
    ref,target=values['first'],values['repeat']
    meta=by_id[image]
    item=dict(image_id=image,formal_R3=meta['R3'],fact=target['meaning'],visual=target['visual'],
              positions=target['positions'],reference=ref['positions'],target_quote=target['quote'],reference_quote=ref['quote'])
    if not ref['positions'] or not target['positions']:
        print(json.dumps(dict(item,status='MISSING_MAPPING')))
        continue
    origin=SOURCE/'run100/groups'/group/'measured'/(meta['path']+'.json.gz')
    assert sha(origin)==meta['record_sha256']
    r=validate_path(read(origin))
    times={i:s['forward'] for s in r['trace'] for i,_ in s['writes']}
    t_ref=max(times[i] for i in ref['positions'])
    t_target=max(times[i] for i in target['positions'])
    item.update(t_reference=t_ref,t_target=t_target,native_sha256=meta['record_sha256'])
    if t_ref>=t_target:
        print(json.dumps(dict(item,status='REFERENCE_NOT_EARLIER')))
        continue
    first={}
    for frame in r['trace'][:t_target]:
        t=frame['forward']
        if t<=t_ref:
            continue
        allowed=set(frame['eligible'])
        for label in ('planned','virtual','active_virtual'):
            view=frame['virtual' if label=='active_virtual' else label]
            if view is None:
                continue
            positions=target['positions']
            if label=='active_virtual' and not all(frame['before'][i]!=MASK or i in allowed for i in positions):
                continue
            if all(view[i]==r['ids'][i] for i in positions):
                first.setdefault(label,t)
    frame=r['trace'][t_target-1]
    assert all(frame['before'][i]==r['ids'][i] for i in ref['positions'])
    text=tokenizer.decode(frame['before'],skip_special_tokens=False)
    print(json.dumps(dict(item,status='MEASURED',first=first,lead={key:t_target-t for key,t in first.items()},
                          frame=t_target,real_before=text,state_sha256=hashlib.sha256(json.dumps(frame['before'],separators=(',',':')).encode()).hexdigest()),ensure_ascii=False))
