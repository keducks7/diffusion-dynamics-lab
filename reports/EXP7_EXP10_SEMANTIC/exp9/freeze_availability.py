import csv
import hashlib
import json
from pathlib import Path

root=Path(__file__).resolve().parent
previous=root.parents[1]/'EXP4_EXP6_COCO100'
states={r['image_id']:r for l in (root.parent/'exp7/retrospective.jsonl').open() if (r:=json.loads(l))['status']=='MEASURED'}
q0='Please describe the image in detail.'
rows=list(csv.DictReader((root/'availability_review.tsv').open(),delimiter='\t'))
with (root/'frozen_states.jsonl').open('w') as out:
    for review in rows:
        i=int(review['image_id'])
        frame=states[i]
        image=previous/'images'/f'COCO_val2014_{i:012d}.jpg'
        result=dict(frame,review=review,reviewer='assistant_single',image=image.name,
                    image_sha256=hashlib.sha256(image.read_bytes()).hexdigest(),Q0=q0,
                    qa_status='NOT_RUN',span_compatibility_protocol='Local plausibility only, exact token budget unverified')
        out.write(json.dumps(result,ensure_ascii=False)+'\n')
print(len(rows),'fixed reviewed states')
