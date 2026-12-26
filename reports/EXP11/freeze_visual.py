import json
from pathlib import Path
import hashlib

HERE=Path(__file__).resolve().parent
ROOT=Path.cwd()
source=ROOT/'EXP11/real_attempt2/reconstruction_results.jsonl'
assert 'prompt_embedding_sha256' in (source.parent.parent/'real_attempt2.log').read_text()
rows=[json.loads(l) for l in source.open()]
assert len(rows)==20
assert {r['image_id'] for r in rows if r['arm']=='A' and r['native_parity']}=={108982,394478,397063,504977,473299}
lookup={(r['image_id'],r['arm']):r for r in rows}
selected=[
    (394478,435466,'Indoor pantry without a cat, laptop or companion screen',' A small device sits to the right of the laptop'),
    (504977,485731,'Indoor kitchen without a seated woman on a park bench',' The seat beside the woman is empty'),
]
cases=[]
for image,donor,relation,target in selected:
    # Consistently use expanded span, where complete replacement phrases are more plausible.
    row=lookup[image,'C']
    assert row['status'] in ('MEASURED','BUDGET_INCOMPLETE')
    cases.append(dict(image_id=image,donor=donor,mismatch_rationale=relation,arm='C',diagnostic_target=target,
                      real_raw_ids=row['raw_ids'],real_status=row['status']))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
plan=dict(config_sha256=sha(HERE/'experiment_config.json'),real_output=str(source),real_output_sha256=sha(source),
          selection_rule='Two QA-positive images with legally runnable C and visually inspected same-size donor. Preserve incomplete continuations as diagnostics.',
          cases=cases,real_stage_status='PARTIAL_567198_PREFILL_SHA_MISMATCH')
(HERE/'visual_selection.json').write_text(json.dumps(plan,indent=2)+'\n')
