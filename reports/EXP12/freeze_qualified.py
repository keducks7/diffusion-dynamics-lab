"""Freeze only visually reviewed QA-positive states before span continuation."""
import argparse,csv,json
from pathlib import Path
from hashlib import sha256
P=Path(__file__).resolve().parent
def sha(path):return sha256(path.read_bytes()).hexdigest()
p=argparse.ArgumentParser();p.add_argument('--qa',type=Path,required=True);a=p.parse_args()
cfg=json.loads((P/'experiment_config.json').read_text())
qa={r['image_id']:r for l in a.qa.open() if (r:=json.loads(l)).get('answer') is not None}
marker=json.loads((a.qa.parent/'complete.json').read_text())
assert marker['config_sha256']==sha(P/'experiment_config.json') and len(qa)==marker['candidates']==len(cfg['candidates'])
audit={int(x['image_id']):x for x in csv.DictReader((P/'qa_review.tsv').open(),delimiter='\t')}
assert set(qa)==set(audit)
controls={r['image_id']:r for l in (P/'extra_controls.jsonl').open() if (r:=json.loads(l))}
qualified=[]
for c in sorted(cfg['candidates'],key=lambda x:(x['remaining_nfe'],x['image_id'])):
    key=c['image_id']; review=audit[key]
    if review['qa_correctness']!='CORRECT':continue
    control=controls[key]
    qualified.append(dict(image_id=key,qa_correctness='CORRECT',review=review['note'],
                          oracle=control['oracle'],nominal_remaining_nfe=c['remaining_nfe']))
d=dict(config_sha256=sha(P/'experiment_config.json'),qa_file=str(a.qa.resolve()),qa_sha256=sha(a.qa),
       qa_review_sha256=sha(P/'qa_review.tsv'),qualified=qualified)
(P/'qualified_selection.json').write_text(json.dumps(d,indent=2,ensure_ascii=False))
print('Eligible',len(qualified),'of',len(qa),'max A-E Forwards',sum(c['nominal_remaining_nfe'] for c in qualified)*5)
