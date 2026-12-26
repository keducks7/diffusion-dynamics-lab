"""Freeze one combined arm after full EXP27 under the recorded priority."""
from pathlib import Path
import csv,json,hashlib
root=Path(__file__).resolve().parent
source=root.parent/'EXP27/per_branch.csv'
with source.open() as f:rows=list(csv.DictReader(f))
config=json.loads((root.parent/'EXP27/frozen_panel.json').read_text())
n=len(config['panel'])
if len([r for r in rows if r['arm']=='A' and r['status']=='MEASURED_COMPLETE'])!=n:
    raise SystemExit('WAIT_EXP27')
choices=[]
for arm in 'CDEF':
    group=[r for r in rows if r['arm']==arm and r['status']=='MEASURED_COMPLETE']
    good={r['image_id'] for r in group if r['reviewed_quality']=='QUALITY_PRESERVING' and r['whole_lexical_gain']=='True'}
    lex={r['image_id'] for r in group if r['whole_lexical_gain']=='True'}
    budgets=[int(r['actual_additional_nfe']) for r in group if r['whole_lexical_gain']=='True']
    choices.append(dict(arm=arm,quality_images=len(good),lexical_images=len(lex),complete=len(group),
                        mean_extra_nfe=sum(budgets)/len(budgets) if budgets else None))
rank=sorted(choices,key=lambda r:(-r['quality_images'],-r['lexical_images'],
                                 r['mean_extra_nfe'] if r['mean_extra_nfe'] is not None else float('inf'),r['arm']))
winning=rank[0]
payload=dict(status='ADMISSIBLE' if winning['lexical_images'] else 'NOT_RUN_NO_LEXICAL_BENEFIT',
             selected_arm=winning['arm'] if winning['lexical_images'] else None,
             hypothesis_scope='QUALITY_CANDIDATE' if winning['quality_images'] else 'LEXICAL_DIAGNOSTIC',
             allocation='closed timing only, all six frozen cases, original actual NFE ceiling',
             rank=rank,exp27_per_branch_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
(root/'combo_freeze.json').write_text(json.dumps(payload,indent=2)+'\n')
print(payload)
