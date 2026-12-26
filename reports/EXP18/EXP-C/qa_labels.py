"""Freeze a reviewer classification of distinct archived candidate texts."""
from pathlib import Path
import csv
import json

H=Path(__file__).resolve().parent
DATA={
    'CLEAN_POSITIVE':[32,33,34,49,50,51],
    'POSITIVE_WITH_BOUNDARY_FRAGMENT':[22,23,24,25,52,55,57],
    'POSITIVE_WITH_UNVERIFIABLE_CONTEXT':[26,27,28,29,30,31,36,37,38,39,40,41,42,43,44,45,46],
    'INCOMPLETE_OR_MALFORMED_POSITIVE':[54,56],
    'OLD_REPEAT_COMPLETE':[1,4,8,14,17,18,19,20,21,35],
    'OLD_REPEAT_WITH_MALFORMED_TAIL':[2,3,5,6,7,12,15,16,47,48],
    'UNKNOWN_OR_ILL_FORMED':[9,10,11,13,53]
}
def main():
    labels={f'V{x:03d}':k for k,values in DATA.items() for x in values}
    rows=list(csv.DictReader((H/'proposition_candidates.csv').open()))
    assert len(labels)==len(rows)==57
    reviewed=[]
    for r in rows:
        label=labels[r['candidate_id']]
        reviewed.append(dict(candidate_id=r['candidate_id'],image_id=r['image_id'],label=label,
                             rule_category=r['category'],target_text=r['target_text'],source='ASSISTANT_DEVELOPMENT_REVIEW'))
    p=H/'candidate_review.csv'
    with p.open('w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(reviewed[0]))
        w.writeheader();w.writerows(reviewed)
    yes=[r for r in reviewed if r['rule_category']=='POSITIVE']
    negative=[r for r in reviewed if r['rule_category']=='NEGATIVE']
    summary=dict(distinct_candidates=len(rows),positive_proposition_flags=len(yes),
                 fully_well_formed_supported_positive=sum(r['label']=='CLEAN_POSITIVE' for r in yes),
                 old_repeat_flags=len(negative),
                 old_repeat_flag_correct=sum(r['label'].startswith('OLD_REPEAT') for r in negative),
                 mixed_positive_and_old_fact_support=0,online_negative_constraint='NOT_RUN',
                 gate_reason='No verified old+new mixed proposition from this panel and positive scores also pass invalid continuations.')
    (H/'review_summary.json').write_text(json.dumps(summary,indent=2)+'\n')

if __name__=='__main__':
    main()
