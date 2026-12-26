"""Load same-image historical method outputs while retaining each original review scope."""
import csv
import json

from edits import strict_r3
from taxonomy import H,R,jl,write_csv

def main():
    nums={(r['image_id'],r['arm']):r for r in jl(H/'EXP-B/offline_outputs.jsonl')}
    verdicts={r['row_id']:r for r in csv.DictReader((R/'EXP14-P/fact_quality_review.csv').open())}
    rows=[]
    texts=[]
    for name in ('p1_test_latest','p1_dev_latest'):
        for r in jl(R/f'EXP14-P/evidence/{name}.jsonl'):
            if r['arm']!='B' or r.get('status')!='MEASURED':
                continue
            i=r['image_id']
            assessment=verdicts[f'{i}:p1:B::']
            rows.append(dict(image_id=i,method='B',source='EXP14-P prompt-only',split=r['split'],
                             R3_before=nums[i,'A']['R3'],R3_after=strict_r3(r['text'])>0,R3_after_copies=strict_r3(r['text']),
                             historical_review=assessment['verdict'],language_complete=assessment['language_complete'],
                             new_unverified_example=assessment['new_unsupported_or_wrong_examples'],
                             missing_or_changed_example=assessment['missing_or_changed_fact_examples'],
                             strict_review_improvement=assessment['verdict'] in {'VALID_REMOVAL','VALID_REPLACEMENT'},
                             native_redundant=nums[i,'A']['redundant_determinate'],
                             after_redundant=None,after_correct=None,new_error_count=None,
                             C_strict=nums[i,'C']['strict_faithful_improvement'],
                             D_strict=nums[i,'D']['strict_faithful_improvement'],historical_nfe=r['total_nfe'],
                             measured_new_gpu_forward=0,review_scope='HISTORICAL_EXAMPLES_NO_COMPLETE_FACT_INVENTORY'))
            texts.append(dict(image_id=i,method='B',split=r['split'],text=r['text']))
    prior={(r['image_id'],r['arm']):r for r in jl(R/'EXP18/EXP-B/full_outputs.jsonl')}
    atom={(r['image_id'],r['arm']):r for r in csv.DictReader((R/'EXP18/EXP-B/semantic_counts.csv').open())}
    for r in csv.DictReader((R/'EXP18/EXP-B/paired_results.csv').open()):
        if r['arm'] not in {'B','F'}:
            continue
        i=int(r['image_id'])
        old=prior[i,'Native']['text']
        assert old==nums[i,'A']['text']
        text=prior[i,r['arm']]['text']
        method='E' if r['arm']=='B' else 'F'
        rows.append(dict(image_id=i,method=method,source='EXP18 reuse historical Oracle panel',split='DEV_HISTORICAL',
                         R3_before=nums[i,'A']['R3'],R3_after=strict_r3(text)>0,R3_after_copies=strict_r3(text),
                         historical_review=r['note'],language_complete='ORIGINAL_SCOPE_REVIEW',
                         new_unverified_example=r['new_unverifiable'],missing_or_changed_example=r['lost_supported'],
                         strict_review_improvement=r['quality_preserving_with_no_migration']=='YES' and int(r['delta_redundant_mentions'])<0,
                         native_redundant=nums[i,'A']['redundant_determinate'],after_redundant=r['redundant_mentions'],
                         after_correct=atom[str(i),r['arm']]['unique_supported'],
                         retained_correct=atom[str(i),r['arm']]['retained_supported'],
                         new_error_count=len(json.loads(r['new_errors'].replace("'",'"'))),
                         C_strict=nums[i,'C']['strict_faithful_improvement'],
                         D_strict=nums[i,'D']['strict_faithful_improvement'],historical_nfe=r['full_logical_nfe'],
                         measured_new_gpu_forward=0,review_scope='HISTORICAL_ALIGNED_FULL_FACT_INVENTORY'))
        texts.append(dict(image_id=i,method=method,split='DEV_HISTORICAL',text=text))
    write_csv(H/'EXP-B/historical_comparator_rows.csv',rows)
    (H/'EXP-B/historical_outputs.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in texts))
    x=list(csv.DictReader((R/'EXP15/a_paired_quality.csv').open()))
    for r in x:
        r['scope']='PRESERVED_ORIGINAL_ARM_AND_RUN; DOES_NOT_ENTER_INDEPENDENT_IMAGE_DENOMINATOR'
    write_csv(H/'EXP-B/archived_R3_transitions.csv',x)

if __name__=='__main__':
    main()
