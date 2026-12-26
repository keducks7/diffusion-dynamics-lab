"""Audit raw A3 branch logs and export separate prediction/commit outcomes."""
import csv,json,sys
from collections import defaultdict
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'EXP13-A'))
from build import content_metrics,rows
panel={r['image_id']:r for r in json.loads((HERE.parent/'EXP13-A2/frozen_panel.json').read_text())['cases']}
records=[]
for f in sorted((HERE/'gpu_evidence').glob('*/results.jsonl')):
    trace=list(rows(f))
    if (f.parent/'complete.json').exists():
        receipt=json.loads((f.parent/'complete.json').read_text())
        expected=receipt['cases']*(6 if receipt['stage']=='smoke' else 10)
        assert len(trace)==expected
    for r in trace:records.append(r)
manual={(int(r['image_id']),r['arm'],int(r['hold'])):r for r in csv.DictReader((HERE/'manual_quality.tsv').open(),delimiter='\t')}
table=[]; edits=[]; review=[]
for r in records:
    i=r['image_id']
    trace=r.get('trace',[])
    assert len(trace)==r['nfe']
    changed=[]
    for idx,t in enumerate(trace):
        for m in t['modifications']:
            j=m['position']
            assert m['actual_commit']==dict(t['writes']).get(j)
            new=m['selected_candidate']!=m['original_top1']
            flip=m['edited_top1']!=m['original_top1']
            release=trace[0]['t']+r['hold']
            restored=next((s['t'] for s in trace[idx+1:] if s['t']>=release and any(q['position']==j and q['top1']==m['original_top1']
                                                               for q in s['target_predictions'])),None)
            changed.append((flip,new,m['changed_candidate_committed']))
            edits.append(dict(image_id=i,arm=r['arm'],hold=r['hold'],frame=t['t'],position=j,flip=flip,
                              new_candidate=new,changed_commit=m['changed_candidate_committed'],fallback=t['fallback'],
                              delta=m['logit_delta'],candidate_probability=m['candidate_p'],native_restore_round=restored,frames_from_release=None if restored is None else restored-release,
                              original_top1=m['original_top1'],edited_top1=m['edited_top1'],committed=m['actual_commit']))
    complete=r['status']=='MEASURED'
    orig=r.get('exact_full_ids')
    metric=content_metrics(r['text']) if complete else {}
    table.append(dict(image_id=i,arm=r['arm'],hold=r['hold'],status=r['status'],edits=len(changed),
                      top1_flips=sum(v[0] for v in changed),changed_candidates=sum(v[1] for v in changed),
                      actual_changed_commits=sum(v[2] for v in changed),exact_full_ids=orig,exact_target_ids=r.get('exact_target_ids'),
                      R1=metric.get('R1'),R2=metric.get('R2'),R3=metric.get('R3'),
                      eot=r.get('eot'),mask_count=r.get('mask_count'),nfe=r['nfe'],
                      latency=r.get('latency_s'),peak_reserved_mib=r.get('peak_reserved_mib')))
    inventory=len({fact for q in panel[i]['other_supported_facts'] for fact in q['facts']})
    note=manual.get((i,r['arm'],r['hold']),{})
    review.append(dict(image_id=i,arm=r['arm'],hold=r['hold'],status=r['status'],
                       semantic_status='EXACT_RECOVERY' if orig else note.get('semantic_status','REVIEW_REQUIRED') if complete else 'NOT_EVALUABLE',
                       correct_facts_preserved=inventory if orig else None,baseline_verified_facts=inventory,
                       target_repeat_retained=True if orig else note.get('target_repeat_retained'),new_hallucinations=0 if orig else None,
                       valid_removal='NO' if orig else note.get('valid_removal'),valid_replacement='NO' if orig else note.get('valid_replacement'),
                       review=note.get('review','完整 ID 与原生相同，沿用原事实清单' if orig else '')))
for fn,rr in [('gpu_metrics.csv',table),('token_edits.csv',edits),('fact_review.csv',review)]:
    if not rr:continue
    with (HERE/fn).open('w',newline='') as out:
        csvw=csv.DictWriter(out,fieldnames=list(rr[0]));csvw.writeheader();csvw.writerows(rr)
print('Rows',len(table),'actual NFE',sum(r['nfe'] for r in table))
