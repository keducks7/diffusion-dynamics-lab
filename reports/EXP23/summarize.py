"""Validate each saved state transition and produce EXP23 summary tables."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean

H=Path(__file__).resolve().parent

def table(name, records):
    assert records
    with (H/name).open('w',newline='') as dst:
        writer=csv.DictWriter(dst,list(dict.fromkeys(k for row in records for k in row)))
        writer.writeheader()
        writer.writerows(records)

def read(p):
    return json.loads(p.read_text())

def validate_and_collect():
    cases={}
    for folder,plan in [('smoke','frozen.json'),('expanded','frozen_expanded.json')]:
        ev=H/'evidence'/folder
        if not (ev/'complete.json').exists():
            continue
        receipt=read(ev/'complete.json')
        path=H/plan
        assert receipt['freeze_sha']==hashlib.sha256(path.read_bytes()).hexdigest()
        panel={r['image_id']:r for r in read(path)}
        seen=set()
        for line in (ev/'results.jsonl').open():
            r=json.loads(line)
            i=r['image_id']
            if i not in seen:
                assert i not in cases
                cases[i]=(panel[i],[])
                seen.add(i)
            cases[i][1].append(r)
        assert len(seen)==receipt['cases']
    positions=[]; support=[]; recovery=[]; costs=[]; candidates=[]; matrix=[]; manifests=[]
    reviews={ (int(x['image_id']),x['strength'],x['seed']):x for x in csv.DictReader((H/'semantic_review.csv').open())}
    for i,(p,records) in cases.items():
        cand=p['candidates'];span=p['target'];mask_id=126336
        ids={k: dict(zip(span,c['ids'],strict=True)) for k,c in cand.items()}
        for name,c in cand.items():
            candidates.append(dict(image_id=i,candidate=name,**c,token_count=len(span),outside_ids_equal=True,
                                   review_qualified=not (i==504977 and name=='Y2'),
                                   truth_class={'Y0':'NATIVE_REFERENCE','Y1':'SUPPORTED_NONREDUNDANT_IN_TARGET',
                                                'Y2':'PRESERVES_NATIVE_REDUNDANCY','Y3':'DELIBERATE_VISUAL_ERROR'}[name]))
        counts=Counter(r['stage'] for r in records)
        assert counts['parity']==counts['case_cost']==1 and counts['support']==10 and counts['recovery']==5
        cost=next(x for x in records if x['stage']=='case_cost')
        assert cost['total_nfe']==sum(r.get('nfe',0) for r in records)
        costs.append(cost)
        terminal_outside=None
        for r in records:
            if r['stage']=='support':
                observations=r['observations']
                assert all(r['state'][o['position']]==mask_id for o in observations)
                if r['context']=='OFFLINE_FIXED_NATIVE_OUTSIDE':
                    this=[t for j,t in enumerate(r['state']) if j not in span]
                    assert mask_id not in this
                    if terminal_outside is None:
                        terminal_outside=this
                    assert terminal_outside==this
                for q in observations:
                    for k,v in q['candidates'].items():
                        expected=ids[k][q['position']]
                        assert expected==v['id'] and 0<=v['p']<=1 and v['rank']>=1
                        positions.append(dict(image_id=i,context=r['context'],strength=r['strength'],seed=r['seed'],
                                              position=q['position'],candidate=k,**v,top1=q['actual_top1'],
                                              raw_top5_ids=q['raw_top5_ids'],raw_top5_logits=q['raw_top5_logits']))
                for k in cand:
                    values=[q['candidates'][k] for q in observations]
                    diff=[q['candidates'][k] for q in observations if ids['Y0'][q['position']]!=ids['Y1'][q['position']]]
                    support.append(dict(image_id=i,context=r['context'],strength=r['strength'],seed=r['seed'],
                                        candidate=k,K=len(values),mean_log_p=mean(v['logp'] for v in values),
                                        top1=sum(v['rank']==1 for v in values),
                                        differing_R_N_K=len(diff),
                                        differing_R_N_mean_log_p=mean(v['logp'] for v in diff) if diff else None))
            if r['stage']=='recovery':
                state=r['trace'][0]['before'].copy()
                key=(i,r['strength'],r['seed'])
                assert r['mask']==p['strengths'][r['strength']]
                assert [j for j,t in enumerate(state) if t==mask_id]==r['mask']
                assert sum(t==126348 for t in state) <= 1
                assert [t for j,t in enumerate(state) if j not in span]==terminal_outside
                for j in span:
                    if j not in r['mask']:
                        assert state[j]==ids[r['seed']][j]
                for q in r['trace']:
                    assert q['before']==state
                    for j,t in q['writes']:
                        assert j in r['mask'] and state[j]==mask_id
                        state[j]=t
                assert state==r['terminal_ids']
                known=r['exact_matches']
                review=reviews.get(key,{})
                category='INCOMPLETE' if not r['complete'] else 'R' if 'Y0' in known else 'N' if 'Y1' in known else review.get('category','UNREVIEWED')
                recovery.append(dict(image_id=i,strength=r['strength'],seed=r['seed'],mask=r['mask'],
                                     masked_tokens=len(r['mask']),logical_steps=r['logical_steps'],
                                     additional_forward=r['nfe'],complete=r['complete'],category=category,
                                     exact_matches=known,target_text=r['target_text'],note=review.get('note')))
        manifests.append(dict(image_id=i,selected_forward=p['frame'],source_sha=p['source_sha'],image_sha=p['image_sha'],
                              budget=p['budget'],target=span,missing=p['missing']))
    for strength in ('key','partial','full'):
        for seed in ('Y0','Y1') if strength!='full' else ('SHARED',):
            group=[x for x in recovery if (x['strength'],x['seed'])==(strength,seed)]
            counts=Counter(x['category'] for x in group)
            matrix.append(dict(strength=strength,start={'Y0':'R','Y1':'N','SHARED':'shared'}[seed],cases=len(group),
                               completed=sum(x['complete'] for x in group),
                               **{k:counts[k] for k in ('R','N','OTHER','INCOMPLETE','UNREVIEWED')}))
    table('state_validation.csv',manifests)
    table('fixed_grid_candidates.csv',candidates)
    table('position_scores.csv',positions)
    table('support_summary.csv',support)
    table('recovery_results.csv',recovery)
    table('recovery_matrix.csv',matrix)
    table('cost.csv',costs)
    return recovery,support

if __name__=='__main__':
    validate_and_collect()
