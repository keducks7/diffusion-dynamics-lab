"""Verify P4 trajectories and tabulate proposal, commit, and final states."""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

root=Path(__file__).resolve().parent
panel={r['image_id']:r for r in json.loads((root/'frozen_panel.json').read_text())['rows']}
review_path=root/'quality_review.csv'
review={r['key']:r for r in csv.DictReader(review_path.open())} if review_path.exists() else {}
triggers={}
records=[]
for path in map(Path,sys.argv[1:]):
    for line in path.read_text().splitlines():
        row=json.loads(line)
        if row['arm']=='TRIGGER':
            assert row['image_id'] not in triggers
            triggers[row['image_id']]=row
        else:
            records.append(row)
summary=defaultdict(Counter)
endpoints=defaultdict(set)
keys=set()
rows=[]
for row in records:
    image,arm,variant,seed=row['image_id'],row['arm'],row['variant'],row.get('seed')
    g=summary[arm,variant]
    key=f'{image}:{arm}:{variant}:{seed}'
    assert key not in keys
    keys.add(key)
    g[row['status']]+=1
    if row['status']=='MEASURED':
        trigger=triggers[image]
        assert row['planned']==trigger['native_planned'] and row['state_sha']==trigger['state_sha']
        expected=trigger['before'].copy()
        changes=dict(row['first_writes'])
        if row['explicit_override']:
            assert list(changes)==list(dict(row['planned']))
        for j,token in changes.items():
            assert j//32==row['block']
            expected[j]=token
        assert expected==row['first_after']
        for frame in row['continuation']:
            assert expected==frame['before']
            for j,token in frame['writes']:
                assert j//32==frame['block']
                expected[j]=token
        assert expected[:row['eot']]==row['ids'] and row['mask_count']==0
        assert row['end_to_end_nfe']==row['frame']+len(row['continuation'])
        assert row['exact_native']==(row['ids']==panel[image]['native_ids'])
        endpoints[image,arm,variant].add(tuple(row['ids']))
        draws=sum(x['non_native'] for x in row['samples'])
        writes=sum(x['non_native'] and x['written'] for x in row['samples'])
        verdict='EXACT_RECOVERY' if row['exact_native'] else review.get(key,{}).get('verdict','REVIEW_PENDING')
        g['Alternative sampled']+=draws
        g['Alternative committed']+=writes
        g['Endpoint changed']+=int(not row['exact_native'])
        g['Measured continuation Forward']+=row['continuation_forward']
        g[verdict]+=1
        rows.append(dict(key=key,image_id=image,arm=arm,variant=variant,seed=seed,alternative_draws=draws,alternative_writes=writes,
                         verdict=verdict,end_to_end_nfe=row['end_to_end_nfe'],continued_nfe=row['continuation_forward'],
                         continuation_s=row['latency_s'],peak_reserved_mib=row['peak_reserved_mib'],
                         after_first_changed=dict(row['first_writes'])!=dict(row['planned']),
                         actual_equal_native_nfe=row['end_to_end_nfe']==panel[image]['native_nfe']))
if rows:
    with (root/'branch_metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
pools=[]
for (image,arm,variant),unique in sorted(endpoints.items()):
    members=[r for r in rows if (r['image_id'],r['arm'],r['variant'])==(image,arm,variant)]
    valid=sum(r['verdict'] in ('VALID_REMOVAL','VALID_REPLACEMENT') for r in members)
    pending=sum(r['verdict']=='REVIEW_PENDING' for r in members)
    pools.append(dict(image_id=image,arm=arm,variant=variant,branches=len(members),id_distinct=len(unique),valid=valid,pending=pending))
if pools:
    with (root/'candidate_pools.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(pools[0]))
        writer.writeheader()
        writer.writerows(pools)
print(json.dumps({f'{arm}:{variant}':c for (arm,variant),c in sorted(summary.items())},indent=2))
