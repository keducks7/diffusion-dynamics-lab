"""Check complete VEGR state histories, and index archived A/B/G controls."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

H=Path(__file__).resolve().parent
R=H.parent
doc=json.loads((H/'freeze.json').read_text())
cases={r['case']['image_id']:r for r in doc['rows']}
history={(r['image_id'],r['arm']):r for r in map(json.loads,(R/'EXP15/evidence/C_results.jsonl').read_text().splitlines())}
manual={r['image_id']:r for r in json.loads((R/'EXP16/archived_controls.json').read_text())}
baseline=[]
for i,item in cases.items():
    d=item['case']
    for arm,key in [('A_native','C0'),('B_oracle_prompt','C5')]:
        x=history[i,key]
        assert x['frame']==d['frame'] and x['requested']==d['positions']['D'] and x['revoked']==d['remasked']['D']
        assert x['forced'] is None and x['status']=='MEASURED'
        if key=='C0':assert x['prefill_sha']==d['geometry']['prompt_embedding_sha256']
        baseline.append(dict(image_id=i,arm=arm,source=f'EXP15 {key}',new_nfe=0,original_cost=x['nfe'],
                             target_text=x['target_text'],text=x['text'],trace=x['trace']))
    w=manual[i]
    assert w['F_preserves_outside_ids'] and w['span_n']==len(d['positions']['D'])
    baseline.append(dict(image_id=i,arm='G_manual_insert',source='EXP16 F exact-grid oracle edit',
                         new_nfe=0,original_cost=0,target_text=w['F_oracle_sentence'],text=w['F_text_edited']))
with (H/'archived_baselines.jsonl').open('w') as f:
    for row in baseline:f.write(json.dumps(row,ensure_ascii=False)+'\n')
source=H/'evidence/results.jsonl'
if not source.exists():raise SystemExit
completion=H/'evidence/complete.json'
done=json.loads(completion.read_text()) if completion.exists() else None
if done:assert done['freeze_sha']==hashlib.sha256((H/'freeze.json').read_bytes()).hexdigest()
data=[]
keys=set()
for r in map(json.loads,source.read_text().splitlines()):
    i,arm=r['image_id'],r['arm']
    assert (i,arm) not in keys
    keys.add((i,arm))
    item=cases[i]
    c=item['case']
    hard={int(j):v for j,v in r['hard'].items()}
    soft={int(j):v for j,v in r['soft'].items()}
    st=c['before'].copy()
    for j in r['revoked']:st[j]=126336
    for j,t in hard.items():st[j]=t
    assert st==r['start_state']
    assert r['nfe']==len(r['trace'])<=c['remaining_nfe']
    n=Counter()
    applied=flips=active_commits=post_commits=0
    observations=0
    for f in r['trace']:
        lo=f['block_start']
        assert f['before']==st
        n[lo]+=1
        assert n[lo]<=32-(c['used_in_active_block'] if lo==c['block_start'] else 0)
        for j,t in f['writes']:
            assert lo<=j<lo+32 and st[j]==126336
            st[j]=t
            if soft.get(j)==t:
                if j in f['bias_active_positions']:active_commits+=1
                else:post_commits+=1
        for o in f['observations']:
            observations+=o['position'] not in hard and o['position'] not in soft
            if o.get('lambda_nats'):
                applied+=1
                flips+=o['guided_top1']!=o['top1']
    assert st==r['raw_ids'] and st[:r['eot']]==r['ids']
    assert r['body_masks']==r['ids'].count(126336)
    assert all(c['before'][j]==126336 or j in r['revoked'] or st[j]==c['before'][j] for j in range(256))
    positions=c['positions']['D']
    unaffected=[(j,old,oracle) for j,old,oracle in zip(positions,item['old_ids'],item['oracle_ids']) if j not in hard]
    data.append(dict(image_id=i,arm=arm,status=r['status'],span_len=len(positions),forced=len(hard),
                     designated_soft=len(soft),forced_fraction=len(hard)/len(positions),
                     soft_position_frames=applied,soft_top1_flips=flips,soft_anchor_commits_active=active_commits,
                     soft_anchor_commits_released=post_commits,unguided_position_frames=observations,
                     unforced_oracle_ids=sum(st[j]==oracle for j,old,oracle in unaffected),unforced_den=len(unaffected),
                     unforced_native_ids=sum(st[j]==old for j,old,oracle in unaffected),
                     nfe=r['nfe'],continuation_s=r['continuation_s'],shared_prefill_s_by_image=r['prefill_s_shared'],
                     peak_reserved_mib=r['peak_reserved_mib'],eot=r['eot'],body_masks=r['body_masks'],
                     target_text=r['target_text']))
if done:assert len(data)==done['branches']==18
if data:
    with (H/'branch_metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
print('Audited',len(data),'new branches and',len(baseline),'reused controls')
