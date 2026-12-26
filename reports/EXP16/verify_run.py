"""Validate EXP16 independent generation receipts against the frozen panel."""
import argparse
import hashlib
import json
from pathlib import Path

H=Path(__file__).resolve().parent
cli=argparse.ArgumentParser()
cli.add_argument('phase',choices=('A','B'))
a=cli.parse_args()
envelope=H/'frozen_dev.json'
panel={r['image_id']:r for r in json.loads(envelope.read_text())['cases']}
evidence=H/'evidence'
complete=json.loads((evidence/f'{a.phase}_complete.json').read_text())
assert complete['phase']==a.phase and complete['case_count']==len(panel)
assert complete['freeze_sha']==hashlib.sha256(envelope.read_bytes()).hexdigest()
seen=set()
rows={}
if a.phase=='B':
    conditions={r['image_id']:r for r in json.loads((H/'b_conditions.json').read_text())['rows']}
for line in (evidence/f'{a.phase}_results.jsonl').read_text().splitlines():
    r=json.loads(line)
    k=r['image_id'],r['arm']
    assert k[0] in panel and k not in seen
    seen.add(k)
    rows[k]=r
    assert r['nfe']==len(r['trace']) and r['trace']
    assert r['trace'][0]['before']==[126336]*256
    state=[126336]*256
    counts={}
    for t,f in enumerate(r['trace'],1):
        assert f['before']==state and f['t']==t
        block=f['block']
        counts[block]=counts.get(block,0)+1
        assert counts[block]<=32
        for j,token in f['writes']:
            assert j//32==block and state[j]==126336
            state[j]=token
    assert state[:r['eot']]==r['ids']
    assert (r['mask_count']==0)==(r['status']=='MEASURED')
expected={(i,arm) for i in panel for arm in (
    ('B_real','B_blank','C_real','C_blank') if a.phase=='A' else
    ('A','B','C','D','E') if conditions[i]['qa'] else ('A','B','D','E'))}
assert expected==seen,(expected-seen,seen-expected)
for i in panel:
    for left,right in (('B_real','B_blank'),('C_real','C_blank')) if a.phase=='A' else (('A','B'),):
        x,y=rows[i,left],rows[i,right]
        assert x['prompt']==y['prompt']
        assert (x['input_tokens'],x['visual_token_count'])==(y['input_tokens'],y['visual_token_count'])
        assert x['prefill_sha']!=y['prefill_sha']
print('VERIFIED',a.phase,len(rows),sum(r['nfe'] for r in rows.values()))
