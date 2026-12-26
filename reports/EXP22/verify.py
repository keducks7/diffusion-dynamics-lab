"""Independently replay every saved write and check budget, source, and protection."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

H=Path(__file__).resolve().parent
R=H.parent
sys.path.insert(0,str(R/'EXP13-A'))
from build import MASK,EOT,TOK,rows

def main():
    p=H/'EXP-A-Span-Audit/frozen_panel.json'
    doc=json.loads(p.read_text())
    assert len(doc['rows'])==25 and len({r['image_id'] for r in doc['rows']})==24
    enrolled={r['key']:r for r in doc['rows'] if r['status']=='ELIGIBLE'}
    assert set(doc['qualified_keys'])==set(enrolled)
    runtime=H/'evidence/reconstruction_results.jsonl'
    receipt=json.loads((H/'evidence/complete.json').read_text())
    assert hashlib.sha256(p.read_bytes()).hexdigest()==receipt['freeze_sha'] and receipt['images']==len(enrolled)
    native={r['image_id']:r for r in rows(R/'EXP13-A/native_projection.jsonl.gz')}
    seen=Counter()
    forwards=0
    prefill={}
    complete_id_matches=Counter()
    completed=Counter()
    for line in runtime.open():
        r=json.loads(line)
        key=r['key']
        item=enrolled[key]
        c=item['selected']
        n=native[item['image_id']]
        forwards+=r['nfe']
        if r['record']=='parity':
            assert r['match'] and r['nfe']==1
            assert r['masked_top1_match'] and r['planned_match'] and r['fallback_match']
            assert r['maximum_written_probability_delta']<=1e-5
            prefill[key]=r['prefill_sha']
            seen[key,'parity']+=1
            continue
        arm=r['arm']
        seen[key,arm]+=1
        assert len(r['trace'])==r['nfe']<=c['remaining_nfe']
        assert r['prefill_sha']==prefill[key]
        assert r['state_sha']==hashlib.sha256(json.dumps(c['before'],separators=(',',':')).encode()).hexdigest()
        assert r['revoked']==c[arm]
        s=c['before'].copy()
        for j in r['revoked']:
            assert s[j]!=MASK and j//32==item['span_blocks'][0]
            s[j]=MASK
        assert s==r['start_state']
        used={item['span_blocks'][0]*32:c['used']}
        last_block=item['span_blocks'][0]*32
        for f,step in enumerate(r['trace'],c['frame']):
            b=step['block_start']
            assert f==step['forward'] and b>=last_block
            if b>last_block:
                assert MASK not in s[last_block:b]
            last_block=b
            used[b]=used.get(b,0)+1
            assert used[b]<=32 and step['before']==s
            eot=s.index(EOT) if EOT in s else 256
            assert step['eligible']==[j for j in range(b,min(b+32,eot)) if s[j]==MASK]
            for j,t in step['writes']:
                assert b<=j<min(b+32,eot) and s[j]==MASK
                s[j]=t
        assert s==r['raw_ids']
        stop=s.index(EOT) if EOT in s else 256
        assert r['ids']==s[:stop] and r['body_masks']==s[:stop].count(MASK)
        assert r['original_recovery']==sum(s[j]==n['ids'][j] for j in r['revoked'])
        if arm=='B':
            assert all(s[j]==c['before'][j] for j in item['positive']+item['protected_core'])
        if arm=='C':
            assert all(s[j]==c['before'][j] for j in item['protected_core'])
        assert all(v==c['before'][j] or c['before'][j]==MASK or j in r['revoked'] for j,v in enumerate(s))
        assert r['text']==TOK.decode(r['ids'],skip_special_tokens=True)
        if r['status']=='COMPLETE':
            assert r['span_complete'] and r['body_masks']==0
            completed[arm]+=1
            complete_id_matches[arm]+=int(r['ids']==n['ids'])
    assert seen==Counter({(k,a):1 for k in enrolled for a in ('parity','A','B','C','G')})
    print(f'25 cases audited, {len(enrolled)} parity-verified states, {4*len(enrolled)} replayed continuations, {forwards} real forwards.')
    print('Native body ID matches among completed:', ', '.join(f'{a} {complete_id_matches[a]}/{completed[a]}' for a in 'ABCG'))

if __name__=='__main__':
    main()
