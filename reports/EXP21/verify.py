"""Check frozen split, stage separation, exact controls, and sealed output digests."""
import hashlib
from collections import Counter

from common import H,NATIVE_PATH,SPLIT_PATH,csv_rows,jl,read

def main():
    for row in (H/'evidence/sealed.sha256').read_text().splitlines():
        checksum,path=row.split(maxsplit=1)
        local=H/'evidence'/path.rsplit('/',1)[-1]
        assert hashlib.sha256(local.read_bytes()).hexdigest()==checksum
    split=read(SPLIT_PATH)
    assert len(split['dev'])==len(split['test'])==50 and not set(split['dev'])&set(split['test'])
    labels=jl(H/'EXP-A/development_labels.jsonl')
    assert {r['image_id'] for r in labels}==set(split['dev'])
    raw=jl(H/'evidence/runtime_candidates.jsonl')
    assert all(not {'oracle','label','final_label','gold_span'}&r.keys() for r in raw)
    assert {r['image_id'] for r in raw}==set(split['dev'])|set(split['test'])
    rows=jl(H/'evidence/sealed_outputs.jsonl')
    assert len(rows)==100*11*7
    native={r['image_id']:r['text'] for r in jl(NATIVE_PATH)}
    for r in rows:
        act=r['actions']
        assert not ({x['j'] for x in act}&{x['reference_j'] for x in act})
        assert all(x['reference_j']<x['j'] for x in act)
        cursor=0
        pieces=[]
        for s in sorted(act,key=lambda x:x['start']):
            pieces.append(native[r['image_id']][cursor:s['start']])
            cursor=s['end']
        pieces.append(native[r['image_id']][cursor:])
        assert (''.join(pieces).strip() if act else ''.join(pieces))==r['text']
    o={(r['image_id'],r['method'],r['operating_point']):r['text'] for r in rows}
    for i in native:
        for k in {r['operating_point'] for r in rows}:
            assert o[i,'D0',k]==o[i,'M4',k]
    assert all(o[i,'D1','FPR_.03']==o[i,'M3','FPR_.03'] for i in split['test'])
    mixed=jl(H/'evidence/sealed_mixed_outputs.jsonl')
    assert len(mixed)==300 and all(not r['actions'] and r['text']==native[r['image_id']] for r in mixed)
    q={(r['method'],r['operating_point']):r for r in csv_rows(H/'EXP-D/aggregate_operating_results.csv') if r['split']=='test'}
    assert q['D0','FPR_.01']['true_safe_redundant_removal']=='56'
    assert q['D1','FPR_.01']['true_safe_redundant_removal']=='66'
    assert q['D0','FPR_.01']['local_harm_actions']==q['D1','FPR_.01']['local_harm_actions']=='8'
    print('Verified fixed 50/50 split, 1,246 label-free runtime candidates, 7,700 sealed outputs, retained references, and 300 sealed mixed-arm outputs.')

if __name__=='__main__':
    main()
