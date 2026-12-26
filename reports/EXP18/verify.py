"""Check exact branch reuse, true writes, same grid, and final archive accounting."""
import hashlib
import json
from archive import H,MASK,TOK,history,jl,panel,projection

def main():
    cases=panel()
    native=projection(cases)
    rows=jl(H/'evidence/local_results.jsonl')
    receipt=json.loads((H/'evidence/complete.json').read_text())
    assert receipt['freeze_sha']==hashlib.sha256((H/'frozen_panel.json').read_bytes()).hexdigest()
    assert len(rows)==receipt['images']==len(cases)==7
    previous={r['image_id']:r for r in history() if r['arm']=='B'}
    assert previous.keys()==cases.keys()
    for r in rows:
        i=r['image_id']
        c=cases[i]['case']
        n=native[i]['raw_ids']
        s=set(c['positions']['D'])
        hard={int(j):t for j,t in r['hard'].items()}
        assert hard=={int(j):t for j,t in cases[i]['hard'].items()}
        assert r['hard']==previous[i]['hard']
        assert r['original_state_sha']==c['state_sha']
        assert r['source_trace_sha']==c['trace_sha']
        assert r['prefill_sha']==c['geometry']['prompt_embedding_sha256']
        assert len(r['trace'])==r['nfe']<=c['block_budget']
        assert all(t==n[j] for j,t in enumerate(r['raw_ids']) if j not in s)
        before=n.copy()
        for j in s:
            before[j]=hard.get(j,MASK)
        assert r['start_state']==before
        for f in r['trace']:
            assert f['before']==before
            for j,t in f['writes']:
                assert j in s-hard.keys() and before[j]==MASK
                before[j]=t
        assert before==r['raw_ids'] and MASK not in r['ids'] and r['span_complete']
        old=previous[i]
        assert all(t==c['before'][j] or c['before'][j]==MASK or j in s for j,t in enumerate(old['raw_ids']))
    outputs=jl(H/'EXP-B/full_outputs.jsonl')
    assert len(outputs)==49 and len({(r['image_id'],r['arm']) for r in outputs})==49
    assert len(jl(H/'EXP-C/virtual_candidates.jsonl'))==135
    assert not (H/'EXP-B/review_new_clauses.csv').read_text().splitlines()[1:]
    print(f'Complete: seven native-exact prefills, seven local simulations, {sum(r["nfe"] for r in rows)} real forwards.')

if __name__=='__main__':
    main()
