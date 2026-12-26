"""Reconcile frozen online inputs, outcome files, trace writes, and score coverage."""
import csv
import json
from collections import Counter, defaultdict
from build import HERE, EXP4, MASK, rows, sha

def main():
    native={r['image_id']:r for r in rows(HERE/'native_projection.jsonl.gz')}
    split=json.loads((HERE/'dataset_split.json').read_text())
    assert len(split['dev'])==len(split['test'])==50
    assert set(split['dev']).isdisjoint(split['test'])
    source=EXP4.parent/'resource_changes/server22642_20261212/final_lexical_results/per_image.json'
    receipt={r['image_id']:r for r in json.loads(source.read_text())['block32_threshold_090']}
    for i,r in native.items():
        assert r['sha']==receipt[i]['record_sha256'] and len(r['frames'])==receipt[i]['nfe']
    online={r['candidate_id']:r for r in rows(HERE/'online_inputs.jsonl.gz')}
    outcomes={r['candidate_id']:r for r in rows(HERE/'candidate_dataset.jsonl')}
    score={r['candidate_id']:r for r in rows(HERE/'detector_scores.jsonl')}
    assert online.keys()==outcomes.keys()==score.keys()
    by_stage=defaultdict(list)
    for r in online.values():
        by_stage[r['image_id'],r['denoising_step']].append(r)
    for i,source in native.items():
        state=[MASK]*256
        writes={j:f['t'] for f in source['frames'] for j,_ in f['writes']}
        for f in source['frames']:
            for r in by_stage[i,f['t']]:
                cid=r['candidate_id']
                assert i in split[r['split']]
                assert all(outcomes[cid][k]==v for k,v in r.items())
                assert set(r['mask_positions'])=={j for j,x in enumerate(state) if x==MASK}
                assert r['virtual_token_ids']==f['virtual']
                assert set(r['prediction_positions']) <= set(f['eligible'])
                assert all(state[j]!=MASK for s in r['reference_pool'] for j in s['positions'])
                assert all(match in r['reference_pool'] for match in score[cid]['matches'].values())
                assert outcomes[cid]['native_commit_step']==[writes.get(j,'MISSING') for j in r['token_positions']]
            for p,t in f['writes']:state[p]=t
        assert state==source['raw_ids']
    attn=list(rows(HERE/'attention_projection.jsonl.gz'))
    assert len(attn)==len({r['image_id'] for r in attn})==100
    assert sum(len(s['frames']) for s in native.values())==21977
    for m in ['M0_lexical','M1_embedding','M2_nli','M3_atomic','M4_hybrid']:
        with (HERE/(m+'_results.csv')).open() as f:
            result=list(csv.DictReader(f))
        assert len(result)==len(online)
        assert {r['candidate_id'] for r in result}==set(online)
    print('Squared candidate / replay / score IDs',len(online))
    print('Outcome totals',Counter((r['split'],r['label']) for r in outcomes.values()))
    print('Attention records',sum(len(r['queries']) for r in attn))
    print('All verified')

if __name__=='__main__':main()
