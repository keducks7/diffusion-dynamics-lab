"""Verify asset sealing, frozen placement, exact geometry, and probe completeness."""
from collections import Counter,defaultdict
import json
import math

from audit_gate import ARMS,H,sha,write_csv

def main():
    panel=H/'EXP-A/frozen_visual_panel.json'
    result=H/'evidence/probe_results.jsonl'
    spec=json.loads(panel.read_text())
    assert spec['protocol_sha']==sha(H/'protocol.json')
    receipt=json.loads((H/'evidence/complete.json').read_text())
    assert receipt['panel_sha']==sha(panel) and receipt['images']==7 and receipt['mode']=='probe'
    gate=json.loads((H/'EXP-B/continuation_gate.json').read_text())
    assert gate['raw_probe_sha']==sha(result) and gate['panel_sha']==sha(panel)
    groups=defaultdict(dict)
    parity={}
    for r in map(json.loads,result.read_text().splitlines()):
        assert r['physical_nfe']==1
        if r['record']=='native_parity':
            assert r['parity'] and r['top_ids_match'] and r['commits_match'] and r['fallback_match']
            parity[r['image_id']]=r
        else:
            assert r['arm'] not in groups[r['image_id']]
            groups[r['image_id']][r['arm']]=r
    assert len(groups)==len(parity)==7
    total_positions=0
    for row in spec['rows']:
        c=row['case']
        i=c['image_id']
        runs=groups[i]
        assert set(runs)==set(ARMS)
        assert len({r['state_sha'] for r in runs.values()})==1
        assert len({r['prefill_sha'] for r in runs.values()})==4
        assert runs['real']['prefill_sha']==c['geometry']['prompt_embedding_sha256']
        total_positions+=len(c['positions']['D'])
        for name,r in runs.items():
            entry=row['arms'][name]
            assert sha(H/'EXP-A/images'/entry['filename'])==r['image_sha']==entry['sha256']
            assert r['input_g0']==c['geometry']['g0']
            assert r['vision_end']-r['vision_start']==c['geometry']['vision_end']-c['geometry']['vision_start']
            for n in r['observations']:
                assert all(math.isfinite(n[k]) for k in ('old_logp','oracle_logp','entropy_nats','js_vs_real','js_vs_control'))
                assert n['old_rank']>=1 and n['oracle_rank']>=1
    write_csv(H/'EXP-B/native_parity.csv',list(parity.values()))
    counts=Counter(r['record'] for r in map(json.loads,result.read_text().splitlines()))
    print(f"Verified 28 image SHA values and four identical input geometries per image; 7/7 exact native parity; "
          f"{counts['probe']} probes over {total_positions} aligned target positions per condition; "
          f"continuation gate passed: {gate['passed']}.")

if __name__=='__main__':
    main()
