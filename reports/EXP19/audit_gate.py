"""Compare frozen probe positions by image and make the one prespecified gate decision."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

H=Path(__file__).resolve().parent
ARMS=('real','target','control','occlusion')

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def write_csv(path,rows):
    if not rows:
        return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)

def evaluate(probes,core,g):
    pos={a:{p['position']:p for p in probes[a]['observations']} for a in ARMS}
    margin=lambda a:mean(pos[a][j]['oracle_logp']-pos[a][j]['old_logp'] for j in core)
    values={a:margin(a) for a in ARMS}
    tr=values['target']-values['real']
    tc=values['target']-values['control']
    winners=[]
    for j in core:
        t=pos['target'][j]
        peers=[pos[a][j] for a in ('real','control')]
        if (t['oracle_rank']<=g['maximum_enhanced_probe_rank']
                and all(t['oracle_logp']-p['oracle_logp']>=g['minimum_oracle_logp_advantage_nats']
                        and p['oracle_rank']-t['oracle_rank']>=g['minimum_top1_rank_gain'] for p in peers)):
            winners.append(j)
    cutoff=g['minimum_mean_margin_advantage_nats']
    return dict(margin_target_vs_real=tr,margin_target_vs_control=tc,
                margin_occlusion_vs_real=values['occlusion']-values['real'],
                qualifying_core_positions=winners,qualified=tr>=cutoff and tc>=cutoff and bool(winners))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--probes',type=Path,required=True)
    a=p.parse_args()
    panel=H/'EXP-A/frozen_visual_panel.json'
    policy=H/'protocol.json'
    spec=json.loads(panel.read_text())
    assert spec['protocol_sha']==sha(policy)
    g=json.loads(policy.read_text())['gate']
    rows=defaultdict(dict)
    parity={}
    for r in map(json.loads,a.probes.read_text().splitlines()):
        if r['record']=='probe':
            assert r['arm'] not in rows[r['image_id']]
            rows[r['image_id']][r['arm']]=r
        else:
            assert r['image_id'] not in parity
            parity[r['image_id']]=r
    summaries=[]
    positions=[]
    variants=[]
    budgets=[]
    positive=[]
    for item in spec['rows']:
        i=item['image_id']
        c=item['case']
        rv=rows[i]
        auth=parity.get(i,{})
        scope=c['positions']['D']
        assert all(r['state_sha']==rv['real']['state_sha'] and r['input_g0']==c['geometry']['g0'] for r in rv.values())
        ready=tuple(sorted(rv))==tuple(sorted(ARMS)) and auth.get('parity') is True
        rec=dict(image_id=i,frame=c['frame'],active_block=c['block_start']//32,status='MEASURED' if ready else 'BLOCKED_PARITY_OR_INCOMPLETE',
                 core=item['core'],core_count=len(item['core']),qualified=False)
        if auth:
            budgets.append(dict(image_id=i,arm='native_parity',forward=auth['physical_nfe'],prefill_s=0.0,
                                model_and_check_s=auth['seconds'],receipt=auth['prefill_sha']))
        for arm,rr in rv.items():
            obs=rr['observations']
            assert [r['position'] for r in obs]==scope
            assert rr['image_sha']==item['arms'][arm]['sha256']
            positions.extend(dict(image_id=i,arm=arm,core=x['position'] in item['core'],**x) for x in obs)
            variants.append(dict(image_id=i,arm=arm,target_virtual=rr['target_virtual'],target_top1_ids=rr['target_top1_ids'],
                                 planned_write=rr['planned_write'],fallback=rr['fallback'],prefill_sha=rr['prefill_sha'],
                                 image_sha=rr['image_sha'],g0=rr['input_g0'],vision_tokens=rr['vision_end']-rr['vision_start']))
            items=[x for x in obs if x['position'] in item['core']]
            rec.update({f'{arm}_old_mean_p':mean(x['old_p'] for x in obs),
                        f'{arm}_old_top1_n':sum(x['top5_ids'][0]==x['old_id'] for x in obs),
                        f'{arm}_core_oracle_mean_p':mean(x['oracle_p'] for x in items),
                        f'{arm}_core_oracle_mean_rank':mean(x['oracle_rank'] for x in items),
                        f'{arm}_mean_entropy_nats':mean(x['entropy_nats'] for x in obs),
                        f'{arm}_mean_js_vs_real_nats':mean(x['js_vs_real'] for x in obs)})
            budgets.append(dict(image_id=i,arm=arm,forward=rr['physical_nfe'],prefill_s=rr['prefill_s'],
                                model_and_check_s=rr['probe_wall_s'],receipt=rr['prefill_sha'],peak_reserved_mib=rr['peak_reserved_mib']))
        if ready:
            rec.update(span_size=len(scope),mean_js_target_vs_control_nats=mean(p['js_vs_control'] for p in rv['target']['observations']),
                       oracle_target_top1_flips_vs_real=sum(a!=b for a,b in zip(rv['target']['target_top1_ids'],rv['real']['target_top1_ids'],strict=True)),
                       oracle_control_top1_flips_vs_real=sum(a!=b for a,b in zip(rv['control']['target_top1_ids'],rv['real']['target_top1_ids'],strict=True)),
                       **evaluate(rv,item['core'],g))
        if rec['qualified']:
            positive.append(i)
        summaries.append(rec)
    write_csv(H/'EXP-B/image_summary.csv',summaries)
    write_csv(H/'EXP-B/position_probabilities.csv',positions)
    write_csv(H/'EXP-B/virtual_candidates.csv',variants)
    write_csv(H/'EXP-B/probe_cost.csv',budgets)
    out=dict(protocol_sha=sha(policy),panel_sha=sha(panel),raw_probe_sha=sha(a.probes),qualified_image_ids=positive,
             passed=len(positive)>=g['minimum_independent_images'],
             frozen_images=len(spec['rows']),complete_paired_images=sum(r['status']=='MEASURED' for r in summaries))
    (H/'EXP-B/continuation_gate.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)

if __name__=='__main__':
    main()
