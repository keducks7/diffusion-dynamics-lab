"""Freeze archive sources and comparison rules before E6 analysis."""
import csv
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
ROOT=BASE.parents[1]
sys.path.insert(0,str(BASE))
import e1


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_manifest(path,field):
    m=read(path)
    for name,value in m[field].items():assert sha(path.parent/name)==value,name
    return m


def main():
    f=BASE/'E5-F'
    e=BASE/'E5-E'
    fm=verify_manifest(f/'e5f_manifest.json','deliverable_sha256')
    em=verify_manifest(e/'e5e_manifest.json','deliverable_sha256')
    dp=BASE/'E5-D/e5d_repair_gate.json'
    assert fm['e5d2_sha256']==em['e5d2_gate_sha256']==sha(dp) and read(dp)['status']=='NOT_RUN'
    assert fm['e5e_manifest_sha256']==sha(e/'e5e_manifest.json')
    assert fm['outcomes']['effective_repairs']==em['outcome_counts']['effective_repairs']==0
    ep=BASE/'E5-A'
    archive=read(ep/'input.json')
    hashes=read(ep/'remote_hashes.json')
    tax=list(csv.DictReader((BASE/'e1_taxonomy.csv').open()))
    rows={r['case_id']:r for r in tax}
    positives={r['case_id'] for r in tax if r['Sentence']=='True'}
    assert len(positives)==7
    catalog={}
    for case in sorted(set(archive['states'])|positives):
        r=rows[case]
        p=e1.P2/r['condition']/'traces'/f'{int(r["source_index"]):03}.json'
        assert sha(p)==r['trace_sha256']
        spec=dict(case=case,condition=r['condition'],image=r['image'],stratum=archive['states'].get(case,{}).get('stratum','supplementary_sentence_positive'),
                image_id=int(r['image_id']),terminal_sentence_positive=case in positives,
                archive_trace_path=str(p.relative_to(ROOT)),trace_sha256=sha(p),
                e1_terminal_roundtrip=r['roundtrip_exact']=='True',
                forecast_path=None,forecast_sha256=None)
        if case in archive['states']:
            q=f'run/probabilities/{case}.json'
            assert sha(ep/q)==hashes[q]
            spec.update(forecast_path=str((ep/q).relative_to(BASE)),forecast_sha256=hashes[q])
        catalog[case]=spec
    arms=read(f/'e5f_state_validation.json')['cases']
    fsource={}
    for case,proof in arms.items():
        p=f/proof['source']/'run/frozen_controls.json'
        assert sha(p)==proof['hashes']['run/frozen_controls.json']
        hit=read(p)
        assert hit['target_triggered'] and hit['live_plan_matches_archive']
        assert len(hit['target_d2'])==1
        fsource[case]=dict(first_forward=hit['forward'],target=hit['target'],live_d2=hit['target_d2'][0],
                    controls_source=str(p.relative_to(BASE)),controls_sha256=sha(p))
    policy=dict(
      a1='Native archived primary probed cases plus all other E1 sentence-positive images. Same E5-A causal-input word boundary and exact roundtrip detector. D1 fills only archived current Top1. Never use final text as detector input.',
      sensitivity='D1_high inherits E5-A threshold 0.70. No threshold search. Final P2 range/signature used only to attribute detected events and audit trajectories.',
      a2='Compare Native/Risk Veto/Target T2M/Context T2M/Context Hold using E5-F trajectories and E5-E exact references. For ordinary Context T2M reuse Hold round-1 logits only after exact input and pre-hold plan check, later unsaved logits remain unknown.',
      a3='Observe the two online D2 phrases from E5-F. Match each of four copies to an exact seven-word occurrence on a different archived image with the same Vanilla L128/B128/S32 and effective length. Minimize total normalized distance in F1 initial mean confidence, median native commit, token center and token span size by exhaustive small assignment. No stability outcomes enter matching.',
      eos='Read-only all fixed P2 100/100 samples for each included method/steps condition. Same-condition results separate. Count earliest written EOS, its native rank and commit confidence, plus effective length and time remaining. No invented raw logit.',
      pilot='No structural GPU execution. Feasibility uses only actual time-local events and forecast, never final anchor selection. A pilot needs phrase-boundary K, observable group, budget and same-K ordinary span feasibility.'
    )
    result=dict(catalog=catalog,primary=fsource,policy=policy,e5f_manifest_sha256=sha(f/'e5f_manifest.json'),
                e5e_manifest_sha256=sha(e/'e5e_manifest.json'),e5d2_gate_sha256=sha(dp),
                e1_taxonomy_sha256=sha(BASE/'e1_taxonomy.csv'),
                e5a_plan_sha256=sha(ep/'input.json'),e5f_trajectories_sha256=sha(f/'e5f_interventions.jsonl'),
                tokenizer_sha256=sha(e1.TOKENIZER))
    raw=json.dumps(result,ensure_ascii=False,indent=2)+'\n'
    p=HERE/'plan.json'
    if p.exists():assert p.read_text()==raw
    else:p.write_text(raw)
    (HERE/'seal.json').write_text(json.dumps({'plan_sha256':sha(p)})+'\n')
    print(sha(p),len(catalog),sum(bool(r['forecast_path']) for r in catalog.values()))


if __name__=='__main__':main()
