"""Freeze the previously registered single-position candidates without reselection."""
import csv
import gzip
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = BASE.parents[1]
PANEL_SHA = '08cac1c57107def8df1fb6a534e9b2517b92251949a9138df75d4064e6ff2ec2'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, obj):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def main():
    panel = (BASE/'e1_cases.jsonl').read_bytes()
    e1 = read(BASE/'e1_audit.json')
    old = read(BASE/'run_manifest.json')
    assert sha(panel) == PANEL_SHA == e1['panel_sha256'] == old['final_panel_sha256']
    cases = {s['case_id']:s for s in map(json.loads,panel.splitlines())}
    assert len(cases) == 32 and len({s['image_id'] for s in cases.values()}) == 31
    frozen_csv = BASE/'e2_position_results.csv'
    assert old['artifacts']['e2_position_results.csv'] == sha(frozen_csv.read_bytes())
    with frozen_csv.open(newline='') as stream:
        candidates = list(csv.DictReader(stream))
    assert len(candidates) == 38
    p5 = BASE/'sources/p5v'
    archive = read(p5/'source_manifest.json')
    references = read(p5/'p2_fixed_references.json')
    assert sha((p5/'p2_fixed_references.json').read_bytes()) == archive['p2_fixed_references.json']['sha256']
    assert sha((p5/'analysis.json').read_bytes()) == archive['analysis.json']['sha256']
    core = p5/'repair_core_executed.py'
    assert sha(core.read_bytes()) == old['sources']['p5v_executed_core_sha256']
    runnable = {}
    states = {}
    for index, row in enumerate(candidates):
        row.update(candidate_id=index+1)
        state_id = row['case_id']
        case = cases[state_id]
        assert row['source_trace_sha256'] == case['trace_sha256']
        assert row['target_text'] == case['original_text'][slice(*json.loads(row['target_chars']))]
        positions = json.loads(row['mask_positions'])
        if not positions:
            row.update(disposition='missing_visual_word', intervention_id='')
            continue
        assert positions == [positions[0]] and int(row['mask_k']) == 1
        pos = positions[0]
        assert pos in case['token_mapping']['legal_positions'] and case['token_mapping']['roundtrip_exact']
        if row['target_type'] == 'H':
            assert row['status']=='pending_control_review_and_one_state_gate'
            row.update(disposition='pending_control_fact_review', intervention_id='')
            continue
        target = [
            e for e in case['events']
            if e['type']==row['target_type'] and e['kind']==row['target_label']
            and e['later_chars']==json.loads(row['target_chars']) and e['mapped']
        ]
        assert len(target)==1 and pos in target[0]['later_copy_only_positions']
        assert case['final_state_verified'] and case['L']==case['B']==128
        ref = references['conditions'][case['condition']][case['source_index']]
        for field in ('raw_ids','effective_ids','original_nfe','trace_sha256','image'):
            assert ref[field]==case[field],(state_id,field)
        trace_path = ROOT/case['source_trace_path']
        trace = trace_path.read_bytes()
        assert sha(trace)==case['trace_sha256']
        assert json.loads(trace)['trace'][-1]['after']==case['raw_ids']
        assert sha((BASE/case['image_path']).read_bytes())==case['image_sha256']
        item = f"n100/{case['condition']}/attempt1/{case['source_index']:03d}.json.gz"
        source = (p5/item).read_bytes()
        assert sha(source)==archive[item]['sha256']
        historical = next(x for x in json.loads(gzip.decompress(source))['records']
                          if x['arm']=='No Repair' and x['extra_nfe']==4 and x['visual_condition']=='Real Image')
        before = historical['all_old_token_probabilities_before']
        assert historical['raw_ids_before']==case['raw_ids']==historical['raw_ids_after']
        assert float(row['selection_probability'])==before[pos]
        if 'lowest_current_old_probability' in row['role'].split('|'):
            assert pos==min(target[0]['later_copy_only_positions'], key=lambda i:(before[i],i))
        states[state_id] = dict(case, historical_probe=before, historical_vision=historical['vision'],
                                historical_probe_sha256=sha(source))
        ident = f'{state_id}_p{pos:03d}_f4_real'
        row.update(disposition='eligible', intervention_id=ident, target=target[0])
        group = runnable.setdefault(ident,dict(intervention_id=ident,state_id=state_id,position=pos,
                                              budget=4,image_condition='Real Image',targets=[]))
        group['targets'].append(index+1)
    plan = dict(panel_sha256=PANEL_SHA, candidates=candidates, states=states,
                interventions=list(runnable.values()), selection_seed=20261118, model_seed=0,
                model_revision=old['model_revision'], vision_revision=old['vision_revision'],
                archived_repair_core_sha256=sha(core.read_bytes()), p5v_analysis_sha256=sha((p5/'analysis.json').read_bytes()),
                candidates_sha256=sha(frozen_csv.read_bytes()))
    write(HERE/'input.json',plan)
    print(len(candidates),'candidate rows',len(runnable),'unique positions',len(states),'states')
    

if __name__=='__main__':
    main()
