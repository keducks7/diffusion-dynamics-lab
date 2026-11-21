"""Freeze E4-0 positions and verify the original and reusable trajectories."""
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path[:0] = [str(BASE/'e3'), str(BASE)]
from audit_trajectory import csv_write, native_steps, read, write
from e1 import EOS, MASK, P2, TOKENIZER, align, map_events, spans
from tokenizers import Tokenizer

CASES = {
    'Vanilla_S32_022': (29125, 24, [(76, 92), (110, 126)], [118, 121], [84, 87]),
    'Vanilla_S32_007': (6723, 17, [(10, 22), (32, 44)], [14, 15], [36, 37]),
}
E3 = BASE/'e3'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_chain(row, x, final, step, positions, mask, special):
    initial = x.copy()
    for i in positions:
        initial[i] = MASK
    assert row['initial_ids_before_remask'] == x and row['initial_ids_after_remask'] == initial
    assert row['positions'] == positions and row['extra_forward'] == 0
    assert row['initial_masks'] == initial.count(MASK)
    assert row['remasked_original_ids'] == [x[i] for i in positions]
    assert row['actual_remaining_forward'] == len(row['trace']) == 32-step
    assert row['actual_total_trajectory_forward'] == 32 and row['valid_completion']
    assert row['quota'] == [f['quota'] for f in row['trace']]
    expected = initial.copy()
    for i, frame in enumerate(row['trace'], step+1):
        assert frame['forward'] == i and frame['before'] == expected
        assert len(set(frame['positions'])) == frame['quota'] == len(frame['proposed'])
        for pos, token in zip(frame['positions'], frame['proposed'], strict=True):
            assert pos < 127 and expected[pos] == MASK and token not in special
            expected[pos] = token
        assert frame['after'] == expected and expected.count(MASK) == frame['masks_remaining']
    assert expected == row['raw_ids_after'] and MASK not in expected
    assert expected.index(EOS) == row['eos_position'] == 127
    assert all(v == expected[i] for i,v in enumerate(initial) if v != MASK)
    assert row['remasked_final_ids'] == [expected[i] for i in positions]
    assert row['original_token_restored_count'] == sum(expected[i] == x[i] for i in positions)
    assert row['final_ids_equal_historical'] == (expected == final)
    return {'before_masks': x.count(mask), 'after_remask_masks': initial.count(mask)}


def main():
    archived = read(E3/'input.json')
    manifest = read(E3/'e3_manifest.json')
    old_lock = read(E3/'source_lock.json')
    assert sha(E3/'input.json') == old_lock['frozen_input_sha256']
    assert sha(E3/'worker.py') == manifest['deployment']['worker_sha256']
    assert manifest['online']['replay_pairs_passed'] == 3
    assert read(E3/'run/complete.json') == manifest['online']
    assert read(E3/'run/environment.json') == manifest['environment']
    old_hashes = read(E3/'remote_artifacts_sha256.json')
    for name in ('run/environment.json', 'run/sampler.json', 'run/e3_native_replay.json'):
        assert sha(E3/name) == old_hashes[name]
    old_sampler = read(E3/'run/sampler.json')
    assert old_sampler['source_sha256'] == old_lock['live_original_sampler_sha256']
    assert old_sampler['block'] == 128 and old_sampler['steps'] == 32
    assert old_sampler['temperature'] == old_sampler['cfg_scale'] == archived['seed'] == 0
    tk = Tokenizer.from_file(str(TOKENIZER))
    special = {i for i,v in tk.get_added_tokens_decoder().items() if v.special}
    special.update({MASK, EOS, 126081, 126080, 126346, 126347})
    tokenizer_hash = sha(TOKENIZER)
    assert tokenizer_hash == next(row['sha256'] for row in manifest['weights']['verified']
                                  if row['model']=='LLaDA-V' and row['name']=='tokenizer.json')
    states, pairs, reuse, branches, sources, gates = {}, [], {}, {}, {}, {}
    for case,(image_id,step,ranges,early,late) in CASES.items():
        state = archived['states'][case]
        trace_path = P2/'Vanilla_S32/traces'/f"{case[-3:]}.json"
        trace_source = dict(state,source_trace_path=str(trace_path),
                            trace_sha256=manifest['trajectories_sha256'][case])
        trace, commits = native_steps(trace_source)
        assert trace == state['trace'] and state['image_id'] == image_id
        x = trace[step-1]['after']
        assert x.index(EOS) == 127 and trace[0]['after'][127] == EOS
        aligned = align(tk,state['original_text'],state['effective_ids'],True)
        assert aligned['roundtrip_exact']
        first,later = [list(range(lo,hi+1)) for lo,hi in ranges]
        assert not set(first)&set(later)
        assert first == state['target']['first_token_overlaps'] and later == state['target']['later_token_overlaps']
        events = spans(state['original_text'])
        map_events(events,aligned)
        assert state['target'] in events
        vision_path = E3/'run/vision'/f'{case}.json'
        assert sha(vision_path) == old_hashes[f'run/vision/{case}.json']
        vision = read(vision_path)
        image_path = BASE/state['image_path']
        assert sha(image_path) == state['image_sha256'] == vision['image_sha256']
        assert all(vision[key] == state['source_vision'][key] for key in (
            'image_size','prompt','prompt_sha256','input_ids','expanded_prompt_tokens','vision_tokens'))
        copies = {i+1:{'first_commit':min(commits[p][0] for p in r),
                       'completion_step':max(commits[p][0] for p in r)}
                  for i,r in enumerate((first,later))}
        order = sorted(copies,key=lambda i:copies[i]['completion_step'])
        assert copies[order[0]]['completion_step'] < copies[order[1]]['first_commit']
        assert set(early)<=set((first,later)[order[0]-1])
        assert set(late)<=set((first,later)[order[1]-1])
        old_choice = next(c for c in archived['candidates'] if c['case_id']==case and c['timing']=='T1')
        assert old_choice['step'] == step and old_choice['remaining_native_steps'] == 32-step
        assert hashlib.sha256(__import__('json').dumps(x,separators=(',',':')).encode()).hexdigest() == old_choice['state_sha256']
        check = read(E3/'run/e3_native_replay.json')['rows'][f'{case}_T1']
        assert all(check[key] for key in ('passed','exact_final_ids','exact_all_commit_positions_tokens_and_states'))
        arm_map = {}
        archived_by_arm = {}
        for k in (1,2):
            for j,(a,b) in enumerate(zip(early[:k],late[:k],strict=True),1):
                assert all(p in aligned['legal_positions'] and x[p] not in special and p<127 and
                           commits[p][0]<=step and x[p]==state['raw_ids'][p] for p in (a,b))
                assert x[a] == x[b]
                pairs.append(dict(state_id=case,image_id=image_id,step_index=step,mask_count=k,
                    token_pair=j,old_id=x[a],token=tk.decode([x[a]],skip_special_tokens=False).strip(),
                    early_position=a,late_position=b,early_commit_step=commits[a][0],
                    late_commit_step=commits[b][0],early_age=step-commits[a][0],
                    late_age=step-commits[b][0],early_textual_copy=order[0],late_textual_copy=order[1],
                    early_completion_step=copies[order[0]]['completion_step'],
                    late_completion_step=copies[order[1]]['completion_step']))
            for label, ps in (('early',early[:k]),('late',late[:k])):
                arm = f'{label}_K{k}'
                arm_map[arm] = ps
                if ps == old_choice['positions_by_k'][str(k)]:
                    legacy = f'run/branches/{case}_T1_A{k}.json'
                    path=E3/legacy
                    assert sha(path)==old_hashes[legacy]
                    old=read(path)
                    assert old['case_id']==case and old['timing']=='T1' and old['step']==step
                    validate_chain(old,x,state['raw_ids'],step,ps,MASK,special)
                    archived_by_arm[arm] = dict(path=legacy,sha256=sha(path),branch=old['branch'],
                        remaining_nfe=old['actual_remaining_forward'])
                    branches[f'{case}_{arm}'] = old
        assert len(archived_by_arm) == 2
        states[case] = state
        reuse[case] = archived_by_arm
        gates[case] = dict(passed=True,archived_trace_sha256=sha(trace_path),state_sha256=old_choice['state_sha256'],
            step_index=step,remaining=32-step,copies=copies,copy_positions=ranges,
            early_textual_copy=order[0],late_textual_copy=order[1],
            roundtrip_exact=True,eos_position=127,legal_body_positions=True,input_masks=x.count(MASK),
            earlier_completed_copy=order[0],later_completed_copy=order[1],positions_by_arm=arm_map,
            archived_native_replay=check['passed'])
        sources[case] = dict(archive=str(trace_path),archive_sha256=sha(trace_path),image_sha256=sha(image_path),
                             old_vision=vision,old_vision_sha256=sha(vision_path))
    write(HERE/'input.json',dict(states=states,candidates=gates,steps=32,seed=0,panel_sha256=archived['panel_sha256']))
    write(HERE/'gate0.json',dict(passed=True,cases=gates,sources=sources,tokenizer_sha256=tokenizer_hash,
        old_sampler=old_sampler,old_environment=manifest['environment'],reuse=reuse))
    write(HERE/'reuse.json',branches)
    write(HERE/'source_lock.json',dict(old_lock,frozen_input_sha256=sha(HERE/'input.json'),
        reused_branches_sha256=sha(HERE/'reuse.json'),gate0_sha256=sha(HERE/'gate0.json'),
        old_e3_worker_sha256=sha(E3/'worker.py'),old_e3_manifest_sha256=sha(E3/'e3_manifest.json'),
        live_original_forward_sha256=manifest['environment']['forward_source_sha256']))
    write(HERE/'weight_spec.json',[
        {k:v for k,v in row.items() if k in ('model','name','sha256','size')}
        for row in manifest['weights']['verified']])
    csv_write(HERE/'e4_candidate_pairs.csv',pairs)
    print({case:{'reused':sorted(reuse[case]),'reserved':g['remaining']} for case,g in gates.items()})


if __name__=='__main__':
    main()
