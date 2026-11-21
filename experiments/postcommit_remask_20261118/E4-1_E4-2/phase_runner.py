"""Execute frozen probe sets or the separately gated online continuations."""
import math

from audit_trajectory import read, write


def mask_key(positions):
    return ','.join(map(str,sorted(positions)))


def compare_probes(a,b):
    assert a['initial_ids_after_remask']==b['initial_ids_after_remask']
    frame_keys=('forward','before','after','positions','proposed','quota','masks_remaining',
                'full_generation_argmax')
    assert all(a['first_frame'][k]==b['first_frame'][k] for k in frame_keys)
    diff=0.0
    for policy,aa in a['masked_probe'].items():
        for p,stats in aa.items():
            other=b['masked_probe'][policy][p]
            for k,v in stats.items():
                if type(v) is float:
                    diff=max(diff,abs(v-(math.log(other["p_old_masked"]) if k=="log_p_old_masked" and k not in other else other[k])))
                else:
                    assert v==other[k]
    assert diff<=1e-6,diff
    return diff


def probes(plan,reuse,prompts,continuation,out):
    total=0
    used_archives=0
    requested=0
    case_results={}
    anchor_checks={}
    for case,state in plan['states'].items():
        choice=plan['candidates'][case]
        prompt=prompts[case]
        sets={tuple(ps) for row in plan['targets']+plan['normal'] if row['case_id']==case
              for ps in row['arms'].values()}
        assert len(sets)==len({mask_key(p) for p in sets})
        requested+=len(sets)
        old= reuse['probes'][case]
        anchor=[plan['anchor_positions'][case]]
        anchor_key=mask_key(anchor)
        anchor_row=continuation(state,choice,prompt,anchor,'historical_anchor',probe_only=True)
        max_diff=compare_probes(anchor_row,old[anchor_key])
        anchor_checks[case]=dict(positions=anchor,passed=True,max_abs_delta=max_diff)
        write(out/'probes'/f'{case}_anchor.json',anchor_row)
        total+=1
        cached={}
        for ps in sorted(sets):
            key=mask_key(ps)
            if key==anchor_key:
                row=dict(anchor_row,source='fresh_E41_anchor')
            elif key in old:
                row=old[key]
                used_archives+=1
            else:
                row=continuation(state,choice,prompt,list(ps),f'probability_{key}',probe_only=True)
                row['source']='fresh_E41'
                total+=1
            cached[key]=row
        write(out/'probes'/f'{case}.json',cached)
        case_results[case]=dict(unique_mask_sets=len(cached),fresh=sum(r['source']!='E4-0' for r in cached.values()))
        print('E41',case,case_results[case],flush=True)
    write(out/'anchor_checks.json',anchor_checks)
    assert total+used_archives==requested
    return dict(text_forward=total,archive_probe_reuses=used_archives,unique_mask_sets=requested,
                case_results=case_results,vision_preparations=len(prompts),original_generations=0)


def online(plan,reuse,prompts,continuation,out,request):
    assert request['passed'] and request['eligible_to_run_K2']
    assert request['candidate_sha256']==request['expected_candidate_sha256']
    cost=0
    reused=0
    skip_k4={}
    executed=[]
    for case,state in plan['states'].items():
        choice=plan['candidates'][case]
        old=reuse['continuations'][case]
        base=dict(old[''],source='E4-0',phase='native',control='native',K=0)
        write(out/'branches'/f'{case}_native.json',base)
        reused+=1
        for k in (2,4):
            if k==4:
                skip_k4[case]=not (
                    previous['cross']['valid_completion'] and
                    previous['cross']['target_sentence_repeat_eliminated'] is True and
                    all(previous[tag]['target_sentence_repeat_eliminated'] is False
                        for tag in ('within_first','within_second','matched_random')))
                if skip_k4[case]:
                    continue
            arms=plan['online'][case][str(k)]
            current={}
            for tag in ('cross','within_first','within_second','matched_random'):
                ps=arms[tag]
                key=mask_key(ps)
                if key in old:
                    row=dict(old[key],source='E4-0')
                    reused+=1
                else:
                    row=continuation(state,choice,prompts[case],ps,tag)
                    row['source']='fresh_E42'
                    cost+=row['actual_remaining_forward']
                row.update(phase='online',control=tag,K=k)
                path=f'{case}_K{k}_{tag}.json'
                write(out/'branches'/path,row)
                current[tag]=row
                executed.append(path)
                print('E42',case,k,tag,row['source'],row['target_sentence_repeat_eliminated'],flush=True)
            previous=current
    return dict(text_forward=cost,archived_continuations=reused,new_extra_probe_forward=0,
                branches=executed,k4_skipped=skip_k4,vision_preparations=len(prompts),original_generations=0)
