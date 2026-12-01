"""Analyze branch-level persistence and EOS provenance using saved traces."""
import csv
import json

from native import (PLAN, BASE, EOS, MASK, TK, e1, matching_anchor, read, repeat_scan, sha, validate_trace)


def materialize(frame,array,points=None):
    result=[]
    for p,v in enumerate(frame['before']):
        if v!=MASK:
            result.append(v)
        elif array is not None:
            result.append(array[p])
        else:
            result.append((points or {}).get(p))
    return result


def group_events(ids,state):
    events=repeat_scan(tuple(ids))[0]
    return any(e['kind']=='Sentence_R3' and matching_anchor(e,state['target']) for e in events)


def calculate_recovery(fstates):
    path=BASE/'E5-F/e5f_interventions.jsonl'
    assert sha(path)==PLAN['e5f_trajectories_sha256']
    rows=[json.loads(x) for x in path.read_text().splitlines()]
    by={(r['summary']['case'],r['summary']['arm']):r for r in rows}
    timeline=[]
    summaries=[]
    for case,state in fstates.items():
        i,j=state['i'],state['context_j']
        anchors=set(state['target']['first_legal_positions']+state['target']['later_legal_positions'])
        source=by[case,'A_native']
        live=source['trace']['trace']
        assert len(live)==33-state['forward'] and source['trace']['final_ids']==state['original_ids']
        baseline={f['forward']:f for f in live}
        hold=by[case,'E_context_hold']['trace']['trace'][0]
        for name in ('A_native','B_risk_veto','D_target_t2m','E_context_no_hold','E_context_hold'):
            branch=by[case,name]
            run=branch['trace']
            frames=run['trace']
            s=branch['summary']
            assert len(frames)==len(live) and run['logical_generation_nfe']==32
            old_view_diff=None
            old_mask_diff=None
            old_both_mask=None
            changed_rows=[]
            tracked=i if name in ('B_risk_veto','D_target_t2m') else (j if name.startswith('E_context') else None)
            for f in frames:
                n=f['forward']
                a=baseline[n]
                actual=f.get('policy_top1')
                from_source='E5F observed full policy Top1' if actual is not None else 'E5E sparse i/j and native commits'
                points={}
                if actual is None:
                    points={p:v for p,v in zip(f['positions'],f['proposed'],strict=True)}
                    points.update({i:f['target_i_predicted'],j:f['remask_j_predicted']})
                    if n==state['forward']:
                        assert f['before']==hold['before'] and hold['unmodified_positions']==f['positions']
                        assert [hold['policy_top1'][p] for p in f['positions']]==f['proposed']
                        assert hold['policy_top1'][i]==f['target_i_predicted'] and hold['policy_top1'][j]==f['remask_j_predicted']
                        actual=hold['policy_top1']
                        from_source='E5F Hold first Forward exact input; saved before holding j'
                base_view=materialize(a,a['policy_top1'])
                view=materialize(f,actual,points)
                known={p for p,x in enumerate(view) if x is not None}
                delta={p for p in known if view[p]!=base_view[p]}
                both_mask={p for p in known if f['before'][p]==a['before'][p]==MASK}
                mask_delta=delta&both_mask
                if old_view_diff is not None:
                    simultaneous=(old_view_diff-delta)&known
                    pure_recovery=(old_mask_diff-mask_delta)&old_both_mask&both_mask
                else:
                    simultaneous=set()
                    pure_recovery=set()
                changed_after={p for p,(x,y) in enumerate(zip(f['after'],a['after'],strict=True)) if x!=y}
                committed_diff={p for p in changed_after if f['after'][p]!=MASK and a['after'][p]!=MASK}
                if tracked is not None:
                    replayed=(actual[tracked] if actual is not None else points.get(tracked)) if f['before'][tracked]==MASK else None
                else:
                    replayed=None
                entry=dict(case=case,arm=name,forward=n,prediction_source=from_source,
                    tracked_position=tracked,tracked_input_mask=f['before'][tracked]==MASK if tracked is not None else None,
                    tracked_current_prediction=replayed,tracked_prediction_equals_native_final=(replayed==state['original_ids'][tracked]) if replayed is not None else None,
                    tracked_restored_after=f['after'][tracked]==state['original_ids'][tracked] if tracked is not None else None,
                    i_before=f['before'][i],i_after=f['after'][i],j_before=f['before'][j],j_after=f['after'][j],
                    target_span_known_view=len(known&anchors),target_span_token_count=len(anchors),
                    whole_view_known=len(known),whole_view_missing_positions=sorted(set(range(128))-known),
                    whole_view_diff_positions=sorted(delta),
                    target_view_diff_positions=sorted(delta&anchors),
                    common_mask_prediction_den=len(both_mask),common_mask_prediction_diff_positions=sorted(mask_delta),
                    target_common_mask_prediction_den=len(both_mask&anchors),target_common_mask_prediction_diff_positions=sorted(mask_delta&anchors),
                    target_simultaneously_realigned_positions=sorted(simultaneous&anchors),
                    target_shared_mask_only_realigned_positions=sorted(pure_recovery&anchors),
                    target_retained_state_diff_positions=sorted(changed_after&anchors),
                    target_retained_committed_id_diff_positions=sorted(committed_diff&anchors),
                    outside_target_retained_committed_id_diff_positions=sorted(committed_diff-anchors),
                    target_r3_visible=group_events(f['after'],state),actual_commits=f['positions'],remask_after=f.get('remask_after_commit'),
                    held_through=f.get('held_through_forward'))
                timeline.append(entry)
                changed_rows.append(entry)
                old_view_diff=delta
                old_mask_diff=mask_delta
                old_both_mask=both_mask
            max_first=changed_rows[0]
            first_effect=next((r['forward'] for r in changed_rows if r['target_view_diff_positions']),None)
            stable=None
            if first_effect is not None:
                for k,row in enumerate(changed_rows):
                    if row['forward']<=first_effect:continue
                    if all(v['target_span_known_view']==v['target_span_token_count'] and not v['target_view_diff_positions']
                           for v in changed_rows[k:]):
                        stable=row['forward']
                        break
            first_reprediction=next((r['forward'] for r in changed_rows if r['tracked_current_prediction'] is not None
                                   and (name not in ('B_risk_veto','D_target_t2m') or r['forward']>state['forward'])),None)
            first_restored=next((r['forward'] for r in changed_rows if r['tracked_prediction_equals_native_final']
                               and (name not in ('B_risk_veto','D_target_t2m') or r['forward']>state['forward'])),None)
            recommit=s['i_final_commit_forward'] if tracked==i else (s['j_recommit_forward'] if tracked==j else None)
            summary=dict(case=case,arm=name,tracked_position=tracked,first_prediction_after_action=first_reprediction,
                first_prediction_restoring_original_id=first_restored,actual_recommit=recommit,
                first_target_resolved_view_effect=first_effect,stable_target_resolved_view_match=stable,
                first_affected_target_prediction_count=len(max_first['target_common_mask_prediction_diff_positions']),
                first_target_common_mask_den=max_first['target_common_mask_prediction_den'],
                first_resolved_view_change=len(max_first['whole_view_diff_positions']),
                max_joint_realigned_target_view=max(len(r['target_simultaneously_realigned_positions']) for r in changed_rows),
                max_joint_realigned_shared_mask_predictions=max(len(r['target_shared_mask_only_realigned_positions']) for r in changed_rows),
                fully_observed_target_frames=sum(r['target_span_known_view']==r['target_span_token_count'] for r in changed_rows),
                total_frames=len(changed_rows),target_r3_eliminated=s['target_r3_eliminated'],
                first_actual_target_r3=s['first_visible_target_r3_forward'],
                final_changed_target_positions=sorted(set(s['changed_positions'])&anchors),
                final_changed_outside_target_positions=sorted(set(s['changed_positions'])-anchors))
            summaries.append(summary)
    return timeline,summaries


def eos_audit(samples):
    conditions=('Vanilla_S32','Vanilla_S128','CoTA++_S32')
    taxonomy={r['case_id']:r for r in csv.DictReader((BASE/'e1_taxonomy.csv').open())}
    out=[]
    for cond in conditions:
        for i in range(100):
            case=f'{cond}_{i:03}'
            label=taxonomy[case]
            src=e1.P2/cond/'traces'/f'{i:03}.json'
            source_sha=sha(src)
            assert source_sha==label['trace_sha256']
            data=read(src)
            trace,final=validate_trace(data,{})
            written=[(f['forward'],p,confidence) for f in trace
                     for p,y,confidence in zip(f['positions'],f['proposed'],f['confidence'],strict=True) if y==EOS]
            assert min((p for _,p,_ in written),default=128)==(final.index(EOS) if EOS in final else 128)
            effective=min((p for _,p,_ in written),default=128)
            m=next((r for r in written if r[1]==effective),None)
            obs=samples.get(case,{})
            data_events=obs.get('events',[])
            first_full=next((r for r in data_events if r['phase']=='Committed' and r['kind']=='Sentence_R3' and r['target_attributed_offline']),None)
            right=max(first_full['second']) if first_full else None
            top_eos=min((f['forward'] for f in trace if f['forward'] in obs.get('top',{}) and
                       effective<128 and f['before'][effective]==MASK and obs['top'][f['forward']]['predicted_ids'][effective]==EOS),default=None)
            end=trace[-1]
            text=data['metrics']['text']
            lexical_pos=label['Sentence']=='True'
            before_full=None
            if first_full:
                before_full_code=trace[first_full['forward']-1]['before']
                before_full=TK.decode(before_full_code[:effective],skip_special_tokens=False)
            out.append(dict(case=case,condition=cond,image_id=int(label['image_id']),nfe=len(trace),
                trace_sha256=source_sha,initial_eos=EOS in trace[0]['before'],full_sentence_repeat=lexical_pos,
                effective_len=effective,first_visible_eos_commit_forward=m[0] if m else None,
                first_eos_any_written=min((q[0] for q in written),default=None),
                first_eos_top1_same_pos_if_observed=top_eos,first_eos_pos=effective if m else None,
                native_eos_argmax_rank=1 if m else None,native_eos_commit_prob=m[2] if m else None,
                eos_candidate_observation='all native mask Top1' if obs.get('top') else 'committed candidates only',
                first_full_target_repeat_forward=first_full['forward'] if first_full else None,
                repeat_to_eos_token_gap=effective-right-1 if right is not None and m else None,
                forwards_past_full_repeat=len(trace)-first_full['forward'] if first_full else None,
                final_forward_commits_in_last_eight=sum(effective-8<=p<effective for p in end['positions']),
                observed_before_first_repeat_with_masks=before_full,
                final_has_terminal_punctuation=text.rstrip().endswith(('.','!','?','。','！','？')),
                final_roundtrip_exact=label['roundtrip_exact']=='True'))
    assert len(out)==300
    return out
