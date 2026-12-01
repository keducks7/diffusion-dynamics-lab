"""Replay the frozen strict detector and grade Soft warnings after inference."""
from collections import Counter, defaultdict

from prepare import BASE, HERE, PROTOCOL, PLAN, ROOT, TK, SPECIAL, MASK, read, sha, predictions, validate_trace, detect, csv_out, save
from soft import warnings
from audit_trajectory import committed_runs

PHASES=('D0','D1','D1_high','D2','Committed')
RISK_TYPES={'Partial_R3','Sentence_R3'}

def event_key(e):
    return tuple(e['words']),tuple(e['first']),tuple(e['second'])

def strict_key(e):
    return e['kind'],event_key(e)

def grouped_events(ids):
    events,bad=detect(TK,ids,SPECIAL)
    return events,bad,len(list(committed_runs(ids,SPECIAL)))

def projection(before,top,confidence,min_conf=None):
    return [top[p] if token==MASK and top[p] not in SPECIAL and
            (min_conf is None or confidence[p]>=min_conf) else token for p,token in enumerate(before)]

def track(case,trace,forecasts,policy):
    coverage=[]
    strict=[]
    soft_rows=[]
    for frame in trace:
        t=frame['forward']
        before=frame['before']
        fc=forecasts[t]
        top,prob=fc['predicted_ids'],fc['confidence']
        virtual=projection(before,top,prob)
        current_plan=before.copy()
        for i in frame['positions']:
            current_plan[i]=top[i]
        assert current_plan==frame['after']
        raw={phase:grouped_events(view) for phase,view in [('D0',before),('D1',virtual),
                ('D1_high',projection(before,top,prob,.70)),('D2',current_plan),('Committed',frame['after'])]}
        d0={strict_key(e) for e in raw['D0'][0]}
        rows=[]
        for phase in PHASES:
            es,bad,n=raw[phase]
            for e in es:
                positions=set(e['first']+e['second'])
                inferred=sorted(p for p in positions if before[p]==MASK)
                rows.append(dict(case=case,forward=t,phase=phase,**e,
                      introduced_vs_D0=strict_key(e) not in d0,inferred_positions=inferred,
                      inferred_probability=[prob[p] for p in inferred] if phase in ('D1','D1_high','D2') else []))
        strict.extend(rows)
        risk,n_runs,rejected,proved=warnings(before,virtual,frame['positions'],prob,policy,raw['D0'][0])
        assert n_runs==raw['D1'][2] and len(rejected)==raw['D1'][1]
        real=set(p for lo,hi,_ in committed_runs(virtual,SPECIAL) for p in range(lo,hi))
        assert proved<=real
        masked={p for p,v in enumerate(before) if v==MASK}
        for e in risk:
            band=e.get('min_mask_confidence')
            e.update(case=case,forward=t,online_features_only=True,
                     min_confidence_band=(None if band is None else str(sum(band>=x for x in policy['confidence_bands']))))
        counts=Counter(e['status'] for e in risk)
        coverage.append(dict(case=case,forward=t,input_mask_count=len(masked),planned_commit_positions=frame['positions'],
             strict_runs={phase:n for phase,(_,_,n) in raw.items()},
             strict_rejected_runs={phase:bad for phase,(_,bad,_) in raw.items()},
             strict_counts={phase:dict(Counter(e['kind'] for e in arr)) for phase,(arr,_,_) in raw.items()},
             soft_runs=n_runs,soft_full_runs=n_runs-len(rejected),
             soft_partial_recovered_runs=sum(bool(x['locally_certified_word_positions']) for x in rejected),
             soft_fully_unparseable_runs=sum(not x['locally_certified_word_positions'] for x in rejected),
             predicted_lexical_position_den=len(real&masked),predicted_boundary_verified_position_n=len(proved&masked),
             lexical_position_den=len(real),boundary_verified_position_n=len(proved),soft_candidate_counts=dict(counts),
             feature_inputs_verified=True))
        soft_rows.extend(risk)
    return coverage,strict,soft_rows

def belongs(key,form):
    words,left,right=key
    match=any(tuple(form['words'][j:j+len(words)])==words for j in range(len(form['words'])-len(words)+1))
    return match and set(left)<=set(form['first']) and set(right)<=set(form['second'])

def grade(case,positive,coverage,strict,soft,fixed_target=None):
    terminal=[e for e in strict if e['forward']==32 and e['phase']=='Committed' and e['kind']=='Sentence_R3']
    assert bool(terminal)==positive
    fixed_form=None
    if fixed_target:
        fixed_form=dict(words=fixed_target['words'],first=fixed_target['first_legal_positions'],
                        second=fixed_target['later_legal_positions'])
    actual={}
    for e in strict:
        if e['phase']=='Committed' and e['kind'] in RISK_TYPES:
            actual.setdefault(event_key(e),e['forward'])

    def formal(phase,target=False,sentence=False,reference=None):
        arr=[e for e in strict if e['phase']==phase and e['kind'] in RISK_TYPES and
             (not sentence or e['kind']=='Sentence_R3') and
             (phase!='Committed' or e['introduced_vs_D0']) and
             (phase not in ('D1','D1_high','D2') or e['introduced_vs_D0'] and bool(e['inferred_positions'])) and
             (not target or any(belongs(event_key(e),f) for f in terminal)) and
             (reference is None or belongs(event_key(e),reference))]
        return min((e['forward'] for e in arr),default=None)

    grouped=defaultdict(list)
    threshold=PROTOCOL['a']['persistence_consecutive_forwards']
    for row in soft:
        if row['status']=='risk':
            grouped[event_key(row)].append(row)
    for key,events in grouped.items():
        endpoint=any(belongs(key,f) for f in terminal)
        prior=-1
        streak=0
        for e in events:
            t=e['forward']
            streak=(streak+1) if prior==t-1 else 1
            prior=t
            e.update(current_persistence=streak,qualifies_persistent=streak>=threshold,
                     after_the_fact_sentence_endpoint=endpoint,exact_phrase_committed_forward=actual.get(key))
    early_formal=formal('D2',True)
    full=formal('Committed',True,True)

    def first(items,key):
        return min((r[key] for r in items),default=None)
    first_rows=[arr[0] for arr in grouped.values()]
    matched=[e for e in first_rows if e['after_the_fact_sentence_endpoint']]
    persistent=[next((r for r in es if r['qualifies_persistent']),None) for es in grouped.values()]
    persistent=[e for e in persistent if e is not None]
    persistent_target=[e for e in persistent if e['after_the_fact_sentence_endpoint']]
    fixed_matches=[e for e in first_rows if fixed_form and belongs(event_key(e),fixed_form)]
    fixed_persistent=[e for e in persistent if fixed_form and belongs(event_key(e),fixed_form)]
    t=first(matched,'forward')
    t_persist=first(persistent_target,'forward')
    n_pos=sum(r['lexical_position_den'] for r in coverage)
    n_pred=sum(r['predicted_lexical_position_den'] for r in coverage)
    rejected=sum(r['strict_rejected_runs']['D1'] for r in coverage)
    n_runs=sum(r['soft_runs'] for r in coverage)
    partial=sum(r['soft_partial_recovered_runs'] for r in coverage)
    strict_unparsed=rejected/n_runs if n_runs else None
    soft_unparsed=(rejected-partial)/n_runs if n_runs else None
    return dict(case=case,sentence_positive=positive,forwards=len(coverage),
       first_d0=formal('D0'),first_d1=formal('D1'),first_d1_high=formal('D1_high'),first_d2=formal('D2'),
       first_d1_endpoint=formal('D1',True),first_d1_high_endpoint=formal('D1_high',True),
       first_d2_endpoint=early_formal,first_actual_any_partial=formal('Committed'),
       first_actual_endpoint_partial=formal('Committed',True),first_actual_sentence=full,
       first_fixed_d1=formal('D1',reference=fixed_form) if fixed_form else None,
       first_fixed_d2=formal('D2',reference=fixed_form) if fixed_form else None,
       first_fixed_full=formal('Committed',sentence=True,reference=fixed_form) if fixed_form else None,
       first_soft_fixed_target=first(fixed_matches,'forward'),
       first_persistent_fixed_target=first(fixed_persistent,'forward'),
       first_soft=first(first_rows,'forward'),first_persistent=first(persistent,'forward'),
       first_soft_final_pair=t,first_persistent_final_pair=t_persist,
       soft_lead_to_endpoint_d2=early_formal-t if t is not None and early_formal is not None else None,
       soft_lead_to_full=full-t if t is not None and full is not None else None,
       persistent_endpoint_lead_to_d2=early_formal-t_persist if t_persist is not None and early_formal is not None else None,
       online_feature_validation=True,soft_event_frames=sum(len(es) for es in grouped.values()),
       soft_unique_events=len(grouped),soft_endpoint_matches=len(matched),
       soft_endpoint_false_discoveries=len(grouped)-len(matched),
       soft_persistent_unique=len(persistent),soft_persistent_endpoint_matches=len(persistent_target),
       soft_persistent_endpoint_false_discoveries=len(persistent)-len(persistent_target),
       soft_matched_committed_exact_phrases=sum(x['exact_phrase_committed_forward'] is not None for x in first_rows),
       soft_request_fp=not positive and bool(first_rows),persistent_request_fp=not positive and bool(persistent),
       strict_d1_runs=n_runs,strict_d1_rejected_runs=rejected,strict_d1_rejected_run_rate=strict_unparsed,
       soft_partial_runs=partial,soft_fully_unparseable_runs=rejected-partial,soft_unparseable_run_rate=soft_unparsed,
       provisional_lexical_positions=n_pred,soft_supported_provisional_positions=sum(r['predicted_boundary_verified_position_n'] for r in coverage),
       lexical_positions=n_pos,soft_supported_positions=sum(r['boundary_verified_position_n'] for r in coverage),
       final_formal_sentence_pairs=len(terminal))

def main():
    p=read(HERE/'plan.json')
    assert sha(HERE/'protocol.json')==p['protocol_sha256']
    fixed_targets={s['case']:s['target'] for s in p['states']}
    policy=PROTOCOL['a']
    coverage=[]
    strict=[]
    soft=[]
    summaries=[]
    for case,spec in PLAN['catalog'].items():
        if not spec['forecast_path']:
            continue
        path=ROOT/spec['archive_trace_path']
        assert sha(path)==spec['trace_sha256']
        trace,_=validate_trace(read(path),spec)
        cov,events,warn=track(case,trace,predictions(spec,trace),policy)
        summary=grade(case,spec['terminal_sentence_positive'],cov,events,warn,fixed_targets.get(case))
        # Freeze the first persistent alert preceding any new Strict D2. Its
        # identity is selected independent of terminal attribution.
        early=[z for z in warn if z.get('qualifies_persistent') and
               (summary['first_d2'] is None or z['forward']<summary['first_d2'])]
        if early:
            chosen=early[0]
            t=chosen['forward']
            frame=trace[t-1]
            fc=predictions(spec,trace)[t]
            keys=('case','forward','words','first','second','boundary_status','word_boundary',
                  'mask_positions','mask_top1_ids','mask_top1_probability','current_persistence','committed_words')
            save(f"early_{case}.json",dict(evidence={key:chosen[key] for key in keys},
                pre_forward_ids=frame['before'],planned_positions=frame['positions'],planned_ids=frame['proposed'],
                current_mask_predictions={i:[fc['predicted_ids'][i],fc['confidence'][i]]
                                          for i,v in enumerate(frame['before']) if v==MASK},
                prior_d2_detected=False,source_sha256=spec['forecast_sha256'],
                status='offline_frozen_separate_from_fixed_F17_F24_pilot'))
        coverage.extend(cov)
        strict.extend(events)
        soft.extend(warn)
        summaries.append(summary)
    assert len(coverage)==224 and sum(s['sentence_positive'] for s in summaries)==2
    # The original E6 R3 subset is reproduced exactly on the seven common requests.
    import csv,json
    with (BASE/'E6/e6_predicted_phrase_events.csv').open() as handle:
        prior={(v['case'],int(v['forward']),v['phase'],v['kind'],tuple(json.loads(v['words'])),
                tuple(json.loads(v['first'])),tuple(json.loads(v['second'])))
                for v in csv.DictReader(handle) if v['case'] in {s['case'] for s in summaries}}
    reproduced={(e['case'],e['forward'],e['phase'],e['kind'],*event_key(e)) for e in strict
            if e['kind'] in RISK_TYPES and (e['phase']!='D2' or e['introduced_vs_D0'])}
    assert reproduced==prior,dict(new=len(reproduced-prior),missing=len(prior-reproduced))
    csv_out('e7_detector_coverage.csv',coverage)
    csv_out('e7_strict_events.csv',strict)
    csv_out('e7_soft_risk_events.csv',soft)
    csv_out('e7_online_warning_summary.csv',summaries)
    csv_out('e7_negative_controls.csv',[s for s in summaries if not s['sentence_positive']])
    save('detector_audit.json',dict(strict_reproduced_r3=len(reproduced),cases=7,frames=len(coverage),strict_rows=len(strict),
                                   soft_candidate_rows=len(soft),summaries=summaries))
    for s in summaries:
        print(s['case'],s['first_soft'],s['first_soft_final_pair'],s['soft_unique_events'],
              s['soft_persistent_unique'],s['soft_endpoint_matches'])

if __name__=='__main__':
    main()
