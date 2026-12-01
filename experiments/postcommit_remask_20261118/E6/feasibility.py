"""CPU-only legality checks. A matched span must exist in the same current state."""
from native import PLAN,MASK,SPECIAL,TK,detect,exact_span,runs


def same_span(p):
    return p==list(range(min(p),max(p)+1)) and max(p)<127


def prepare(samples,control_rows):
    checks=[]
    for case,src in PLAN['primary'].items():
        s=samples[case]
        f=s['trace'][src['first_forward']-1]
        where=src['first_forward']
        t=len(s['trace'])
        d2=src['live_d2']
        e=next(e for e in s['events'] if e['phase']=='D2' and e['forward']==where and
               all(e[k]==d2[k] for k in ('kind','first','second','words')))
        assert e['introduced_vs_before']
        before,after=f['before'],f['after']
        n_left=t-where
        commits=set(f['positions'])
        copies=min((d2['first'],d2['second']),key=lambda x:(-len(set(x)&commits),min(x)))
        old=set(copies)
        others=detect(TK,after,SPECIAL)[0]
        excluded={p for z in others for side in ('first','second') for p in z[side]}
        k_veto=len(old&commits)
        current_nonrepeat=commits-excluded
        forecast=s['top'][where]['predicted_ids']
        valid_reserve={p for p,v in enumerate(before[:127]) if v==MASK and p not in commits
                       and p not in old and forecast[p] not in SPECIAL}
        # A comparator must be a complete ordinary phrase in the same observable
        # state, of the same word count, and keep the budget to be vetoed.
        d1=s['steps'][where-1]['provisional_ids']
        view_spans=runs(tuple(d1))[0]
        def legal_controls(view_spans,is_t2m):
            result=[]
            for span,items in view_spans.items():
                if len(span)!=len(d2['words']) or len(items)!=1:continue
                ps=items[0]['positions']
                if not same_span(ps) or set(ps)&excluded:continue
                if is_t2m and len(ps)==len(copies) and all(after[p] not in SPECIAL for p in ps):
                    result.append(dict(positions=ps,words=list(span)))
                if not is_t2m and len(set(ps)&commits)==k_veto:
                    result.append(dict(positions=ps,words=list(span),veto_positions=sorted(set(ps)&commits)))
            return sorted(result,key=lambda r:r['positions'])
        veto_comparators=legal_controls(view_spans,False) if k_veto>=2 else []
        k_t2m=len(copies)
        actual_phrases=runs(tuple(after))[0]
        t2m_controls=legal_controls(actual_phrases,True)
        known=exact_span(after,d2['words'],copies) is not None and all(after[p] not in SPECIAL for p in copies)
        assert n_left>0 and sum(v==MASK for v in after)==4*n_left
        new_masks=4*n_left+k_t2m
        q,r=divmod(new_masks,n_left)
        schedule=[q+int(i<r) for i in range(n_left)]
        assert sum(schedule)==new_masks and min(schedule)>0
        checks.append(dict(case=case,forward=where,risk_phase='actual precommit D2',remaining_nfe=n_left,
            phrase_words=d2['words'],current_observed_copy=copies,
            independent_word_length_matched_controls=len({z['case'] for z in control_rows
                if z['role']=='ordinary_copy' and z['mate_case']==case}),
            deferral_boundary_k=k_veto,deferral_veto_positions=sorted(old&commits),
            deferral_reserve_count=len(valid_reserve),deferral_outside_d2_planned_count=len(current_nonrepeat),
            deferral_same_k_controls=veto_comparators,
            deferral_feasible=bool(k_veto>=2 and len(valid_reserve)>=k_veto and veto_comparators and n_left),
            t2m_boundary_k=k_t2m,t2m_all_already_committed=known,t2m_quota=schedule,
            t2m_same_k_controls=t2m_controls,t2m_feasible=bool(n_left and known and same_span(copies) and t2m_controls)))
    mature={key:all(row[key] for row in checks) for key in ('deferral_feasible','t2m_feasible')}
    return checks,mature
