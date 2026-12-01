"""Verify the numerical gates, retime commitment traces, and compare the outputs."""
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean
from freeze_e9 import BASE,HERE,read,save,csv_out,sha
from analyze_a import trace_rows, lexical_observation
from analyze_length import lexical_metrics, TK,EOS,MASK
ARMS=['native_8_8','conservative_first_4_12','aggressive_first_12_4']

def valid_branch(x,branch,prefix,f):
    t=branch['trace']
    assert t and t[0]['before']==prefix[-1]['after']
    if branch['status']!='MEASURED':
        assert t[-1].get('ineligible')
        return
    assert branch['logical_generation_nfe']==32 and len(t)+len(prefix)==32
    left=[8,8] if branch['arm']==ARMS[0] else [4,12] if branch['arm']==ARMS[1] else [12,4]
    assert [r['quota'] for r in t]==left+[8]*(len(t)-2)
    assert t[1]['after'].count(MASK)==t[0]['before'].count(MASK)-16
    prior=t[0]['before']
    for n,row in enumerate(t,f):
        assert row['forward']==n and row['before']==prior
        after=prior.copy()
        assert len(row['positions'])==len(set(row['positions']))==row['quota']
        for k,val in zip(row['positions'],row['proposed'],strict=True):
            assert after[k]==MASK and k<255 and val not in (MASK,EOS)
            after[k]=val
        assert row['after']==after
        prior=after
    assert prior==branch['raw_ids'] and prior[-1]==EOS and EOS not in prior[:-1] and MASK not in prior
    assert branch['ids']==prior[:-1]

def review_index(name):
    dest=HERE/name
    out={}
    if dest.exists():
        with dest.open() as f:
            for r in csv.DictReader(f,delimiter='\t'):
                k=(r['case'],r['arm'])
                assert k not in out and None not in r and all(x is not None for x in r.values()),k
                assert set(r['facts'])<=set('ABCDE')
                out[k]=r
    return out

def a_and_b(full):
    p=read(HERE/'plan.json')
    A={read(f)['audit']['case']:read(f)['audit'] for f in HERE.glob('AB*/run/*_A.json')}
    B={read(f)['case']:read(f) for f in HERE.glob('AB*/run/*_B.json')}
    if full:assert len(A)==len(p['selected'])
    eq=[]
    for case,a in A.items():
        d=a['native_fields']
        eq.append(dict(case=case,passed=a['passed'],full_generation_vocab_max_abs=a['generation_logits_max_abs'],
            tensor_shape=d['32']['raw_logit_shape'],raw_dtype=d['32']['raw_logit_dtype'],
            raw_logits_sha256_s32=d['32']['raw_logit_sha256'],raw_logits_sha256_s64=d['64']['raw_logit_sha256'],
            probability_dtype='FP64 native filtered softmax',probs_sha256_s32=d['32']['all_probabilities_sha256'],
            probs_sha256_s64=d['64']['all_probabilities_sha256'],
            eos_candidate_positions=[i for i,v in enumerate(d['32']['top1']) if v==EOS],
            attention_mask=d['32']['attention'][0]['mask'],position_ids_sha256=d['32']['position_ids_sha256'],
            pos_range=[d['32']['first_position_id'],d['32']['last_position_id']],
            commit_plan_s32=d['32']['planned_positions'],commit_plan_s64=d['64']['planned_positions'],
            fields=a['equal_fields'],archive_audits=a['archive_audits']))
    csv_out('e9_first_forward_equivalence.csv',eq)
    save('e9_native_trajectory_validation.json',dict(results=eq,prior_archive_rows=48,
        source_manifest_sha256=p['prior_manifest_sha256'],whole_trajectory_replay_cases=[s['case'] for s in p['selected'] if s['case_study']],
        fixed_state_gates={c:dict(validated=x['validated'],timeline=x['after_native_archive_audit']) for c,x in B.items()}))
    if full:
        assert all(x['passed'] for x in eq)
    hist={s['case']:s for s in p['selected']}
    reviews=review_index('b_quality.tsv')
    old_review={(x['case'],x['config']):x for x in read(BASE/'E8/review_stats.json')['rows']}
    per=[]
    detail=[]
    for c,x in sorted(B.items()):
        s=hist[c]
        f=x['f']
        arc=s['baseline']['32']
        prefix=arc['trace'][:f-1]
        b=x['branches']
        assert not x['validated'] or len(b)==3
        for v in b:valid_branch(s,v,prefix,f)
        native=b[0]
        ng=native['trace'][0]
        for arm in b:
            v=arm['arm']
            if arm['status']!='MEASURED' or not x['validated']:
                detail.append(dict(case=c,status='NOT_COMPARABLE',arm=arm,validation=x['validated']))
                per.append(dict(case=c,arm=v,status='NOT_COMPARABLE',validation=x['validated']))
                continue
            t=arm['trace']
            assert t[0]['masked_top1_ids']==ng['masked_top1_ids'] and t[0]['masked_top1_probs']==ng['masked_top1_probs']
            changed_first=sorted(set(t[0]['positions'])^set(ng['positions']))
            same_progress_diffs=sum(a!=b for a,b in zip(t[1]['after'],native['trace'][1]['after'],strict=True))
            next_mask_forecast_common=len(set(t[1]['predicted_positions'])&set(native['trace'][1]['predicted_positions']))
            q0=dict(zip(t[1]['predicted_positions'],t[1]['masked_top1_ids'],strict=True))
            q1=dict(zip(native['trace'][1]['predicted_positions'],native['trace'][1]['masked_top1_ids'],strict=True))
            next_mask_forecast_diff=sum(q0[p]!=q1[p] for p in q0.keys()&q1.keys())
            final_text=TK.decode(arm['ids'],skip_special_tokens=True)
            m=lexical_metrics(arm['ids'],final_text)
            ticks=trace_rows(c,32,prefix+t,arm['raw_ids'],{z['forward']:z for z in t},source=v)[0]
            k={t['forward']:t for t in ticks}
            n=old_review[c,'L256_S32']
            y=reviews.get((c,v))
            if arm['ids']==arc['ids']:
                q=dict(anchor_mask=n['anchor_mask'],fact_coverage=n['num_supported_anchors'],syntax='unchanged_from_E8',
                       conflicting_claims=n['conflicting_claims'],information_change='identical IDs',review_source='E8 exact identical IDs')
            elif y:
                q=dict(anchor_mask=y['facts'],fact_coverage=len(y['facts']),syntax=y['syntax'],
                       conflicting_claims=y['conflict'],information_change=y['information'],review_source='E9 assistant reading exact image and output')
            else:
                q=dict(fact_coverage=None,review_source='PENDING_VISUAL_REVIEW')
            r=dict(case=c,arm=v,S=32,status=arm['status'],stratum=s['quota_stratum'],trigger=f,validation=True,
                commit_number=[t[0]['quota'],t[1]['quota']],same_initial_logits_hash=x['shared_vocab_logits_sha256'],
                first_changed_plan_positions=changed_first,first_mask_count=t[0]['after'].count(MASK),
                first_new_R1=k[f]['new_content_R1'],first_new_R2=k[f]['new_content_R2'],
                first_new_R3=k[f]['new_complete_sentence_pairs'],
                first_co_commit_adjacencies=k[f]['adjacent_co_commit_pairs'],second_new_R1=k[f+1]['new_content_R1'],
                second_mask_count=t[1]['after'].count(MASK),second_state_token_differences=same_progress_diffs,
                second_forecast_common=next_mask_forecast_common,second_forecast_top1_differences=next_mask_forecast_diff,
                final_id_differences=sum(a!=b for a,b in zip(arc['ids'],arm['ids'],strict=True)),
                effective_length=len(arm['ids']),eos=arm['raw_ids'].index(EOS),final_mask_count=arm['raw_ids'].count(MASK),
                nfe=32,observed_additional_gpu_calls=arm['real_remaining_forwards_not_counting_shared'],
                shared_forward_seconds=x['shared_forward_seconds'],seconds=arm['time_seconds_excludes_shared_first'],**m,**q)
            per.append(r)
            detail.append(dict(case=c,metrics=r,arm=arm,final_text=final_text,first_shared_forward=f,
                observed_repetition_by_forward=[{key:row[key] for key in (
                  'forward','new_events','new_partial_signatures','adjacent_co_commit_pairs','commit_confidence_values','remaining_mask_ratio')} for row in ticks]))
    csv_out('e9_quota_results.csv',per)
    (HERE/'e9_quota_counterfactual.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False,allow_nan=False)+'\n' for x in detail))
    save('quota_summary.json',dict(rows=per,gate_results={key:x['validated'] for key,x in B.items()}))
    print('A',len(A),'B',len(B),Counter((x['arm'],x['status']) for x in per))

def stage_c(full):
    plan=read(HERE/'plan.json')
    group={x['case']:x for x in plan['panel']}
    rows=[]
    notes=review_index('c_quality.tsv')
    branch_data=[]
    for pt in sorted(HERE.glob('C*/run/*_C.json')):
        b=read(pt)
        r=group[b['case']]
        assert b['image_id']==r['image_id'] and b['geometry']['image_sha256']==r['image_sha256']
        assert b['L']==b['B']==256 and b['S']==48 and 0<b['nfe']<=48 and len(b['trace'])==b['nfe']
        assert MASK not in b['ids'] and TK.decode(b['ids'],skip_special_tokens=True)==b['text']
        raw=b['raw_ids']
        assert raw==(b['trace'][-1]['after'])
        eos=raw.index(EOS) if EOS in raw else None
        assert raw[:eos]==b['ids']
        old=[MASK]*256
        actual=[]
        eos_origin=[]
        for f in b['trace']:
            assert f['before']==old
            new=old.copy()
            for p,y in zip(f['positions'],f['proposed'],strict=True):
                new[p]=y
                if old[p]==MASK and y==EOS:eos_origin.append([f['forward'],p])
            assert new==f['after']
            actual.append(sum(old[p]==MASK and new[p]!=MASK for p in f['positions']))
            old=new
        assert old==raw
        c=lexical_metrics(b['ids'],b['text'])
        q=notes.get((b['case'],'S48'))
        meta=dict(status='MEASURED',case=b['case'],S=48,nfe=b['nfe'],effective_length=len(b['ids']),
            eos_position=eos,eos_commits=eos_origin,raw_mask_count=raw.count(MASK),
            per_step_actual_commits=actual,raw_id_sha256=__import__('hashlib').sha256(json.dumps(raw).encode()).hexdigest(),
            seconds=b['seconds'],**c,review_status='reviewed' if q else 'pending',
            fact_coverage=len(q['facts']) if q else None,anchor_mask=q['facts'] if q else None,
            syntax=q['syntax'] if q else None,conflicting_claims=q['conflict'] if q else None,information_change=q['information'] if q else None)
        rows.append(meta)
        branch_data.append(dict(summary=meta,output=b))
    if not rows:
        csv_out('e9_s48_results.csv',[dict(status='NOT_RUN_user_paused')])
    else:csv_out('e9_s48_results.csv',rows)
    if full:assert len(rows)==len({r['case'] for r in rows})==24
    if rows:
        (HERE/'e9_s48_generation.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False,allow_nan=False)+'\n' for x in branch_data))
    save('s48_summary.json',dict(rows=rows))
    print('C',len(rows))

if __name__=='__main__':
    import sys
    a_and_b('--ab-complete' in sys.argv)
    stage_c('--c-complete' in sys.argv)
