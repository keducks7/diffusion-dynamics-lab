"""Read-only three-view replay, strict phrase boundaries and matched controls."""
from collections import Counter
from functools import lru_cache
from itertools import permutations
from pathlib import Path
from statistics import mean, median
import json
import math
import sys

from freeze import BASE, HERE, ROOT, e1, read, sha
sys.path[:0]=[str(BASE/'E5-A'),str(BASE/'e3')]
from prediction import detect, signature
from audit_trajectory import occurrences

MASK,EOS=e1.MASK,e1.EOS
PLAN=read(HERE/'plan.json')
TK=e1.Tokenizer.from_file(str(e1.TOKENIZER))
SPECIAL={i for i,z in TK.get_added_tokens_decoder().items() if z.special}|{MASK,EOS,126080,126081,126346,126347}
R3_KINDS={'Partial_R3','Sentence_R3'}


@lru_cache(maxsize=1800)
def repeat_scan(ids):
    es,bad=detect(TK,list(ids),SPECIAL)
    return tuple(e for e in es if e['kind'] in R3_KINDS),bad


@lru_cache(maxsize=110)
def runs(ids):
    return occurrences(TK,list(ids),SPECIAL)


def longest(series):
    longest=0
    run=0
    for yes in series:
        run=run+1 if yes else 0
        longest=max(longest,run)
    return longest


def exact_span(ids,words,coords,kind='Partial_R3'):
    phrases,sentences,_=runs(tuple(ids))
    source=phrases if kind=='Partial_R3' else sentences
    return next((x for x in source.get(tuple(words),[]) if x['positions']==coords),None)


def validate_trace(raw,spec):
    steps=raw['trace']
    assert raw['ids_equal'] and len(steps)==raw['nfe']==raw['nfe_reference']
    previous=[MASK]*128
    for n,f in enumerate(steps,1):
        assert f['forward']==n and f['before']==previous and f['block']==0
        out=previous.copy()
        for pos,token in zip(f['positions'],f['proposed'],strict=True):
            assert out[pos]==MASK
            out[pos]=token
        assert out==f['after']
        previous=out
    assert MASK not in previous
    stop=previous.index(EOS) if EOS in previous else len(previous)
    assert previous[:stop]==raw['metrics']['ids']
    return steps,previous


def predictions(spec,trace):
    path=spec['forecast_path']
    if not path:
        return {}
    p=BASE/path
    assert sha(p)==spec['forecast_sha256']
    o=read(p)
    assert o['native_replay_valid'] and o['final_ids_exact'] and o['nfe']==len(trace)==32
    steps={}
    for f,old in zip(o['steps'],trace,strict=True):
        t=f['step']
        assert t==old['forward'] and f['exact_archive_match'] and f['post_ids']==old['after']
        assert f['planned_commit_positions']==old['positions'] and f['planned_commit_ids']==old['proposed']
        assert len(f['predicted_ids'])==len(f['confidence'])==128
        assert all(f['predicted_ids'][j]==v for j,v in zip(old['positions'],old['proposed'],strict=True))
        assert all(isinstance(f['confidence'][p],(int,float)) and math.isfinite(f['confidence'][p]) and 0<=f['confidence'][p]<=1
                  for p,x in enumerate(old['before']) if x==MASK)
        steps[t]=f
    return steps


def projected(before,forecast,threshold=None):
    return [forecast['predicted_ids'][p] if x==MASK and forecast['predicted_ids'][p] not in SPECIAL and
            (threshold is None or forecast['confidence'][p]>=threshold) else x for p,x in enumerate(before)]


def matching_anchor(event,target):
    if not target:return False
    first=target['first_legal_positions']
    second=target['later_legal_positions']
    a,b=set(event['first']),set(event['second'])
    return bool(first and second and a<=set(first) and b<=set(second) and
                (event['kind']!='Sentence_R3' or event['words']==target['words']))


def final_target(ids,raw,case,fstates):
    if case in fstates:
        return fstates[case]['target']
    end=ids.index(EOS) if EOS in ids else len(ids)
    text=raw['metrics']['text']
    es=e1.spans(text)
    e1.map_events(es,e1.align(TK,text,ids[:end],True))
    return next((e for e in es if e['type']=='S' and e['mapped']),None)


def event_info(e,view,before,f,forecast):
    coords=set(e['first']+e['second'])
    predicted=sorted(p for p in coords if before[p]==MASK)
    probs=[forecast['confidence'][p] for p in predicted] if forecast else []
    a=exact_span(view,e['words'],e['first'],e['kind'])
    b=exact_span(view,e['words'],e['second'],e['kind'])
    def covered(span):
        return sum(all(before[p]==view[p] and before[p]!=MASK for p in w['positions']) for w in span['words'])
    assert a and b
    return dict(phase_tokenizer_roundtrip_valid=True,observed_word_boundaries=True,
        n_words=len(e['words']),before_words_first=covered(a),before_words_second=covered(b),
        before_coverage_first=covered(a)/len(e['words']),before_coverage_second=covered(b)/len(e['words']),
        predicted_mask_positions=predicted,predicted_mask_count=len(predicted),
        current_planned_positions=sorted(coords.intersection(f['positions'])),
        predicted_prob_min=min(probs) if probs else None,predicted_prob_mean=mean(probs) if probs else None)


def collect(fstates):
    samples={}
    all_steps=[]
    all_events=[]
    for case,spec in PLAN['catalog'].items():
        source=ROOT/spec['archive_trace_path']
        assert sha(source)==spec['trace_sha256']
        raw=read(source)
        trace,final=validate_trace(raw,spec)
        top=predictions(spec,trace)
        target=final_target(final,raw,case,fstates)
        final_es=repeat_scan(tuple(final))[0]
        final_keys={signature(e) for e in final_es}
        steps=[]
        events=[]
        persistence={}
        for f in trace:
            t=f['forward']
            before=f['before']
            fc=top.get(t)
            d0,bad0=repeat_scan(tuple(before))
            committed,bad2=repeat_scan(tuple(f['after']))
            existing={signature(e) for e in d0}
            d2=[e for e in committed if signature(e) not in existing]
            views={'D0':(before,d0,bad0),'D2':(f['after'],d2,bad2),'Committed':(f['after'],committed,bad2)}
            if fc:
                for name,cutoff in (('D1',None),('D1_high',.70)):
                    x=projected(before,fc,cutoff)
                    items,bad=repeat_scan(tuple(x))
                    views[name]=(x,items,bad)
            row=dict(case=case,condition=spec['condition'],image=spec['image'],forward=t,phase_coverage=list(views),
                     source_trace_sha256=spec['trace_sha256'],full_mask_prediction_source=spec['forecast_path'],
                     before_ids=before,masked_positions=[p for p,v in enumerate(before) if v==MASK],
                     current_mask_top1=[fc['predicted_ids'][p] if v==MASK else None for p,v in enumerate(before)] if fc else None,
                     current_mask_top1_probability=[fc['confidence'][p] if v==MASK else None for p,v in enumerate(before)] if fc else None,
                     provisional_ids=views['D1'][0] if fc else None,
                     after_ids=f['after'],commit_positions=f['positions'],commit_ids=f['proposed'],
                     commit_confidence=f['confidence'],before_eos=before.index(EOS) if EOS in before else None,
                     current_mask_top1_eos_positions=[p for p,v in enumerate(before) if v==MASK and fc['predicted_ids'][p]==EOS] if fc else None,
                     preview_eos=views['D1'][0].index(EOS) if fc and EOS in views['D1'][0] else None,
                     after_eos=f['after'].index(EOS) if EOS in f['after'] else None,
                     counts_by_phase={name:dict(Counter(e['kind'] for e in items)) for name,(_,items,_) in views.items()},
                     invalid_tokenizer_runs={name:bad for name,(_,_,bad) in views.items()},
                     available_target_anchor=target is not None)
            steps.append(row)
            for phase,(ids,items,bad) in views.items():
                for e in items:
                    key=(phase,signature(e))
                    prev,streak=persistence.get(key,(None,0))
                    duration=streak+1 if prev==t-1 else 1
                    persistence[key]=(t,duration)
                    rec=dict(case=case,condition=spec['condition'],phase=phase,forward=t,
                         remaining_native_steps=len(trace)-t,**e,
                         introduced_vs_before=signature(e) not in existing,
                         exact_final_event_offline=signature(e) in final_keys,
                         target_attributed_offline=matching_anchor(e,target) if target else None,
                         consecutive_exact_event_frames=duration,rejected_other_chunks=bad,
                         **event_info(e,ids,before,f,fc if phase in ('D1','D1_high') else None))
                    events.append(rec)
        samples[case]=dict(spec=spec,trace=trace,top=top,final=final,target=target,steps=steps,events=events,
                           original_text=raw['metrics']['text'])
        all_steps.extend(steps)
        all_events.extend(events)
    return samples,all_steps,all_events


def profile(sample,occ):
    pp=occ['positions']
    commits={p:f['forward'] for f in sample['trace'] for p in f['positions']}
    f=sample['top'][1]['confidence']
    return dict(n_words=len(occ['words']),n_tokens=len(pp),initial_top1_mean=mean(f[p] for p in pp),
                median_commit=median(commits[p] for p in pp),center=mean(pp))


def phrase_stats(sample,occ,key,kind):
    coords=occ['positions']
    terms=[w['word'] for w in occ['words']]
    ids=occ['reference_ids']
    continuous=[]
    observed=[]
    positions_map={pos:f['forward'] for f in sample['trace'] for pos in f['positions']}
    outcomes=[]
    for f in sample['trace']:
        t=f['forward']
        before=f['before']
        now=sample['top'][t]
        view=sample['steps'][t-1]['provisional_ids']
        available=exact_span(view,terms,coords) is not None
        still=[p for p in coords if before[p]==MASK]
        first_count=sum(all(before[p]==ids[p] and before[p]!=MASK for p in w['positions']) for w in occ['words'])
        after=f['after']
        after_count=sum(all(after[p]==ids[p] and after[p]!=MASK for p in w['positions']) for w in occ['words'])
        ref_count=sum(all(view[p]==ids[p] for p in w['positions']) for w in occ['words'])
        current_word_agreement=[w['word'] for w in occ['words'] if
            any(before[p]==MASK for p in w['positions']) and all(view[p]==ids[p] for p in w['positions'])]
        current_word_agreement_positions=[w['positions'] for w in occ['words'] if
            any(before[p]==MASK for p in w['positions']) and all(view[p]==ids[p] for p in w['positions'])]
        if available and still:
            observed.append(t)
        continuous.append(bool(available and still))
        if t>1:
            prev=sample['trace'][t-2]['before']
            previous=sample['top'][t-1]['predicted_ids']
            compare=[p for p in still if prev[p]==MASK]
            equal=sum(previous[p]==now['predicted_ids'][p] for p in compare)
        else:
            compare=[]
            equal=0
        outcomes.append(dict(record_type='phrase_forward',case=sample['spec']['case'],role=kind,selection_key=key,
            words=terms,positions=coords,forward=t,predicted_phrase_strict=available,
            predicted_phrase_uses_mask=bool(available and still),full_words_committed_before=first_count,
            full_words_committed_after=after_count,word_committed_fraction=first_count/len(terms),word_id_agreement_in_preview=ref_count,
            noncommitted_word_id_agreement=current_word_agreement,
            noncommitted_word_id_agreement_positions=current_word_agreement_positions,
            n_live_mask=len(still),top1_live_positions=still,top1_live_ids=[now['predicted_ids'][p] for p in still],
            top1_live_confidence=[now['confidence'][p] for p in still],
            current_adjacent_mask_position_den=len(compare),same_top1_in_consecutive_mask_positions=equal))
    token=[]
    for p in coords:
        commit=positions_map[p]
        run=0
        maximum=0
        prev=None
        series=range(1,commit+1)
        for t in series:
            val=sample['top'][t]['predicted_ids'][p]
            run=run+1 if val==prev else 1
            maximum=max(run,maximum)
            prev=val
        token.append(dict(record_type='token_series',case=sample['spec']['case'],role=kind,selection_key=key,
            position=p,word_labels=[w['word'] for w in occ['words'] if p in w['positions']],actual_commit_forward=commit,
            axis_forwards=list(series),top1_while_masked=[sample['top'][t]['predicted_ids'][p] for t in series],
            confidence_while_masked=[sample['top'][t]['confidence'][p] for t in series],
            longest_consecutive_same_top1=maximum,commit_id=ids[p],
            top1_matching_commit_frames=[t for t in series if sample['top'][t]['predicted_ids'][p]==ids[p]]))
    reaches=next((r['forward'] for r in outcomes if r['full_words_committed_after']==len(terms)),None)
    hit=sum(r['same_top1_in_consecutive_mask_positions'] for r in outcomes)
    total=sum(r['current_adjacent_mask_position_den'] for r in outcomes)
    info=dict(case=sample['spec']['case'],role=kind,selection_key=key,words=terms,positions=coords,
        **profile(sample,occ),first_strict_phrase_preview_with_mask=min(observed,default=None),full_word_commit_forward=reaches,
        first_to_full_commit_gap=(reaches-min(observed)) if reaches is not None and observed else None,
        longest_joint_phrase_runs_before_full_commit=longest(continuous),
        stable_top1_adjacent_count=hit,adjacent_masked_token_pair_den=total,
        stable_top1_adjacent_rate=hit/total if total else None,
        median_longest_token_top1_run=median(x['longest_consecutive_same_top1'] for x in token),
        joint_prediction_frames=len(observed))
    return info,outcomes+token


def controls(samples):
    motifs=[]
    for case,src in PLAN['primary'].items():
        sample=samples[case]
        event=src['live_d2']
        frame=sample['trace'][src['first_forward']-1]
        after=frame['after']
        for side in ('first','second'):
            found=exact_span(after,event['words'],event[side])
            assert found, (case,side)
            assert len(found['words'])==7
            motifs.append((case,side,dict(**found,reference_ids=after)))
    negatives=[case for case,s in samples.items() if not s['spec']['terminal_sentence_positive'] and s['top'] and
               s['spec']['condition']=='Vanilla_S32']
    assert len(negatives)>=len(motifs)
    options={}
    for case in negatives:
        s=samples[case]
        items,_,_=runs(tuple(s['final']))
        assert s['final'].index(EOS)==127
        selected=[dict(**x,reference_ids=s['final']) for words,occ in items.items() if len(words)==7 and len(occ)==1
                  for x in occ]
        assert selected
        options[case]=[(occ,profile(s,occ)) for occ in selected]
    ranked=[]
    for case,side,occ in motifs:
        f=profile(samples[case],occ)
        def distance(other):
            return (abs(other['initial_top1_mean']-f['initial_top1_mean'])+
             abs(other['median_commit']-f['median_commit'])/32+
             abs(other['center']-f['center'])/128+
             abs(other['n_tokens']-f['n_tokens'])/f['n_tokens'])
        ranked.append({candidate:min(((distance(pf),piece,pf) for piece,pf in options[candidate]),
                         key=lambda e:(e[0],e[1]['positions'])) for candidate in negatives})
    selected=min(permutations(negatives,len(motifs)),
                 key=lambda p:(sum(row[name][0] for row,name in zip(ranked,p,strict=True)),p))
    pair_rows=[]
    stability=[]
    profiles=[]
    for (case,side,occ),ranking,normal in zip(motifs,ranked,selected,strict=True):
        cost,norm,_=ranking[normal]
        key=case+':'+side
        a,x=phrase_stats(samples[case],occ,key,'repeat_copy')
        b,y=phrase_stats(samples[normal],norm,key,'ordinary_copy')
        profiles.extend([a,b])
        stability.extend(x+y)
        for current,other in ((a,b),(b,a)):
            pair_rows.append(dict(**current,mate_case=other['case'],mate_positions=other['positions'],match_cost=cost,
                same_word_length=True,token_length_abs_gap=abs(a['n_tokens']-b['n_tokens']),
                initial_top1_abs_gap=abs(a['initial_top1_mean']-b['initial_top1_mean']),
                median_commit_abs_gap=abs(a['median_commit']-b['median_commit']),
                center_abs_gap=abs(a['center']-b['center'])))
    return pair_rows,stability,profiles
