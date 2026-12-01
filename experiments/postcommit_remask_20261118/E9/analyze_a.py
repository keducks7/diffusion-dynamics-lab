"""Analyze original and forecast-visible repetition at each actual commitment."""
from collections import Counter,defaultdict
from functools import lru_cache
from itertools import combinations
from statistics import mean,median
import re
import sys
from pathlib import Path

from freeze_e9 import BASE,HERE,read,save,csv_out
sys.path.insert(0,str(BASE/'E7'))
from soft import word_groups, parsed
from analyze_length import strict_content, lexical_metrics, TK, SPECIAL, MASK, EOS, e1
from audit_trajectory import SENTENCE_DELIMITER, committed_runs

@lru_cache(maxsize=4096)
def lexical_observation(ids):
    """Conservative online local boundaries. No terminal text is backfilled."""
    events=set()
    words=set()
    p4=defaultdict(set)
    sentence=defaultdict(list)
    bad=0
    for lo,hi,terminal in committed_runs(ids,SPECIAL):
        raw=tuple(ids[lo:hi])
        txt,aligned,offset=parsed(raw)
        groups=[]
        if aligned:
            groups.extend(word_groups(ids,lo,hi,terminal,True))
        else:
            bad+=1
            for p in range(lo,hi):
                for q in range(p+1,min(hi,p+12)+1):
                    groups.extend(word_groups(ids,p,q,terminal and q==hi,False))
        def coords(ss):
            return tuple(sorted({p for _,positions,*_ in ss for p in positions}))
        for group in groups:
            terms=[w[0] for w in group]
            words.update((w[0],w[1]) for w in group)
            for k in range(1,min(16,len(group)//2)+1):
                for i in range(len(group)-2*k+1):
                    a=terms[i:i+k]
                    if (k==1 or len(set(a))>1) and a==terms[i+k:i+2*k]:
                        left,right=coords(group[i:i+k]),coords(group[i+k:i+2*k])
                        if left[-1]<right[0]:
                            events.add((f'R{k if k==1 else 2}',tuple(a),left,right))
            for i in range(len(group)-3):
                a=tuple(terms[i:i+4])
                span=coords(group[i:i+4])
                p4[a].add(span)
        if aligned:
            for m in e1.SENTENCE.finditer(txt):
                start=(m.start()>0 and SENTENCE_DELIMITER.match(txt[m.start()-1])) or (m.start()==lo==0)
                mark=e1.TERMINAL.match(txt,m.end())
                w=tuple(w.casefold() for w in re.findall(e1.WORD,m.group()))
                if not start or not mark or len(w)<4 or (len(mark.group())>=3 and set(mark.group())=={'.'}):
                    continue
                left=m.start()+len(m.group())-len(m.group().lstrip())
                span=tuple(lo+k for k,(a,b) in enumerate(offset) if b>a and a<mark.end() and b>left)
                if span:sentence[w].append(span)
    for w,positions in sentence.items():
        for a,b in combinations(positions,2):
            if a[-1]<b[0]:events.add(('Sentence_R3',w,a,b))
    partial={w for w,v in p4.items() if len(v)>1 and min(a[-1] for a in v)<max(a[0] for a in v)}
    anchors={w:sorted(v) for w,v in p4.items() if w in partial}
    # Coverage uses occurrences, not distinct lexical types.
    used={i for a in events if a[0] in ('R1','R2') for v in a[2:] for i in v}
    covered=sum(bool(set(p)&used) for _,p in words)
    return events,anchors,bad,covered,len(words),sum(map(len,sentence.values()))

def plain_rows(ids):
    end=ids.index(EOS) if EOS in ids else len(ids)
    ds=[]
    for lo,hi,_ in committed_runs(ids,SPECIAL):
        ds.append(dict(lo=lo,hi=hi,text=TK.decode(list(ids[lo:hi]),skip_special_tokens=False)))
    return ds,end

def compact(events):
    return [dict(kind=k,words=w,first=list(a),later=list(b)) for k,w,a,b in sorted(events)]

def trace_rows(case,S,trace,final,forecasts=None,source='E8_archive'):
    ticks=[]
    alert=[]
    events=set()
    prev_partial=set()
    times={}
    pivot={}
    first={}
    committed={}
    probs={}
    final_events,_,_,_,_,_=lexical_observation(tuple(final))
    for f in trace:
        if 'after' not in f:
            break
        t=f['forward']
        step_slots=[p for p in f['positions'] if f['before'][p]==MASK and f['after'][p]!=MASK]
        for p,c in zip(f['positions'],f['commit_confidence'],strict=True):
            if p in step_slots:
                assert p not in committed
                committed[p]=t
                probs[p]=c if c is None or c>=0 else None
        aft=f['after']
        obs,partial,bad,ncov,nwords,nsentence=lexical_observation(tuple(aft))
        new=obs-events
        added_partial=set(partial)-prev_partial
        for key in added_partial:
            first.setdefault('Partial_R3',t)
            pivot.setdefault('Partial_R3',len(committed))
        r3link=[]
        for kind,w,u,v in sorted(new):
            first.setdefault(kind,t)
            pivot.setdefault(kind,len(committed))
            ua,va=max(committed[p] for p in u),max(committed[p] for p in v)
            if kind=='Sentence_R3':
                contained=[step for phrase,step in times.items() if any(
                    a[0]>=u[0] and a[-1]<=u[-1] and b[0]>=v[0] and b[-1]<=v[-1]
                    for a,b in combinations(phrase[1],2))]
                r3link.append(dict(words=w,earliest_nested_partial=min(contained,default=None)))
            alert.append(dict(case=case,S=S,source=source,kind=kind,forward=t,committed_progress=len(committed),
                words=w,first=u,later=v,first_complete_forward=ua,later_complete_forward=va,same_word_completion_forward=ua==va,
                wholly_written_same_forward=len({committed[p] for p in u+v})==1,
                first_commit_confidence=[probs[p] for p in u],later_commit_confidence=[probs[p] for p in v],
                explicit_new_commit_tokens=sorted(set(step_slots)&set(u+v)),persists_terminal=(kind,w,u,v) in final_events))
        for key in added_partial:
            times.setdefault((key,tuple(partial[key])),t)
        forecast=(forecasts or {}).get(t)
        pv=pred_r3=entropy=None
        if forecast:
            entropy=mean(forecast['masked_entropy_nats'])
            z=f['before'].copy()
            assert all(z[p]==MASK for p in forecast['predicted_positions'])
            for p,val in zip(forecast['predicted_positions'],forecast['masked_top1_ids'],strict=True):
                if val not in SPECIAL:z[p]=val
            n,_,_=strict_content(tuple(z))
            pv=n
            # Full strict observed token mapping for sentence candidate occurrences.
            pred_r3=strict_content(tuple(z))[2] is not None
            if pv: first.setdefault('forecast_Partial_R3',t)
            if pred_r3:first.setdefault('forecast_Sentence_R3',t)
        assigned=set(step_slots)
        adjacent=sum((p+1) in assigned for p in assigned)
        possible=max(0,len(assigned)-1)
        chunks,end=plain_rows(aft)
        ticks.append(dict(case=case,S=S,source=source,forward=t,committed=len(committed),
            progress=len(committed)/256,remaining_masks=aft.count(MASK),remaining_mask_ratio=aft.count(MASK)/256,
            visible_token_count=sum(v not in SPECIAL for v in aft[:end]),current_first_eos=end if end<256 else None,
            current_lexical_words=nwords,validation_failed_runs=bad,detected_word_coverage=ncov/nwords if nwords else None,
            actual_commit_count=len(assigned),step_positions=sorted(assigned),adjacent_co_commit_pairs=adjacent,
            possible_adjacent_pairs=possible,adjacency_fraction=adjacent/possible if possible else None,
            commit_confidence_mean=mean(c for c in f['commit_confidence'] if c is not None) if any(c is not None for c in f['commit_confidence']) else None,
            commit_confidence_values=f['commit_confidence'],new_content_R1=sum(a[0]=='R1' for a in new),
            new_content_R2=sum(a[0]=='R2' for a in new),new_partial_signatures=len(added_partial),
            new_complete_sentence_pairs=sum(a[0]=='Sentence_R3' for a in new),
            existing_complete_sentence_pairs=sum(a[0]=='Sentence_R3' for a in obs),complete_sentence_count=nsentence,
            new_events=compact(new),new_repeat_positions=sorted({p for a in new for v in a[2:] for p in v}),
            first_partial_to_full_links=r3link,masked_forecast_entropy=entropy,predicted_partial_signatures=pv,
            predicted_sentence_present=pred_r3,current_visible_chunks=chunks,
            full_prediction_source='exact_native_replay' if forecast else None))
        events=obs
        prev_partial=set(partial)
    return ticks,alert,first,pivot

def main(full=False):
    plan=read(HERE/'plan.json')
    arch=read(HERE/'archived_traces.json')
    old=read(BASE/'E8/length_stats.json')
    oldrows={(r['case'],r['config']):r for r in old['tables']}
    replay={}
    full_results=list(HERE.glob('AB*/run/*_A.json')) if full else []
    if full:
        assert len(full_results)==len(plan['selected'])
    for p in full_results:
        r=read(p)
        if r['audit']['passed']:
            for S,ss in r['native_replay'].items():
                replay[r['audit']['case'],int(S)]={f['forward']:f for f in ss}
    ticks=[]
    alerts=[]
    rows=[]
    progress=[]
    for p in plan['panel']:
        case=p['case']
        for S in (32,64):
            a=arch[case][str(S)]
            t,events,first,pivot=trace_rows(case,S,a['trace'],a['raw_ids'],replay.get((case,S)))
            end=oldrows[case,f'L256_S{S}']
            r1=[e for e in events if e['kind']=='R1' and e['persists_terminal']]
            r3=[e for e in events if e['kind']=='Sentence_R3' and e['persists_terminal']]
            same=sum(e['same_word_completion_forward'] for e in r1)
            rawsame=sum(e['wholly_written_same_forward'] for e in r1)
            adj=sum(r['adjacent_co_commit_pairs'] for r in t)
            denom_adj=sum(r['possible_adjacent_pairs'] for r in t)
            first_eos=next((r for r in t if r['current_first_eos'] is not None),{})
            n=r1[0]['forward'] if r1 else None
            initial=[x for x in r1 if x['forward']==n]
            rows.append(dict(case=case,S=S,nfe=a['actual_nfe'],original_content_r1=end['content_r1'],
                original_r1r2_coverage=end['repeat_word_fraction_r1r2'],original_sentence_pairs=end['sentence_pairs'],
                effective_length=end['effective_tokens'],first_eos_forward=first_eos.get('forward'),
                first_eos_pos=first_eos.get('current_first_eos'),
                output_eos=end['eos'],raw_residual_mask=a['raw_ids'].count(MASK),
                first_events=first,first_event_progress=pivot,terminal_r1_pairs=len(r1),
                terminal_r1_both_words_completed_same_forward=same,terminal_r1_all_tokens_same_forward=rawsame,
                earliest_persistent_r1_same_completion=sum(e['same_word_completion_forward'] for e in initial),
                earliest_persistent_r1_pair_count=len(initial),
                terminal_mapped_sentence_pairs=len({(e['first'],e['later']) for e in r3}),
                raw_cowritten_adjacencies=adj,raw_adjacent_denominator=denom_adj,
                mean_r1_pair_completion_gap=mean(abs(e['first_complete_forward']-e['later_complete_forward']) for e in r1) if r1 else None))
            ticks.extend(t)
            alerts.extend(events)
        q={S:{t['committed']:t for t in ticks if t['case']==case and t['S']==S} for S in (32,64)}
        for n in sorted(q[32].keys()&q[64].keys()):
            a,b=q[32][n],q[64][n]
            if n%32 and n!=256:continue
            progress.append(dict(case=case,committed=n,progress=n/256,forward32=a['forward'],forward64=b['forward'],
                visible32=a['visible_token_count'],visible64=b['visible_token_count'],
                r1r2_coverage32=a['detected_word_coverage'],r1r2_coverage64=b['detected_word_coverage'],
                complete_sentences32=a['complete_sentence_count'],complete_sentences64=b['complete_sentence_count'],
                sentence_pairs32=a['existing_complete_sentence_pairs'],sentence_pairs64=b['existing_complete_sentence_pairs'],
                scope='matched actual committed count in two different states'))
    csv_out('e9_commitment_timeline.csv',ticks)
    csv_out('e9_repetition_onset.csv',alerts)
    csv_out('e9_repetition_mode_comparison.csv',rows)
    csv_out('e9_progress_pairs.csv',progress)
    def summarize(S):
        rr=[r for r in rows if r['S']==S]
        return dict(n=len(rr),onset_recovered_r1=sum('R1' in r['first_events'] for r in rr),
          onset_partial=sum('Partial_R3' in r['first_events'] for r in rr),
          temporal_r3=sum('Sentence_R3' in r['first_events'] for r in rr),archived_r3=sum(r['original_sentence_pairs']>0 for r in rr),
          raw_adj=sum(r['raw_cowritten_adjacencies'] for r in rr),raw_den=sum(r['raw_adjacent_denominator'] for r in rr),
          r1_same=sum(r['terminal_r1_both_words_completed_same_forward'] for r in rr),
          r1_den=sum(r['terminal_r1_pairs'] for r in rr),
          r1_wholly_same=sum(r['terminal_r1_all_tokens_same_forward'] for r in rr),
          r1_first_same=sum(r['earliest_persistent_r1_same_completion'] for r in rr),
          r1_first_den=sum(r['earliest_persistent_r1_pair_count'] for r in rr),
          r1_positive_majority_same=sum(r['terminal_r1_pairs']>0 and 2*r['terminal_r1_both_words_completed_same_forward']>r['terminal_r1_pairs'] for r in rr),
          r1_median_progress=median(r['first_event_progress']['R1'] for r in rr if 'R1' in r['first_event_progress']),
          macro_coverage=mean(r['original_r1r2_coverage'] for r in rr),
          early_eos=sum(r['effective_length']<255 for r in rr))
    result=dict(s32=summarize(32),s64=summarize(64),measured_full_forecast_conditions=len(replay))
    assert result['s32']['n']==result['s64']['n']==24
    save('analysis_a.json',dict(summary=result,requests=rows,progress=progress,alert_rows=len(alerts),frame_rows=len(ticks)))
    print(result)
if __name__=='__main__':
    main('--full' in sys.argv)
