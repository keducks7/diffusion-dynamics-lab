"""Offline event detection from archived or live native-forward observable states."""
from collections import Counter
from itertools import combinations
import csv
import json
from pathlib import Path
import re
import sys

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path[:0]=[str(BASE/'e3'),str(BASE)]
from audit_trajectory import committed_runs,occurrences,read,sha
from e1 import TOKENIZER,MASK,EOS,WORD
from content_spans import lexical_spans
from tokenizers import Tokenizer


def detect(tk,ids,special):
    phrases,sentences,rejected=occurrences(tk,ids,special)
    result=[]
    for label,collection in [('Partial_R3',phrases),('Sentence_R3',sentences)]:
        for words,items in collection.items():
            for first,second in combinations(sorted(items,key=lambda r:r['position_span']),2):
                a,b=first['positions'],second['positions']
                if a[-1]<b[0]:
                    result.append(dict(kind=label,words=list(words),first=a,second=b))
    # Retain maximal partial events for a pair of overlapping copies. Nested
    # four-word excerpts of the same occurrence are not independent alarms.
    result.sort(key=lambda r:(r['kind'],-len(r['words']),r['first'],r['second']))
    retained=[]
    for r in result:
        if r['kind']=='Partial_R3' and any(s['kind']==r['kind'] and
              set(r['first'])<=set(s['first']) and set(r['second'])<=set(s['second'])
              for s in retained):
            continue
        retained.append(r)
    for lo,hi,closed_end in committed_runs(ids,special):
        part=ids[lo:hi]
        text=tk.decode(part,skip_special_tokens=False)
        enc=tk.encode(text,add_special_tokens=False)
        if enc.ids!=part or '\ufffd' in text:
            continue
        for span in lexical_spans(text):
            if span['kind'] not in ('R1','R2'):
                continue
            chars=span['char_spans']
            # A token chunk next to MASK can begin or end mid-word.
            for start,end in chars:
                if ((start==0 and lo!=0) or (end==len(text) and not closed_end) or
                    (start>0 and text[start-1] in "'’-") or
                    (end<len(text) and text[end] in "'’-")):
                    break
            else:
                def positions(spans):
                    return sorted({lo+i for i,(a,b) in enumerate(enc.offsets) if b>a and
                                  any(a<y and b>x for x,y in spans)})
                mid=len(chars)//2
                first,second=positions(chars[:mid]),positions(chars[mid:])
                if first and second and first[-1]<second[0]:
                    retained.append(dict(kind=span['kind'],words=span['words'],first=first,second=second))
    return retained,rejected


def signature(event):
    return event['kind'],tuple(event['words']),tuple(event['first']),tuple(event['second'])


def target_match(event,state):
    if 'copy_ranges' not in state:
        return False
    first,second=state['copy_ranges']
    inside=all(first[0]<=i<first[1] for i in event['first']) and all(second[0]<=i<second[1] for i in event['second'])
    if event['kind']=='Sentence_R3':
        inside=inside and event['words']==state['target_signature']
    return inside and event['kind'] in ('Sentence_R3','Partial_R3')


def historical_probabilities(plan):
    root=BASE/'e3'
    replay=read(root/'e3_native_replay.json')['rows']
    hashes=read(root/'remote_artifacts_sha256.json')
    data={}
    for case in plan['attention_steps']:
        tag=f'{case}_T1'
        path=f'run/branches/{tag}_A0.json'
        assert replay[tag]['passed'] and sha((root/path).read_bytes())==hashes[path]
        source=read(root/path)
        for frame in source['trace']:
            step=frame['forward']
            native=plan['states'][case]['trace'][step-1]
            assert all(frame[k]==native[k] for k in ('before','after','positions','proposed'))
            assert len(frame['full_generation_argmax'])==128
            conf=[None]*128
            for p,value in zip(frame['positions'],frame['confidence'],strict=True):
                conf[p]=value
            data[case,step]=dict(ids=frame['full_generation_argmax'],confidence=conf,
                   source='historical E3 exact A0 replay; uncommitted nonselected confidence unavailable')
    return data


def forecast_index(plan):
    data=historical_probabilities(plan)
    for case,s in plan['states'].items():
        path=HERE/'run/probabilities'/f'{case}.json'
        if not path.exists():
            continue
        result=read(path)
        if not result['native_replay_valid']:
            continue
        assert len(result['steps'])==32
        for i,frame in enumerate(result['steps'],1):
            assert frame['step']==i and frame['exact_archive_match'] and frame['post_ids']==s['trace'][i-1]['after']
            data[case,i]=dict(ids=frame['predicted_ids'],confidence=frame['confidence'],source='E5 native matched replay')
    return data


def event_evidence(event,state,before,frame,forecast):
    positions=set(event['first']+event['second'])
    inferred=sorted(i for i in positions if before[i]==MASK)
    scores=[forecast['confidence'][i] for i in inferred] if forecast else []
    return dict(**event,target_event=target_match(event,state),
        event_final_exact=None,
        predicted_positions=inferred,next_planned_positions=sorted(positions&set(frame['positions'])),
        min_predicted_confidence=min(scores) if scores and all(s is not None for s in scores) else None)


def predicted_state(before,forecast,special,high):
    x=before.copy()
    for p,v in enumerate(forecast['ids']):
        if before[p]!=MASK or v in special:
            continue
        if high is None or (forecast['confidence'][p] is not None and forecast['confidence'][p]>=high):
            x[p]=v
    return x


def outcome(tk,plan):
    special={i for i,t in tk.get_added_tokens_decoder().items() if t.special}|{MASK,EOS,126080,126081,126346,126347}
    forecasts=forecast_index(plan)
    timeline=[]
    all_events=[]
    summaries=[]
    for case,s in plan['states'].items():
        final,_=detect(tk,s['raw_ids'],special)
        final_events={signature(v) for v in final}
        first_visible={}
        for frame in s['trace']:
            visible,_=detect(tk,frame['after'],special)
            for event in visible:
                first_visible.setdefault(signature(event),frame['forward'])
        warning_counts=Counter()
        encounters={}
        for frame in s['trace']:
            step=frame['forward']
            before=frame['before']
            forecast=forecasts.get((case,step))
            committed,bad0=detect(tk,before,special)
            commit_candidate=before.copy()
            for p,tid in zip(frame['positions'],frame['proposed'],strict=True):
                commit_candidate[p]=tid
            assert commit_candidate==frame['after']
            from_commit,bad2=detect(tk,commit_candidate,special)
            groups={'D0':committed,'D2':from_commit}
            observations={'D0':bad0,'D2':bad2}
            virtual=None
            if forecast:
                virtual=predicted_state(before,forecast,special,None)
                groups['D1'],observations['D1']=detect(tk,virtual,special)
                if all(forecast['confidence'][p] is not None for p in range(128) if before[p]==MASK):
                    high=predicted_state(before,forecast,special,plan['confidence_threshold'])
                    groups['D1_high'],observations['D1_high']=detect(tk,high,special)
            group_signatures={phase:{signature(e) for e in rows} for phase,rows in groups.items()}
            for phase,events in groups.items():
                for event in events:
                    sig=signature(event)
                    is_new=sig not in group_signatures['D0']
                    roles=event_evidence(event,s,before,frame,forecast)
                    roles['event_final_exact']=sig in final_events
                    rec=dict(case=case,step=step,phase=phase,remaining_nfe=32-step,
                        introduced_vs_D0=is_new,first_actual_committed_step=first_visible.get(sig),
                        **roles)
                    all_events.append(rec)
                    if phase in ('D1','D1_high','D2') and is_new:
                        encounters.setdefault((phase,sig),[]).append(rec)
                        warning_counts[phase]+=1
            timeline.append(dict(case=case,image_id=s['image_id'],step=step,remaining_nfe=32-step,
               before_ids=before,after_ids=frame['after'],predicted_state_ids=virtual,
               top1_ids=forecast['ids'] if forecast else None,top1_confidence=forecast['confidence'] if forecast else None,
               prediction_source=forecast['source'] if forecast else None,planned_commit_positions=frame['positions'],
               actual_committed_positions=frame['positions'],planned_commit_ids=frame['proposed'],
               actual_committed_ids=frame['proposed'],planned_commit_confidences=frame['confidence'],
               repeat_counts={phase:dict(Counter(r['kind'] for r in es)) for phase,es in groups.items()},
               roundtrip_invalid_chunks=observations,
               target_present={phase:{kind:any(e['kind']==kind and target_match(e,s) for e in es)
                                      for kind in ('Partial_R3','Sentence_R3')} for phase,es in groups.items()},
               terminal_sentence_r3=any(r['kind']=='Sentence_R3' for r in final)))
        for kind in ('R1','R2','Partial_R3','Sentence_R3'):
            for phase in ('D1','D1_high','D2'):
                event_groups=[v for (p,sig),v in encounters.items() if p==phase and sig[0]==kind]
                true=[v for v in event_groups if v[0]['event_final_exact']]
                false=[v for v in event_groups if not v[0]['event_final_exact']]
                tp=len(true)
                n_final=sum(k[0]==kind for k in final_events)
                measured=[r for r in timeline if r['case']==case and phase in r['repeat_counts']]
                complete=len(measured)==32
                target_first=[v[0] for v in event_groups if v[0]['target_event']]
                target_actual=min((t for sig,t in first_visible.items()
                   if sig[0]==kind and target_match(dict(kind=kind,words=list(sig[1]),first=sig[2],second=sig[3]),s)),default=None)
                first=min((r['step'] for r in target_first),default=None)
                lead=target_actual-first if first is not None and target_actual is not None else None
                eligible=[v for v in event_groups if v[0]['first_actual_committed_step'] is not None and
                          v[0]['step']<v[0]['first_actual_committed_step']]
                summaries.append(dict(case=case,stratum=s['stratum'],level='event',kind=kind,phase=phase,
                    frames_available=len(measured),complete_timeline=complete,final_events=n_final,
                    observed_event_alerts=len(event_groups),observed_true_event_alerts=tp,
                    observed_false_event_alerts=len(false),false_negatives=n_final-tp if complete else None,
                    precision=tp/len(event_groups) if event_groups else None,recall=tp/n_final if complete and n_final else None,
                    event_fpr=None, # all possible nonrepeat spans do not define a usable TN denominator
                    first_target_alert=first,first_target_actual=target_actual,observed_lead_forward=lead,
                    lead_exact=complete and lead is not None,
                    qualifying_alert_count=sum(len(v) for v in event_groups),
                    continued_next_step=sum(len(v)>1 and v[1]['step']==v[0]['step']+1 for v in event_groups),
                    max_consecutive_alert_steps=max((longest_run([r['step'] for r in v]) for v in event_groups),default=0),
                    early_event_count=len(eligible),
                    early_event_fraction=len(eligible)/len(event_groups) if event_groups else None,
                    first_target_planned_positions=next((r['next_planned_positions'] for r in target_first if r['step']==first),None)))
    request=[]
    for phase in ('D1','D1_high','D2'):
        for kind in ('R1','R2','Partial_R3','Sentence_R3'):
            sub=[r for r in summaries if r['phase']==phase and r['kind']==kind]
            complete=[r for r in sub if r['complete_timeline']]
            tp=sum(r['final_events']>0 and r['observed_event_alerts']>0 for r in complete)
            fp=sum(r['final_events']==0 and r['observed_event_alerts']>0 for r in complete)
            fn=sum(r['final_events']>0 and r['observed_event_alerts']==0 for r in complete)
            tn=len(complete)-tp-fp-fn
            request.append(dict(level='request',phase=phase,kind=kind,total_fixed_requests=len(sub),
               requests_with_full_timeline=len(complete),tp=tp if complete else None,
               fp=fp if complete else None,fn=fn if complete else None,tn=tn if complete else None,
               precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,
               fpr=fp/(fp+tn) if fp+tn else None,source='fully covered requests only'))
    return timeline,all_events,summaries,request


def longest_run(steps):
    best=n=0
    last=None
    for step in steps:
        n=n+1 if last is not None and step==last+1 else 1
        best=max(n,best)
        last=step
    return best
