"""Freeze frame membership, comparison controls, schedules and outcome-free anchor rules."""
import csv,hashlib,json,sys
from itertools import combinations
from pathlib import Path
from statistics import mean

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path[:0]=[str(BASE/'E6'),str(BASE/'E7')]
from native import PLAN as E6,TK,SPECIAL,MASK,EOS,e1,ROOT,detect,exact_span,matching_anchor,read,sha,validate_trace,predictions
from freeze import verify_manifest
from soft import lexical,phrases,local_occurrences

def canonical(ids):
    return hashlib.sha256(json.dumps(ids,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def write(name,data):
    p=HERE/name
    text=json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)+'\n'
    if p.exists() and name in ('plan.json','seal.json'):assert p.read_text()==text
    else:p.write_text(text)

def schedule(state,start,positions,steps,exclusions=None):
    m=state.count(MASK)+len(positions)
    if not steps:return None
    q,r=divmod(m,steps)
    alloc=[q+int(i<r) for i in range(steps)]
    if min(alloc)<=0:return None
    existing=state.count(MASK)
    excluded=set(exclusions or [])
    # A hold across 3 is feasible if sufficient original context is
    # available for every held quota and release still has sufficient capacity.
    default_hold3=steps>3 and existing>=sum(alloc[:3])
    return dict(f=f'{start}',quotas=alloc,initial_masks=m,baseline_masks=existing,
                default_hold3_feasible=default_hold3,early_excluded=sorted(excluded))

def word_signature(tokens):
    return [w.casefold() for w in __import__('re').findall(e1.WORD,TK.decode(tokens,skip_special_tokens=False))]
def comparator(ids,span,history,t):
    hits=detect(TK,ids,SPECIAL)[0]
    excluded={p for z in hits if z['kind'] in ('R1','R2','Sentence_R3','Partial_R3') for k in ('first','second') for p in z[k]}
    excluded.update(span)
    by={p:(f['forward'],v) for f in history[:t] for p,v in zip(f['positions'],f['confidence'],strict=True)}
    k=len(span)
    ordinary=[(w,p,g) for w,p,g in phrases(list(lexical(ids)),1,17) if set(p).isdisjoint(excluded)]
    has=lambda p:all(ids[x] not in SPECIAL and x<127 for x in p)
    def audit(w,p,mode):
        return dict(words=list(w),positions=list(p),mode=mode,k=len(p),
            center=mean(p),commit_age=mean(t-by[x][0] for x in p),history_confidence=mean(by[x][1] for x in p),
            function_word_share=mean(q in e1.FUNCTION for q in w),
            local_committed_fraction=mean(ids[x]!=MASK for x in range(max(0,min(p)-4),min(127,max(p)+5))))
    ref=audit(word_signature([ids[p] for p in span]),span,'target')
    exact=[audit(w,p,'contiguous_full_words') for w,p,_ in ordinary if len(p)==k and list(p)==list(range(p[0],p[-1]+1)) and has(p)]
    def gap(x):
        return (abs(x['function_word_share']-ref['function_word_share']),
                abs(x['history_confidence']-ref['history_confidence']),abs(x['commit_age']-ref['commit_age']),
                abs(x['local_committed_fraction']-ref['local_committed_fraction']),abs(x['center']-ref['center']),x['positions'])
    weak_pool={p: w[0] for w,pp,_ in ordinary if len(w)==1 and has(pp) for p in pp}
    if not exact and len(weak_pool)>=k:
        # Still-real, non-repeated lexical positions. Deterministically prefer
        # age/confidence/center. This token set may split words.
        order=sorted(weak_pool,key=lambda p:(abs(by[p][1]-ref['history_confidence']),
                       abs(t-by[p][0]-ref['commit_age']),abs(p-ref['center']),p))
        p=sorted(order[:k])
        exact=[audit([weak_pool[i] for i in p],p,'exploratory_lexical_positions')]
    chosen=min(exact,key=gap,default=None)
    if chosen:chosen['mismatch']=dict(zip(('function_word_share','confidence','age','local_committed_fraction','center'),gap(chosen)[:-1],strict=True))
    return dict(target=ref,normal=chosen,candidate_count=len(exact))

def early_states(case,trace,forecasts,span,reference):
    if case.endswith('022'):
        saved=[dict(f=24,words=None,first=span,second=reference,source='E7 live new D2 at F24')]
    else:
        f7=read(BASE/'E7/early_Vanilla_S32_007.json')['evidence']
        with (BASE/'E7/e7_soft_risk_events.csv').open() as f:
            source=next(r for r in csv.DictReader(f) if r['case']==case and r['forward']=='15' and r['status']=='risk' and
               json.loads(r['first'])==[15,16,17,18] and json.loads(r['second'])==[37,38,39,40])
        saved=[dict(f=7,words=f7['words'],first=f7['first'],second=f7['second'],source='E7 persistent online Soft event, separate local scope'),
               dict(f=15,words=json.loads(source['words']),first=json.loads(source['first']),second=json.loads(source['second']),
                    source='E7 current Soft overlap only; not a certified early full sentence trigger')]
    result=[]
    for r in saved:
        t=r['f']
        snap=trace[t-1]
        if r['words']:
            x=[forecasts[t]['predicted_ids'][p] if z==MASK and forecasts[t]['predicted_ids'][p] not in SPECIAL else z
               for p,z in enumerate(snap['before'])]
            occurrences=local_occurrences(x,dict(phrase_range_words=[4,8],minimum_content_words=2,local_token_window_max=16))[0]
            slots=occurrences[tuple(r['words'])]
            assert tuple(r['first']) in slots and tuple(r['second']) in slots
            sides=[r['first'],r['second']]
            reference,forming=sorted(sides,key=lambda xs:(sum(snap['before'][p]==MASK for p in xs),xs[0]))
        else:
            forming,reference=r['first'],r['second']
        assert all(snap['before'][p] not in SPECIAL for p in reference)
        revoke=[p for p in forming if snap['before'][p] not in SPECIAL]
        pending=[p for p in forming if snap['before'][p]==MASK]
        result.append(dict(**r,forming=forming,reference=reference,remask=revoke,pending=pending,
            native_risk_planned=sorted(set(snap['positions'])&set(forming)),state_sha256=canonical(snap['before']),
            input_timing='pre-forward',mask_plan=schedule(snap['before'],t,revoke,33-t,pending)))
    return result

def main():
    e7=verify_manifest(BASE/'E7/e7_manifest.json','deliverable_sha256')
    history=verify_manifest(BASE/'E5-F/e5f_manifest.json','deliverable_sha256')
    e9=verify_manifest(BASE/'E9/e9_manifest.json','deliverable_sha256')
    assert read(BASE/'E6/e6_structured_gate.json')['status']=='NOT_RUN'
    assert read(BASE/'E5-D/e5d_repair_gate.json')['status']=='NOT_RUN'
    f=read(BASE/'E5-F/plan.json')
    e8=read(BASE/'E8/panel.json')
    rows=[]
    for s in f['states']:
        case=s['case']
        spec=E6['catalog'][case]
        p=ROOT/spec['archive_trace_path']
        assert sha(p)==spec['trace_sha256']
        t=s['forward']
        trace,final=validate_trace(read(p),spec)
        fc=predictions(spec,trace)
        assert final==s['original_ids'] and trace[t-1]['after']==s['after'] and trace[t-1]['before']==s['before']
        native_now=trace[t-1]['after']
        event=E6['primary'][case]['live_d2']
        assert event in detect(TK,native_now,SPECIAL)[0]
        assert exact_span(native_now,event['words'],event['first']) and exact_span(native_now,event['words'],event['second'])
        is22=case.endswith('022')
        source=event['first' if is22 else 'second']
        ref=event['second' if is22 else 'first']
        assert source==list(range(84,92) if is22 else range(34,41))
        assert ref==list(range(118,126) if is22 else range(12,19))
        assert all(native_now[p] not in SPECIAL for p in source+ref)
        stop=27 if is22 else 32
        sentnow=trace[stop-1]['after']
        sentence=next(x for x in detect(TK,sentnow,SPECIAL)[0] if x['kind']=='Sentence_R3' and matching_anchor(x,s['target']))
        sentence_span=sentence['first' if is22 else 'second']
        assert sentence_span==list(range(76,93) if is22 else range(32,45))
        assert all(sentnow[p] not in SPECIAL for p in sentence_span)
        stage=[dict(stage='full_phrase',forward=t,after=native_now,sha256=canonical(native_now),span=source,reference=ref,
                   matching=comparator(native_now,source,trace,t),remaining=32-t,
                   quotas=schedule(native_now,t+1,source,32-t),words=event['words']),
               dict(stage='full_sentence',forward=stop,after=sentnow,sha256=canonical(sentnow),span=sentence_span,
                   reference=sentence['second' if is22 else 'first'],
                   matching=comparator(sentnow,sentence_span,trace,stop),remaining=32-stop,
                   quotas=schedule(sentnow,stop+1,sentence_span,32-stop if is22 else 4),words=sentence['words'])]
        base={k:s[k] for k in ('case','image','image_sha256','prompt','conv_template','original_text','original_ids','target','e5e_validation')}
        rows.append(dict(base,image_id=spec['image_id'],expanded_prompt_tokens=s['g0'],trace=trace,
            earliest_native=24 if is22 else 7,stages=stage,early=early_states(case,trace,fc,source,ref),
            archive_trace_sha256=sha(p),e5f_archived_proof_sha256=s['e5e_validation_sha']))
    plan=dict(seed=0,source_lock=f['source_lock'],tokenizer_sha256=f['tokenizer_sha256'],environment=e8['environment'],states=rows,
        policy=dict(sampling='E7 continuation mask-only EOS/special exclusion for interventions. Full native score unchanged. Keep F1 EOS at 127 and all nonselected IDs.',
        budgets='Native total 32; 007 full sentence post revision uses 4 extra forwards, matched same-K ordinary revision. 022 full sentence remains native 5. Each quota floor(mask/steps), remainder earliest. Identity repeat = one extra diagnostic call.',
        external='Same current post-remask Forward. Enumerate non-special Top-1 from suffix beyond full span, outside target/reference and any currently known repeat. Reject adjacent same ID against already committed neighbors and repeated literal candidate on both copies. Prefer exact local whole-word boundaries then content words then native probability then coordinate. Matched anchor ranks same word-boundary status, confidence gap, position gap, then coordinate, token differs if feasible. No explicit alternate-token anchor.',
        internal='Only after external comparison. Pick natural Top-1 differing from old ID in latter half of remask span, with whole-word boundary and lexical content. Use one qualifying coordinate by confidence, then lower pos. If none status NO_LEGAL_ANCHOR.',
        early='Use E7 current selected spans only. Current never-written positions unavailable during first actual commit. Full-span T2M only revokes prior eligible positions. Hold-3 excludes all forming coordinates for first 3 then release; D uses one minimal wait if anchored. Anchor-only no T2M or deferral and must evidence at least one target-mask query next forward.',
        wait_controls='D external votes with Hold-1. H1 same-mask matched wait control. C=H3. E=H3+external. F=H3+ordinary matched. If no legal suffix possible, report missing by arm.',
        duplicate='Cache exact input states per same image and scoring view only for shared prefixes. Identity repeat bypasses cache. Individual branch logical clocks distinct from actual calls.'),
        preserved=dict(e7_manifest_sha256=sha(BASE/'E7/e7_manifest.json'),e9_manifest_sha256=sha(BASE/'E9/e9_manifest.json'),
            e5f_manifest_sha256=sha(BASE/'E5-F/e5f_manifest.json'),e6_gate_sha256=sha(BASE/'E6/e6_structured_gate.json'),
            e5d2_gate_sha256=sha(BASE/'E5-D/e5d_repair_gate.json')))
    write('plan.json',plan)
    write('seal.json',dict(plan_sha256=sha(HERE/'plan.json')))
    for s in rows:
        print(s['case'],[(v['stage'],v['span'],v['remaining'],v['matching']['normal']) for v in s['stages']])
        print('early',[(z['f'],z['remask'],z['pending']) for z in s['early']])

if __name__=='__main__':main()
