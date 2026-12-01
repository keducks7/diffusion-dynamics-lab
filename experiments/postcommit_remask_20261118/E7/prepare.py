"""Freeze LLaDA-V states and E7B structured and matched interventions."""
import json
from itertools import combinations
from pathlib import Path
from statistics import mean
import sys

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE/'E6'))
from native import PLAN, ROOT, TK, SPECIAL, MASK, EOS, e1, detect, predictions, read, sha, validate_trace
from freeze import verify_manifest
from soft import lexical, phrases

PROTOCOL=read(HERE/'protocol.json')

def save(name,value):
    dest=HERE/name
    if dest.exists() and name in ('plan.json','seal.json'):
        assert read(dest)==value
    else:
        dest.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

def csv_out(name,rows):
    import csv
    fields=list(dict.fromkeys(k for row in rows for k in row)) or ['status']
    with (HERE/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list,tuple)) else v for k,v in row.items()})

def event_key(e):
    return e['kind'],tuple(e['words']),tuple(e['first']),tuple(e['second'])

def audit_row(case,words,coords,mode,age,t):
    return dict(case=case,positions=list(coords),words=list(words),mode=mode,k=len(coords),
        contiguous=tuple(coords)==tuple(range(coords[0],coords[-1]+1)),
        center=mean(coords),mean_commit_age=mean(t-age[p] for p in coords),
        age_by_position=[t-age[p] for p in coords],
        functional_word_fraction=mean(w in e1.FUNCTION for w in words))

def choose(s):
    case,t=s['case'],s['forward']
    spec=PLAN['catalog'][case]
    trace,final=validate_trace(read(ROOT/spec['archive_trace_path']),spec)
    frame=trace[t-1]
    assert frame['before']==s['before'] and frame['after']==s['after'] and final==s['original_ids']
    forecast=predictions(spec,trace)[t]
    before,after=frame['before'],frame['after']
    planned=frame['positions']
    projected=before.copy()
    for p in planned:
        projected[p]=forecast['predicted_ids'][p]
    assert projected==after
    prior={event_key(e) for e in detect(TK,before,SPECIAL)[0]}
    repeats=detect(TK,after,SPECIAL)[0]
    new=[e for e in repeats if e['kind']=='Partial_R3' and event_key(e) not in prior]
    candidates=[]
    audit=[]
    for e in new:
        committed=[all(before[p] not in SPECIAL for p in e[side]) for side in ('first','second')]
        if sum(committed)==1:
            reference,forming=(e['first'],e['second']) if committed[0] else (e['second'],e['first'])
            candidates.append((e,reference,forming))
        audit.append(dict(case=case,forward=t,entry='D2_candidate',event=e,
                          has_one_reference=sum(committed)==1))
    assert candidates,case
    event,reference,forming=min(candidates,key=lambda item:(-len(item[0]['words']),item[0]['first'],item[0]['second']))
    assert event_key(event)==event_key(PLAN['primary'][case]['live_d2'])  # compare old live log after selection
    t_past={p:f['forward'] for f in trace[:t] for p in f['positions']}
    words=list(phrases(list(lexical(after)),1,8))
    forming_parts=[(w,p,items) for w,p,items in words if set(p)<=set(forming) and p[0]<127]
    valid=[]
    for w,p,items in forming_parts:
        mode='eligible' if (2<=len(p)<=8 and p==tuple(range(p[0],p[-1]+1)) and
                            all(before[i] not in SPECIAL for i in p)) else 'ineligible'
        audit.append(dict(audit_row(case,w,p,mode,t_past,t),forward=t,entry='structured_candidate',word_coordinates=items))
        if mode=='eligible':
            valid.append((w,p))
    target=min(valid,key=lambda row:(-len(row[1]),row[1],row[0]),default=None)
    chosen=dict(forward=t,d2=event,reference=reference,forming=forming,
                prior_committed=sorted(set(forming)-set(planned)),
                planned=sorted(set(forming)&set(planned)),
                remaining_mask_within_observed_event=[p for p in forming if after[p]==MASK],
                outside_observed_repeat_boundary='unknown online',
                other_new_d2_events=len(new)-1,source_tensor_hash=s['after_sha256'])
    if target is None:
        return dict(chosen,status='NOT_RUN_no_legal_previously_committed_span'),audit,[]
    w,p=target
    structured=audit_row(case,w,p,'structured',t_past,t)
    k=len(p)
    excluded={j for e in repeats for side in ('first','second') for j in e[side]}|set(forming)|set(reference)
    def ordinary(coords):
        return all(i not in excluded and i<127 and before[i] not in SPECIAL for i in coords)
    def comparator(w,coords,mode):
        row=audit_row(case,w,coords,mode,t_past,t)
        return dict(row,
            word_type_fraction_gap=abs(row['functional_word_fraction']-structured['functional_word_fraction']),
            mean_age_gap=abs(row['mean_commit_age']-structured['mean_commit_age']),
            center_gap=abs(row['center']-structured['center']),
            nearest_span_distance=min(abs(i-j) for i in coords for j in p))
    pool=[]
    for span,start,_ in words:
        if len(start)==k and start==tuple(range(start[0],start[-1]+1)) and ordinary(start):
            pool.append(comparator(span,start,'strict_contiguous'))
    if not pool:
        eligible=[(w,p) for w,p,_ in words if len(w)==1 and ordinary(p)]
        # Weak comparator: prefer a union of complete ordinary words.
        for r in range(1,min(k,len(eligible))+1):
            for parts in combinations(eligible,r):
                coords=tuple(sorted({i for _,cs in parts for i in cs}))
                if len(coords)==k and sum(len(cs) for _,cs in parts)==k:
                    pool.append(comparator([w[0] for w,_ in parts],coords,'weak_whole_words'))
        if not pool:
            token_word={i:w[0] for w,cs in eligible for i in cs}
            for coords in combinations(sorted(token_word),k):
                pool.append(comparator([token_word[i] for i in coords],coords,'weak_token_set'))
    match=min(pool,key=lambda r:(r['word_type_fraction_gap'],r['mean_age_gap'],r['center_gap'],r['positions']),default=None)
    for row in pool:
        row['selected']=row is match
    n_left=32-t
    native_masks=after.count(MASK)
    m,r=divmod(native_masks+k,n_left)
    quota=[m+int(j<r) for j in range(n_left)]
    assert native_masks==4*n_left and sum(quota)==native_masks+k and min(quota)>0 and after[127]==EOS
    return dict(chosen,status='READY' if match else 'READY_STRUCTURE_ONLY',structured=structured,
            normal=match,remaining_nfe=n_left,baseline_masks=native_masks,post_remask_masks=native_masks+k,quota=quota,
            committed_copy_tokens_before=len(chosen['prior_committed']),formed_copy_tokens=len(forming),
            committed_copy_words_before=sum(all(before[j] not in SPECIAL for j in ps)
                for w,ps,items in words if len(w)==1 and set(ps)<=set(forming)),
            committed_copy_fraction=len(chosen['prior_committed'])/len(forming)),audit,pool

def main():
    prev=verify_manifest(BASE/'E6/e6_manifest.json','deliverable_sha256')
    assert prev['e6b']=='NOT_RUN'
    verify_manifest(BASE/'E5-F/e5f_manifest.json','deliverable_sha256')
    source=read(BASE/'E5-F/plan.json')
    assert sha(BASE/'E5-F/plan.json')==read(BASE/'E5-F/seal.json')['plan_sha256']
    assert sha(BASE/'E5-D/e5d_repair_gate.json')==source['e5d2_sha256']
    records=[]
    candidates=[]
    matching=[]
    for s in source['states']:
        assert s['forward']==PROTOCOL['b']['fixed_cases'][s['case']]
        intervention,rows,pool=choose(s)
        pre={k:v for k,v in s.items() if k not in ('prefix_trace','e5e_context_t2m','candidates')}
        pre['e7']=intervention
        records.append(pre)
        candidates.extend(rows)
        matching.extend(pool)
    data=dict(states=records,policy=source['policy'],source_lock=source['source_lock'],
        tokenizer_sha256=source['tokenizer_sha256'],protocol_sha256=sha(HERE/'protocol.json'),
        e6_manifest_sha256=sha(BASE/'E6/e6_manifest.json'),e6_plan_sha256=sha(BASE/'E6/plan.json'),
        e5f_manifest_sha256=sha(BASE/'E5-F/e5f_manifest.json'),e5d2_sha256=source['e5d2_sha256'])
    save('plan.json',data)
    save('seal.json',dict(plan_sha256=sha(HERE/'plan.json')))
    csv_out('e7_span_candidates.csv',candidates)
    csv_out('e7_span_match_audit.csv',matching)
    for s in records:
        print(s['case'],json.dumps(s['e7'],ensure_ascii=False))

if __name__=='__main__':
    main()
