"""Replay real native commitments and keep hindsight stages separate from reviewed detections."""
from collections import Counter,defaultdict
import csv
import gzip
import json
import re
from statistics import mean
import sys
from pathlib import Path

from taxonomy import ARCH,H,R,jl,write_csv

sys.path.insert(0,str(R/'EXP13-A'))
from build import TOK,MASK

C=H/'EXP-C'
NATIVE=R/'EXP13-A/native_projection.jsonl.gz'
E7=R/'EXP7_EXP10_SEMANTIC/exp7/retrospective.jsonl'
ATT=R/'EXP13-A/attention_projection.jsonl.gz'
STOP=set('with there this that which appears position image depicts depicts captures visible showing where their towards about seems scene also various overall showing these those behind front near very into'.split())

def center(xs):
    return mean(xs) if xs else None

def words(text):
    return {s.casefold() for s in re.findall(r'[A-Za-z]{4,}',text) if s.casefold() not in STOP}

def lexical_slots(doc,ps,ref):
    enc=TOK.encode(doc['text'],add_special_tokens=False)
    assert enc.ids==doc['ids']
    lo,hi=enc.offsets[ps[0]][0],enc.offsets[ps[-1]][1]
    r=TOK.decode([doc['ids'][j] for j in ref],skip_special_tokens=False)
    lex=words(r)
    out=[]
    for m in re.finditer(r'[A-Za-z]{4,}',doc['text'][lo:hi]):
        term=m[0].casefold()
        if term not in lex:
            continue
        a,b=lo+m.start(),lo+m.end()
        loc=[j for j in ps if enc.offsets[j][0]<b and enc.offsets[j][1]>a]
        if loc:
            out.append((term,loc))
    return out

def native_index():
    result={}
    for d in jl(NATIVE):
        first={}
        for f in d['frames']:
            for j,t in f['writes']:
                assert j not in first
                first[j]=f['t']
        assert all(j in first for j in range(len(d['ids'])))
        d.update(first=first,by_f={r['t']:r for r in d['frames']})
        result[d['image_id']]=d
    return result

def checkpoints(doc,ps,refs):
    f=doc['first']
    if not ps or not refs or not all(x in f for x in ps+refs):
        return {}
    term=doc['ids']
    s4=max(f[j] for j in ps)
    s3=min(f[j] for j in ps)
    if all(f[j]==s3 for j in ps):
        s3=None
    ref=max(f[j] for j in refs)
    matches=lexical_slots(doc,ps,refs)
    s0=None
    s1=None
    s2=None
    active=None
    eligible=None
    words_at_s1=[]
    for fr in doc['frames']:
        t=fr['t']
        if t<=ref or t>s4:
            continue
        visible=fr['virtual']
        planned=any(j in ps for j,_ in fr['writes'])
        masked_target=any(f[j]>=t for j in ps)
        perfect=masked_target and all(visible[j]==term[j] for j in ps)
        lex=[k for k,x in matches if any(f[j]>=t for j in x) and all(visible[j]==term[j] for j in x)]
        if planned and eligible is None:
            eligible=t
        if not perfect and not lex and s1 is None and s2 is None:
            s0=t
        if lex and not perfect and s1 is None and s2 is None:
            s1=t
            words_at_s1=lex
        if perfect and s2 is None:
            s2=t
        if perfect and any(j in fr['eligible'] for j in ps) and active is None:
            active=t
    return dict(S0_no_aligned_signal=s0,S1_shared_word_proxy=s1,shared_words=words_at_s1,S2_exact_virtual=s2,
                S2_exact_virtual_active=active,S3_first_partial_commit=s3,S4_complete=s4,reference_complete=ref,
                first_target_planned=eligible,strict_lead=s4-s2 if s2 is not None else None,
                prewrite_lead=min(f[j] for j in ps)-s2 if s2 is not None else None,
                first_target_commit=min(f[j] for j in ps))

def measures(doc,t,ps,att):
    fr=doc['by_f'][t]
    pred={int(j):(p,e) for j,p,e in fr.get('stats',[])}
    selected=[j for j in ps if j in pred]
    prev=doc['by_f'].get(t-1)
    prev_mask={j for j,_,_ in prev.get('stats',[])} if prev else set()
    comparable=[j for j in selected if j in prev_mask]
    sameness=[fr['virtual'][j]==prev['virtual'][j] for j in comparable] if prev else []
    arows=[att[(t,j)] for j in selected if (t,j) in att]
    mass=[r[0] for r in arows if r[0] is not None]
    ent=[r[1] for r in arows if r[1] is not None]
    write=[j for j,token in fr['writes'] if j in ps]
    return dict(F=t,block=fr['block'],query_n=len(selected),p_top1=center([pred[j][0] for j in selected]),
                entropy_nats=center([pred[j][1] for j in selected]),
                agreement_previous_mask=center(sameness),agreement_query_n=len(comparable),
                visual_mass_layer24=center(mass),visual_entropy_layer24=center(ent),visual_query_n=len(arows),
                target_masks_before=sum(doc['first'][j]>=t for j in ps),
                target_eligible=len(set(ps)&set(fr['eligible'])),target_writes=len(write),target_write_positions=write)

def attention_index():
    out={}
    metadata=[]
    for row in jl(ATT):
        metadata.append(dict(image_id=row['image_id'],attention_source_sha=row['source_sha']))
        out[row['image_id']]={(t,j):(m,e) for t,j,l,m,e,_,_ in row['queries'] if l==24}
    write_csv(C/'visual_receipts.csv',metadata)
    return out

def ids(s):
    return json.loads(s) if s and s!='MISSING' else []

def main():
    ds=native_index()
    att=attention_index()
    ret=[]
    stages=[]
    for w in jl(E7):
        i=w['image_id']
        row=dict(image_id=i,event='EXP7_WITNESS',status=w['status'],formal_R3=w['formal_R3'],fact=w['fact'])
        if w['status']!='MEASURED':
            ret.append(row)
            continue
        doc=ds[i]
        assert doc['sha']==w['native_sha256']
        ps,ref=w['positions'],w['reference']
        ck=checkpoints(doc,ps,ref)
        assert ck['S4_complete']==w['t_target'] and ck['reference_complete']==w['t_reference']
        row.update(**ck,history_S2=w['first'].get('virtual'),history_lead=w['lead'].get('virtual'),
                   aligned_positions=ps,reference_positions=ref,stage_basis='OFFLINE_OUTCOME_ALIGNED')
        ret.append(row)
        for k,t in ck.items():
            if not k.startswith(('S0_','S1_','S2_','S3_','S4_')) or t is None:
                continue
            stages.append(dict(image_id=i,event='EXP7_WITNESS',stage=k,**measures(doc,t,ps,att.get(i,{}))))
    write_csv(C/'retrospective_stages.csv',ret)
    write_csv(C/'retrospective_stage_metrics.csv',stages)
    candidates={r['candidate_id']:r for r in jl(R/'EXP13-A/candidate_dataset.jsonl')}
    viewed=[]
    for review in csv.DictReader((R/'EXP13-A2/semantic_review.csv').open()):
        q=candidates[review['candidate_id']]
        i=q['image_id'];doc=ds[i];t=q['denoising_step'];span=q['token_positions']
        gold=ids(review['redundant_token_span']); ref=ids(review['reference_token_span'])
        m=measures(doc,t,gold or span,att.get(i,{}))
        ref_committed=bool(ref) and all(doc['first'].get(j,10**8)<t for j in ref)
        rel=review['current_semantics'] in {'Redundant Fact','Mixed Facts'}
        exact=bool(gold) and all(j in doc['first'] for j in gold)
        if exact:
            s3=min(doc['first'][j] for j in gold)
            s4=max(doc['first'][j] for j in gold)
        else:
            s3=s4=None
        viewed.append(dict(image_id=i,candidate_id=q['candidate_id'],current_review=review['current_semantics'],
                           outcome_review=review['native_evolution'],target_text=q['candidate_span'],
                           reference_committed_before=ref_committed,located_fact_span=gold,reference_span=ref,
                           S2_reviewed_at=t if rel and ref_committed else None,
                           S3_first_partial_in_native=s3 if s3!=s4 else None,S4_complete=s4,
                           joint_commit_window_earliest=t if rel and ref_committed and exact and t<s3 and m['target_eligible']>0 else None,
                           first_native_write_window=t if rel and ref_committed and exact and t==s3 and m['target_writes']>0 else None,
                           **m))
    write_csv(C/'reviewed_virtual_events.csv',viewed)
    controls=[]
    for q in candidates.values():
        i=q['image_id']; doc=ds[i];t=q['denoising_step']
        if q['label']=='Transient':
            group='REVIEWED_TRANSIENT'
        elif q['label']=='Normal' and q['contains_necessary_reference']:
            group='NECESSARY_REFERENCE'
        elif q['label']=='Normal' and q['protected_new_facts']:
            group='SUPPORTED_NEW_FACT'
        else:
            continue
        ps=q['token_positions']
        r=measures(doc,t,ps,att.get(i,{}))
        ref_words=words(' '.join(r['text'] for r in q['reference_pool']))
        shared=sorted(words(q['candidate_span'])&ref_words)
        controls.append(dict(image_id=i,candidate_id=q['candidate_id'],group=group,shared_word_n=len(shared),shared_words=shared,
                             label_grade=q['label_grade'],target_text=q['candidate_span'],**r))
    write_csv(C/'controls_virtual.csv',controls)
    transient=[]
    for path in sorted((ARCH/'events').glob('[0-9]*.gz')):
        with gzip.open(path,'rt') as f:
            data=json.load(f)
        seen=set()
        for event in sorted(data['candidates'],key=lambda r:r['forward']):
            k=event['event_id']
            if k in seen:
                continue
            seen.add(k)
            if event['candidate_status']!='NATURALLY_DISAPPEARED':
                continue
            q=event['query_positions']
            i=event['image_id'];doc=ds[i];t=event['forward']
            if isinstance(q,list) and all(isinstance(j,int) for j in q) and t in doc['by_f']:
                transient.append(dict(image_id=i,event_id=k,kind=event['kind'],scope='LEXICAL_DISAPPEARANCE_ONLY',
                                      **measures(doc,t,q,att.get(i,{}))))
    write_csv(C/'lexical_transient_controls.csv',transient)

if __name__=='__main__':
    main()
