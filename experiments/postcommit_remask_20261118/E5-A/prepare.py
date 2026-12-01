"""Audit native P2 archives and freeze the E5-A panel and attention controls."""
import csv
from itertools import groupby
from pathlib import Path
import random
import sys

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
PROJECT=BASE.parents[1]
sys.path[:0]=[str(BASE/'e3'),str(BASE)]
from audit_trajectory import read,write,sha,native_steps,occurrences
from e1 import P2,TOKENIZER,MASK,EOS,FUNCTION,align,spans,map_events
from tokenizers import Tokenizer

SEED=20261122
WIDTH=128
STEPS=32
HIGH=.70
POINTS={
 'Vanilla_S32_022':[1,9,18,19,23,24,26,27,32],
 'Vanilla_S32_007':[4,9,13,14,16,17,18,29,31,32],
}
ANCHORS={'Vanilla_S32_022':(9,24),'Vanilla_S32_007':(9,17)}
LAYERS=[0,8,16,24,31]


def digest(path):
    return sha(path.read_bytes())


def audit_trace(state,trace):
    x=[MASK]*WIDTH
    commits={}
    assert len(trace)==STEPS
    for t,frame in enumerate(trace,1):
        assert (frame['forward'],frame['step'],frame['block'],frame['g0'])==(t,t-1,0,state['expanded_prompt_tokens'])
        assert frame['before']==x
        assert frame['positions']==sorted(set(frame['positions'])) and len(frame['positions'])==4
        for p,tid,conf,score in zip(frame['positions'],frame['proposed'],frame['confidence'],frame['score'],strict=True):
            assert x[p]==MASK and tid!=MASK and score==conf and 0<=conf<=1
            x[p]=tid
            commits[p]=(t,conf)
        assert frame['after']==x
    assert len(commits)==WIDTH and x==state['raw_ids']
    end=x.index(EOS) if EOS in x else len(x)
    assert end==state['eos_position'] and MASK not in x
    assert x[:end]==state['effective_ids']
    return commits


def select_queries(state,commits,step,special):
    x=state['trace'][step-1]['before']
    plan=set(state['trace'][step-1]['positions'])
    groups=[list(range(*span)) for span in state['copy_ranges']]
    all_repeat=set(p for group in groups+state['other_phrase_positions'] for p in group) | set(state['anomalous_positions'])
    normal=[p for p in range(state['eos_position']) if p not in all_repeat and
            state['raw_ids'][p] not in special and x[p] not in special-{MASK}]
    entries=[]
    used_normal=set()
    for j,group in enumerate(groups):
        for role in ('Q1','Q2','Q3'):
            selectable=[]
            for p in group:
                if state['raw_ids'][p] in special:
                    continue
                is_role = (x[p]==MASK and p not in plan if role=='Q1' else
                           p in plan if role=='Q2' else x[p]!=MASK)
                if is_role:
                    selectable.append(p)
            if not selectable:
                continue
            # Center-first with deterministic position tie-breaking. Existing
            # commit confidence is for matching, never for detection.
            mid=(group[0]+group[-1])/2
            q=min(selectable,key=lambda p:(abs(p-mid),p))
            state_mask=x[q]==MASK
            counter=[p for p in normal if (x[p]==MASK)==state_mask and p not in used_normal]
            if role=='Q2' and any(p in plan for p in counter):
                counter=[p for p in counter if p in plan]
            normal_q=min(counter,key=lambda p:
                (abs(p-q)/128+abs(commits[p][1]-commits[q][1])+
                 .04*abs(sum(z==MASK for z in x[max(0,p-4):p+5])-
                         sum(z==MASK for z in x[max(0,q-4):q+5])),p),default=None)
            if normal_q is not None:
                used_normal.add(normal_q)
            entries.append(dict(query=q,role=role,copy_index=j,normal_query=normal_q,
                same_copy=[p for p in group if p!=q],other_copy=groups[1-j],
                matching_confidence_source='archived native score at each token’s own commit',
                normal_confidence_delta=abs(commits[normal_q][1]-commits[q][1]) if normal_q is not None else None,
                normal_distance=abs(normal_q-q) if normal_q is not None else None,
                normal_also_planned=normal_q in plan if normal_q is not None else None))
    for entry in entries:
        q=entry['query']
        ref=entry['other_copy']
        for target,query in [('repeat',q),('normal',entry['normal_query'])]:
            if query is None:
                continue
            source_pool=[p for p in normal if p!=query and abs(p-query)>4]
            distances=[abs(p-q) for p in ref]
            modes={}
            for mode in ('distance','state'):
                pool=source_pool.copy()
                matches=[]
                for p,d in zip(ref,distances,strict=True):
                    options=[i for i in pool if (x[i]==MASK)==(x[p]==MASK)] if mode=='state' else pool
                    if not options:
                        continue
                    chosen=min(options,key=lambda i:(abs(abs(i-query)-d),i))
                    matches.append((p,chosen))
                    pool.remove(chosen)
                modes[mode]=dict(positions=[i for _,i in matches],
                    reference_positions=[p for p,_ in matches],requested_keys=len(ref),
                    committed_error=sum(x[i]!=MASK for _,i in matches)-sum(x[p]!=MASK for p,_ in matches),
                    mean_abs_distance_error=sum(abs(abs(i-query)-abs(p-q)) for p,i in matches)/len(matches) if matches else None)
            entry[target+'_controls']=modes
    return entries


def main():
    old=BASE/'E4-0'
    archived=read(old/'input.json')
    native=read(old/'e4_native_validation.json')
    assert all(r['passed'] for r in native['new_native'].values())
    e41=read(BASE/'E4-1_E4-2/e41_manifest.json')
    assert not e41['gate42']['passed']
    sources={str(p.relative_to(BASE)):digest(p) for p in [
        BASE/'e1_taxonomy.csv',BASE/'e1_audit.json',BASE/'e3/e3_manifest.json',
        BASE/'e3/e3_trajectory_audit.json',old/'e4_manifest.json',old/'e4_masked_probe.csv',
        old/'e4_native_validation.json',BASE/'E4-1_E4-2/e41_manifest.json',
        BASE/'E4-1_E4-2/e41_context_effects.csv']}
    source_locks=read(old/'source_lock.json')
    for name in ('input.json','e4_native_validation.json','e4_masked_probe.csv'):
        assert digest(old/name)==read(old/'e4_manifest.json')['delivered_sha256'][name]
    manifest=read(BASE/'sources/images/source_manifest.json')
    tk=Tokenizer.from_file(str(TOKENIZER))
    forbid={i for i,t in tk.get_added_tokens_decoder().items() if t.special}|{MASK,EOS,126080,126081,126346,126347}
    condition=P2/'Vanilla_S32'
    rows=[r for r in csv.DictReader((BASE/'e1_taxonomy.csv').open()) if r['condition']=='Vanilla_S32']
    states={}
    strata={k:[] for k in ('no_detected_repeats','ordinary_phrase_reuse','word_level_only')}
    for row in rows:
        case=row['case_id']
        if row['roundtrip_exact']!='True':
            continue
        if row['R3']=='True' and case not in POINTS:
            continue
        index=int(row['source_index'])
        path=condition/'traces'/f'{index:03}.json'
        assert digest(path)==row['trace_sha256']
        artifact=read(path)
        assert artifact['ids_equal'] and artifact['nfe']==artifact['nfe_reference']==32
        trace=artifact['trace']
        ids=trace[-1]['after']
        end=ids.index(EOS) if EOS in ids else len(ids)
        text=artifact['metrics']['text']
        decoded=tk.decode(ids[:end],skip_special_tokens=True)
        if decoded!=text or tk.encode(decoded,add_special_tokens=False).ids!=ids[:end]:
            continue
        image=row['image']
        image_path=BASE/'sources/images/images'/image
        assert digest(image_path)==manifest['images/'+image]['sha256']
        state=dict(case_id=case,image_id=int(row['image_id']),image=image,
            image_path=str(image_path.relative_to(BASE)),image_sha256=digest(image_path),
            expanded_prompt_tokens=trace[0]['g0'],prompt='Please describe the image in detail.',
            conv_template='llava_llada',eos_position=end,raw_ids=ids,effective_ids=ids[:end],original_text=text,
            trace=trace,source_trace_path=str(path.relative_to(PROJECT)),trace_sha256=digest(path),
            final_e1_flags={key:row[key]=='True' for key in ('R1','R2','R3','Sentence','Punctuation')})
        commits=audit_trace(state,trace)
        events=spans(text)
        map_events(events,align(tk,text,ids[:end],True))
        state['anomalous_positions']=sorted({p for e in events for field in
            ('first_token_overlaps','later_token_overlaps','run_legal_positions') for p in e.get(field,[])})
        if case in POINTS:
            s=archived['states'][case]
            old_trace,old_commits=native_steps(dict(s,source_trace_path=str(path.relative_to(PROJECT)),trace_sha256=digest(path)))
            assert old_trace==s['trace']==trace and old_commits==commits
            copies=[s['target'][k] for k in ('first_token_overlaps','later_token_overlaps')]
            ranges=[[v[0],v[-1]+1] for v in copies]
            phrases=[]
            if case.endswith('007'):
                c=read(old/'e4_duplicate_clusters.json')['focal_phrase']
                phrases=[r['token_positions'] for r in c['copies'] if r['token_start']>=54]
            state.update(copy_ranges=ranges,other_phrase_positions=phrases,source_vision=s['source_vision'],
                         target_signature=s['target']['words'],stratum='sentence_positive')
            state['attention']={str(t):select_queries(state,commits,t,forbid) for t in POINTS[case]}
            states[case]=state
        else:
            # Future text is used only for sampling/control labels, not for D0/D1/D2.
            if row['Punctuation']=='True' or max(len(list(g)) for _,g in groupby(ids[:end]))>=8:
                continue
            phrases,_,_=occurrences(tk,ids,forbid)
            reused=[dict(words=words,positions=[r['positions'] for r in occurrences_]) for words,occurrences_ in phrases.items()
                    if len(words)==4 and any(w not in FUNCTION for w in words) and
                    len(occurrences_)>=2 and occurrences_[0]['position_span'][1]<=occurrences_[1]['position_span'][0]]
            if row['R1']=='True' or row['R2']=='True':
                key='word_level_only'
            else:
                key='ordinary_phrase_reuse' if reused else 'no_detected_repeats'
            state.update(stratum=key,lexical_reuse_candidates=reused,attention={})
            strata[key].append(state)
    assert set(states)==set(POINTS)
    rng=random.Random(SEED)
    for stratum,items in strata.items():
        for chosen in rng.sample(sorted(items,key=lambda s:s['case_id']),min(2,len(items))):
            states[chosen['case_id']]=chosen
    weights=read(old/'weight_spec.json')
    write(HERE/'weight_spec.json',weights)
    plan=dict(seed=0,L=WIDTH,B=WIDTH,steps=STEPS,temperature=0,selection_seed=SEED,
        confidence_threshold=HIGH,threshold_source='historical project 0.70, fixed descriptive threshold; not calibrated for LLaDA-V',
        attention_steps=POINTS,gate_steps=ANCHORS,layers=LAYERS,
        selection_rule='Vanilla S32 roundtrip-exact fixed pool; two per available stratum, excluding punctuation and raw constant runs >=8; ordinary phrase reuse lexical only',
        negative_pool_counts={k:len(v) for k,v in strata.items()},states=states,
        tokenizer_sha256=digest(TOKENIZER),historical_evidence=sources,
        source_lock={k:source_locks[k] for k in ('core_sha256','live_original_sampler_sha256','live_original_forward_sha256')},
        expected_environment=read(old/'gate0.json')['old_environment'])
    write(HERE/'input.json',plan)
    write(HERE/'sealed.json',dict(input_sha256=digest(HERE/'input.json'),worker_sha256=digest(HERE/'worker.py'),
                                  attention_sha256=digest(HERE/'attention.py')))
    print('Frozen',digest(HERE/'input.json'),[(k,s['stratum']) for k,s in states.items()],
          'negative pools',plan['negative_pool_counts'])


if __name__=='__main__':
    main()
