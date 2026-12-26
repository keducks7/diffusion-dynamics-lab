"""EXP31: event-conditional, CPU-only retrospective screening on sealed TH0.90 paths."""
from collections import Counter,defaultdict
import csv,gzip,hashlib,json,math,random,sys
from pathlib import Path
from statistics import mean
H=Path(__file__).resolve().parent
R=H.parent
sys.path.insert(0,str(R/'EXP25-B'))
import replay as b
b.initialize()
MASK=b.MASK

def rows(p):
    with p.open() as f:return list(csv.DictReader(f))

def digest(blob):
    return hashlib.sha256(blob).hexdigest()

def avg(a):
    terms=[x for x in a if x is not None]
    return mean(terms) if terms else None

def packed(path, data):
    with gzip.open(path,'wt',compresslevel=4) as f:
        for row in data:f.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')

def exact_coords(r,k):
    return tuple(json.loads(r[k]))

def word_score(a,c):
    sa,sc=set(a),set(c)
    stop=set('the a an this it these there is was were are be to on in for at and of with by its their they she he which that image shows appears seems as background foreground visible as scene view overall'.split())
    return len((sa-sc)-stop),len((sc-sa)-stop)

def lookup_sparse(i, native,frames):
    if 'frames' not in native:return {}
    p=R/'EXP4_EXP6_COCO100/events'/f'{i}.gz'
    if not p.is_file():return {}
    with gzip.open(p,'rt') as f:doc=json.load(f)
    out={}
    for r in doc['uncertainty']:
        t,j=r['t'],r['q']
        value=r.get('margin_logit')
        if value is None or r.get('p_max') is None or t>len(frames):continue
        actual=frames[t-1].probability.get(j)
        if actual is not None and abs(r['p_max']-actual)<1e-5 and frames[t-1].before[j]==MASK:
            out[t,j]=value
    return out

def read_image(i, evidence,history):
    if i in history:
        n=history[i]
        assert n['original_sha256']==evidence['trace_sha256']
    else:
        p=b.ARCHIVE/'paths/C6'/f'{i}.json.gz';raw=p.read_bytes()
        assert digest(raw)==evidence['trace_sha256']
        n=json.loads(gzip.decompress(raw))
    assert n['image_id']==i and (n['L'],n['B'],n['tau'])==(256,32,.9)
    assert n['image_sha256']==evidence['image_sha256'] and n['ids']==evidence['ids']
    assert n['text']==evidence['text'] and n['nfe']==evidence['nfe']
    fs=list(b.read_frames(n))
    raw=n.get('frames',n.get('trace'))
    sparse=lookup_sparse(i,n,fs)
    entropy=[]; margins=[]
    for f,raw_frame in zip(fs,raw,strict=True):
        entropy.append(dict(zip(raw_frame['mask'],raw_frame['entropy'],strict=True)) if 'mask' in raw_frame else dict(raw_frame['entropy']))
        available={x['pos']:x['margin_logit'] for x in raw_frame.get('predictions',[]) if x.get('margin_logit') is not None}
        available.update({j:sparse[f.step,j] for j in f.probability if (f.step,j) in sparse})
        margins.append(available)
    return n,fs,entropy,margins

def decode_position(s,q):
    if q and all(s[j] in b.VOCAB_BYTES for j in q):
        return b.TOK.decode([s[j] for j in q],skip_special_tokens=False)
    return None

def visible(s):
    rendered=[]
    ids=[]
    def close():
        if ids:
            rendered.append(b.TOK.decode(ids,skip_special_tokens=False))
            ids.clear()
    for j in s:
        if j==b.EOT:
            break
        if j in b.VOCAB_BYTES:
            ids.append(j)
        else:
            close()
            if not rendered or rendered[-1]!=' ⟦MASK⟧ ':
                rendered.append(' ⟦MASK⟧ ')
    close()
    return ''.join(rendered)

def row_evidence(f,s,entropy,margins,ref,scope):
    selected=set(s.positions)
    mask={j for j in selected if f.before[j]==MASK}
    pending=sorted(mask)
    if not mask:return None
    assert all(f.before[j]==MASK or f.before[j]==f.virtual[j] for j in selected)
    eligible=sorted(mask&f.eligible)
    planned=sorted(mask&f.planned)
    bounds=sorted({j for j in s.boundary if f.before[j]==MASK})
    # Right punctuation is included in the sentence coordinates.
    per_pos=[[j,f.virtual[j],f.probability.get(j),entropy.get(j),margins.get(j)] for j in pending]
    written=[[j,f.written[j]] for j in planned]
    return dict(step=f.step,block=f.block+1,masks=pending,boundary_masks=bounds,
                eligible=eligible,planned=planned,actual_writes=written,all_writes=len(f.written),
                target_writes=sum(j in scope for j in f.written),
                full_interval_writable=mask<=f.eligible and set(bounds)<=f.eligible,
                stable_left_boundary=not bounds, fallback=f.fallback,
                whole_window_mask_count=f.before.count(MASK),
                mean_p=avg(x[2] for x in per_pos),entropy=avg(x[3] for x in per_pos),margin=avg(x[4] for x in per_pos),
                p_available=sum(x[2] is not None for x in per_pos),entropy_available=sum(x[3] is not None for x in per_pos),
                margin_available=sum(x[4] is not None for x in per_pos),position_evidence=per_pos)

def actual_commits(fs):
    return {p:(f.step,token) for f in fs for p,token in f.written.items()}

def episodes(z):
    intervals=[]
    for r in z:
        t=r['step']
        if intervals and intervals[-1][-1]+1==t:intervals[-1][-1]=t
        else:intervals.append([t,t])
    return intervals

def describe_writes(f,target,ref,fs):
    return dict(step=f.step,block=f.block+1,total=len(f.written),target=sum(j in target for j in f.written),
                reference=sum(j in ref for j in f.written),elsewhere=sum(j not in target and j not in ref for j in f.written),
                fallback=f.fallback,
                written_tokens=[[j,t,b.TOK.decode([t],skip_special_tokens=False)] for j,t in sorted(f.written.items())],
                next_block=fs[f.step].block+1 if f.step<len(fs) else None)

def screen_event(event,n,fs,en,mg,parses,commits):
    target=event['target_positions'];ref=event['reference_positions']
    lo,hi=target[0],target[-1]
    assert target==tuple(range(lo,hi+1))
    positions=set(target)
    first,cut,last=[event[k] for k in ('reference_complete','first_repeated_sentence','target_complete')]
    refsig=tuple(w.casefold() for w in b.WORD.findall(event['target_text']))
    assert max(commits[j][0] for j in ref)==first and max(commits[j][0] for j in target)==last
    raw_timeline=[];group={};late=set();end_evidence={}
    for f in fs[first:last]:
        t=f.step
        eot=f.virtual.index(b.EOT) if b.EOT in f.virtual else len(f.virtual)
        sents=parses[t-1]
        current=decode_position(f.virtual,target) if hi<eot else None
        candidates=[]
        repeated=None
        for s in sents:
            if s.positions==target and s.signature==refsig:
                repeated=row_evidence(f,s,en[t-1],mg[t-1],ref,positions)
                if repeated:end_evidence[t]=repeated
                continue
            if (s.positions[0]<lo or s.positions[-1]>hi or len(s.positions)/len(target)<.60
                    or s.signature==refsig):
                continue
            row=row_evidence(f,s,en[t-1],mg[t-1],ref,positions)
            if not row:continue
            key=(s.positions,s.signature)
            if t>=cut:
                late.add(key)
                continue
            compiled=group.setdefault(key,dict(identifier=digest((str(event['image_id'])+'|'+event['event_id']+'|'+str(key)).encode())[:18],
                image_id=event['image_id'],event_id=event['event_id'],word_signature=list(s.signature),
                positions=list(s.positions),text=s.text,grid='EXACT' if s.positions==target else 'CONTAINED',
                coverage=len(s.positions)/len(target),novel_words=word_score(s.signature,refsig)[0],
                removed_words=word_score(s.signature,refsig)[1],frames=[]))
            compiled['frames'].append(dict(row,decoded=s.text,
                        ids=[f.virtual[j] for j in s.positions],left_boundary=list(s.boundary)))
            candidates.append(compiled['identifier'])
        raw_timeline.append(dict(step=t,block=f.block+1,full_virtual_target=current,aligned_alternative_ids=candidates,
            target_masks=[j for j in target if f.before[j]==MASK],target_planned=sorted(positions&f.planned),
            target_actual=sorted(positions&f.written.keys()),full_frame_write_count=len(f.written),
            first_exact_repetition=(t==cut), full_repetition_this_frame=repeated is not None))
    proposals=[]
    for r in group.values():
        obs=r['frames']
        ep=episodes(obs)
        onset,finish=obs[0]['step'],obs[-1]['step']
        # Rank/review opportunities using only facts available at that occurrence.
        def actionable(q):return q['full_interval_writable'] and q['stable_left_boundary'] and q['step']<last
        q=max(obs,key=lambda x:(actionable(x),x['stable_left_boundary'],bool(x['eligible']),bool(x['planned']),
                                x['mean_p'] or 0,-x['step']))
        state=fs[q['step']-1]
        old_commits=[[p,t,v,int(v==q['ids'][k])] for k,p in enumerate(r['positions'])
                     if (t_v:=commits.get(p)) is not None for t,v in [t_v] if t>=q['step']]
        potential_remaining_steps=[x['step'] for x in obs if actionable(x)]
        r.update(first=onset,last=finish,observation_count=len(obs),episodes=ep,max_episode=max(y-x+1 for x,y in ep),
                 first_gap=ep[0][1]+1 if ep[0][1]+1<cut else None, disappears_before_repeat=finish+1<cut,
                 first_absent_after_last=finish+1,selected_step=q['step'],selection=q,
                 any_writable=any(x['eligible'] for x in obs),any_full_writable=any(actionable(x) for x in obs),
                 any_planned=any(x['planned'] for x in obs),
                 any_fully_planned=any(len(x['planned'])==len(x['masks']) and not x['boundary_masks'] for x in obs),
                 potential_writable_forwards=potential_remaining_steps,remaining_actual_after_selection=len(fs)-q['step'],
                 observed_actual_candidate_token_writes=sum(len(x['actual_writes']) for x in obs),
                 candidate_ids_final_writes_at_or_after_selected=old_commits,
                 context_before_selection=visible(state.before),
                 context_before_first=visible(fs[onset-1].before),
                 writes_before_first_disappearance=describe_writes(fs[ep[0][1]-1],positions,set(ref),fs),
                 writes_before_last_disappearance=describe_writes(fs[finish-1],positions,set(ref),fs),
                 repeat_first_prediction=end_evidence.get(cut),repeat_first_write=event['target_first_actual'],
                 repeat_complete=last,native_text=n['text'],source_sha=event['trace_sha256'])
        proposals.append(r)
    summary={k:v for k,v in event.items() if k not in ('signature',)}
    pre=[x for x in raw_timeline if x['step']<cut]
    summary.update(pre_virtual_frames=len(pre),raw_readable_frames=sum(x['full_virtual_target'] is not None for x in pre),
                   alternatives=len(proposals),exact_grid_alternatives=sum(r['grid']=='EXACT' for r in proposals),
                   legally_writable_alternatives=sum(r['any_full_writable'] for r in proposals),
                   planned_alternatives=sum(r['any_planned'] for r in proposals),
                   before_repeat_alternatives_with_lexical_novelty=sum(r['novel_words']>0 for r in proposals),
                   new_variants_after_repetition_first_visible=len(late-{(tuple(x['positions']),tuple(x['word_signature'])) for x in proposals}))
    return summary,proposals,dict(event_id=event['event_id'],image_id=event['image_id'],kind=event['kind'],frames=raw_timeline)

def score(r):
    return (r['any_full_writable'], r['grid']=='EXACT',bool(r['novel_words']),
            r['max_episode']>=2, r['selection']['stable_left_boundary'],
            min(r['novel_words'],6),r['any_planned'],r['selection']['mean_p'] or 0.)

def freeze(candidates,event_summary):
    event_map={r['event_id']:r for r in event_summary}
    by=defaultdict(list)
    for r in candidates:
        r['kind']=event_map[r['event_id']]['kind']
        if r['novel_words'] or r['removed_words']:
            by[r['kind'],r['image_id']].append(r)
    seed=310920
    rng=random.Random(seed)
    primary=defaultdict(list)
    pure=[]
    for (kind,i),rs in by.items():
        ranked=sorted(rs,key=score,reverse=True)
        if kind=='R3':
            primary['writable' if ranked[0]['any_full_writable'] else 'observed_only'].append((i,ranked))
        else:pure.append((i,ranked))
    picks=[]
    def choose(pool,limit,tag):
        rng.shuffle(pool)
        for i,z in sorted(pool,key=lambda v:score(v[1][0]),reverse=True)[:limit]:
            winner=z[0]
            r2=next((x for x in z[1:] if x['event_id']==winner['event_id'] and x['word_signature']!=winner['word_signature']
                     and x['novel_words']>0 and x['coverage']>=.68
                     and (x['any_full_writable'] or not winner['any_full_writable'])),None)
            # Two variants only for prioritized writable review, preserving other strata.
            opts=[winner]+([r2] if tag=='R3_WRITABLE' and r2 is not None else [])
            picks.append(dict(image_id=i,stratum=tag,available_lexically_distinct_candidates=len(z),
                              items=[x['identifier'] for x in opts]))
    choose(primary['writable'],16,'R3_WRITABLE')
    choose(primary['observed_only'],4,'R3_OBSERVED_ONLY')
    choose(pure,4,'PURE_SEMANTIC_CONTAINER')
    assert len({x['image_id'] for x in picks})==len(picks)<=30
    return dict(panel=picks,seed=seed,rule='at most 16 writable R3, 4 observed-only R3, 4 pure-semantic containers; deterministic lexical ranking before seeing images; freeze one event per image',gpu_forward=0)

def main():
    data={r['image_id']:r for r in b.read_jsonl(R/'EXP25-A/evidence/native_review_inputs.jsonl.gz') if r['config']=='C6'}
    assert len(data)==500
    with gzip.open(b.ARCHIVE/'C6_history.json.gz','rt') as f:history={x['image_id']:x for x in json.load(f)}
    source=rows(R/'EXP25-B/event_timeline.csv')
    byimg=defaultdict(list)
    for x in source:
        if x['config']!='C6':continue
        i=int(x['image_id'])
        byimg[i].append(dict(image_id=i,kind='R3',event_id=f"{i}:{x['target_char_start']}",target_text=x['target_text'],
           reference_text=x['reference_text'],reference_positions=exact_coords(x,'reference_positions'),
           target_positions=exact_coords(x,'target_positions'),reference_complete=int(x['reference_complete']),
           first_repeated_sentence=int(x['first_complete_virtual']),target_first_actual=int(x['first_actual']),
           target_complete=int(x['target_complete']),trace_sha256=x['trace_sha256'],source=x['trace_file']))
    assert len(byimg)==80 and sum(map(len,byimg.values()))==408
    pure_missing=[]
    pure_seen=set()
    for e in b.read_jsonl(R/'EXP25-A/sample_bank/pure_semantic.jsonl'):
        for path in e['per_trajectory']:
            if path['config']!='C6':continue
            i=path['image_id'];fr,to=path['reference'],path['target']
            key=(i,tuple(fr['chars']),tuple(to['chars']))
            if key in pure_seen:continue
            pure_seen.add(key)
            if fr['token_positions'] is None or to['token_positions'] is None:
                pure_missing.append(dict(image_id=i,reason='NO_TOKEN_MAPPING',fact=path['fact'],target_text=to['text']))
                continue
            byimg[i].append(dict(image_id=i,kind='PURE_SEMANTIC_CONTAINER',event_id=f"{i}:S:{fr['chars'][0]}:{to['chars'][0]}",
              target_text=to['text'],reference_text=fr['text'],reference_positions=tuple(fr['token_positions']),
              target_positions=tuple(to['token_positions']),reference_complete=fr['full_submit_forward'],
              target_complete=to['full_submit_forward'],fact=path['fact'],trace_sha256=path['trace_sha256'],
              source=path['trace_file']))
    all_events=[]; all_cands=[];time=[]
    for i,events in sorted(byimg.items()):
        n,fs,en,mg=read_image(i,data[i],history)
        par=[b.parse(f.virtual)[0] for f in fs]
        commit=actual_commits(fs)
        for e in events:
            if e['kind']=='PURE_SEMANTIC_CONTAINER':
                if e['reference_complete']>=e['target_complete']:
                    pure_missing.append(dict(image_id=i,reason='REFERENCE_CONTAINER_NOT_EARLIER',fact=e['fact'],target_text=e['target_text']));continue
                sig=tuple(w.casefold() for w in b.WORD.findall(e['target_text']))
                e['first_repeated_sentence']=next((f.step for f in fs[e['reference_complete']:e['target_complete']]
                if any(q.positions==e['target_positions'] and q.signature==sig for q in par[f.step-1])),None)
                if e['first_repeated_sentence'] is None:
                    pure_missing.append(dict(image_id=i,reason='NO_EXACT_TARGET_CONTAINER_HIT',fact=e['fact'],target_text=e['target_text']));continue
                e['target_first_actual']=min(commit[j][0] for j in e['target_positions'])
            s,p,r=screen_event(e,n,fs,en,mg,par,commit)
            s['image_sha256']=n['image_sha256']
            all_events.append(s);all_cands.extend(p);time.append(r)
    b.tables(H/'event_screen.csv',all_events)
    if pure_missing:b.tables(H/'pure_semantic_exclusions.csv',pure_missing)
    packed(H/'historical_candidates.jsonl.gz',all_cands)
    packed(H/'event_frame_screen.jsonl.gz',time)
    frozen=freeze(all_cands,all_events)
    (H/'frozen_panel.json').write_text(json.dumps(frozen,ensure_ascii=False,indent=2)+'\n')
    look={x['identifier']:x for x in all_cands}
    frozen_reports=[dict(look[k],review_stratum=p['stratum']) for p in frozen['panel'] for k in p['items']]
    packed(H/'frozen_evidence.jsonl.gz',frozen_reports)
    print('screened',len(all_events),'proposals',len(all_cands),'pure excluded',len(pure_missing),
          'frozen',len(frozen['panel']),'reviews',len(frozen_reports))
    for kind in ('R3','PURE_SEMANTIC_CONTAINER'):
        rr=[r for r in all_events if r['kind']==kind]
        n=len(rr);i=len({r['image_id'] for r in rr})
        print(kind,'events',n,'images',i,'any',sum(r['alternatives']>0 for r in rr),
              'writable',sum(r['legally_writable_alternatives']>0 for r in rr),'planned',sum(r['planned_alternatives']>0 for r in rr))
if __name__=='__main__':main()
