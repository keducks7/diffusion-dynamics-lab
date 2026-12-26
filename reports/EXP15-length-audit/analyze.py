"""EXP15 retrospective output, fact-order and stopping audit."""
import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

HERE=Path(__file__).resolve().parent
R=HERE.parent
ROOT=R.parent
STUDY=ROOT/'experiments/postcommit_remask_20261118'
EXP4=R/'EXP4_EXP6_COCO100'
EXP8=R/'EXP7_EXP10_SEMANTIC'
sys.path.insert(0,str(R/'EXP13-A'))
from build import EOT,MASK,TOK,content_metrics,rows,sha

def csv_rows(p):
    with p.open() as f:return list(csv.DictReader(f))

def save_csv(name,data):
    with (HERE/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)

def write_json(name,data):
    (HERE/name).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')

def eot_trim(ids):
    return ids[:ids.index(EOT)] if EOT in ids else ids

def strict_r3(text):
    fragment=re.compile(r'[^.!?。！？\n\r]+')
    terminal=re.compile(r'[.!?。！？]+')
    word=re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*")
    seen=set()
    positives=[]
    n=0
    for m in fragment.finditer(text):
        end=terminal.match(text,m.end())
        ws=tuple(word.findall(m.group().casefold()))
        if not end or len(ws)<4 or end.group().startswith('...'):
            continue
        if ws in seen:positives.append((m.start(),end.end()))
        seen.add(ws)
        n+=1
    return len(positives)>0 if n>=2 else None,positives[0] if positives else None

def config_length(name):
    return int(re.match(r'L(\d+)',name)[1])

def lexical(text):
    cm=content_metrics(text)
    r3,span=strict_r3(text)
    return dict(r1=cm['R1'] if cm['content_words'] else None,
                r2=cm['R2'] if cm['content_words'] else None,r3=r3)

def item(r):
    return Path(r['image']).name

def outcome(data):
    def entry(k):
        known=[r[k] for r in data if r[k] is not None]
        return [sum(known),len(known)]
    return {k:entry(k) for k in ('r1','r2','r3')}

history=csv_rows(EXP8/'exp8/history.csv')
archive_path=EXP8/'archive/final500_L512.jsonl'
final={x['marker']['arm']:x['rows'] for x in rows(archive_path)}
groups={}
for rec in history:
    name=rec['config']
    if rec['panel']=='final500' and config_length(name)==512:
        data=final[name.removeprefix('L512_B512_')]
    else:
        path=ROOT/rec['raw_source']
        assert rec['source_sha256']==sha(path)
        data=list(rows(path))
    assert len(data)==len({item(r) for r in data})==500
    groups[name]={item(r):r for r in data}
save_csv('a_historical_configurations.csv',[dict(**r,L=config_length(r['config']),
       B=int(re.search(r'_B(\d+)',r['config'])[1]),
       semantic_fact_labels='MISSING',eot_or_commit_visibility='OUTPUT_ONLY') for r in history])
pairs=[
 ('historical_B16_no_cache','L64_B16_vanilla','L128_B16_vanilla_remaining'),
 ('historical_B32_no_cache','L64_B32_vanilla','L128_B32_vanilla'),
 ('historical_B16_cache','L64_B16_cache','L128_B16_cache'),
 ('historical_B32_cache','L64_B32_cache','L128_B32_cache'),
 ('B_equals_L_cross_cohort_no_cache','L64_B64_vanilla_full500','L512_B512_Vanilla'),
 ('B_equals_L_cross_cohort_no_cache','L128_B128_vanilla','L512_B512_Vanilla'),
 ('B_equals_L_cross_cohort_cache','L64_B64_cache','L512_B512_Cache'),
 ('B_equals_L_cross_cohort_cache','L128_B128_cache','L512_B512_Cache'),
]
final_short=HERE/'sources/final500_64_128.jsonl'
if final_short.exists():
    imported=list(rows(final_short))
    assert len(imported)==10
    final_order=list(groups['L512_B512_Vanilla'])
    for group in imported:
        n,arm=group['length'],group['arm']
        assert [item(r) for r in group['rows']]==final_order
        groups[f'final500_L{n}_{arm}']={item(r):r for r in group['rows']}
    final_index=[]
    for arm in final:
        for l1,l2 in ((64,128),(64,512),(128,512)):
            right=f'final500_L{l2}_{arm}' if l2!=512 else f'L512_B512_{arm}'
            pairs.append(('final500_same_images_B_equals_L',f'final500_L{l1}_{arm}',right))
        for n in (64,128,512):
            data=list(groups[f'final500_L{n}_{arm}' if n!=512 else f'L512_B512_{arm}'].values())
            assert len(data)==500
            nfe=[r['nfe'] for r in data if type(r.get('nfe')) is int]
            final_index.append(dict(arm=arm,L=n,B=n,S=n,n=len(data),
                  nfe_n=len(nfe),mean_actual_nfe=mean(nfe) if nfe else None,
                  mean_length=mean(len(eot_trim(r['ids'])) for r in data),
                  **{k:f'{v[0]}/{v[1]}' for k,v in outcome([lexical(r['text']) for r in data]).items()}))
    save_csv('a_final500_full_panel.csv',final_index)
pair_rows=[]
for stratum,a,b in pairs:
    for image in sorted(groups[a].keys()&groups[b].keys()):
        ar,br=groups[a][image],groups[b][image]
        ai,bi=eot_trim(ar['ids']),eot_trim(br['ids'])
        common=min(len(ai),len(bi))
        p=lexical(TOK.decode(bi[:common],skip_special_tokens=True))
        pair_rows.append(dict(design=stratum,left=a,right=b,image=image,left_len=len(ai),
                              right_len=len(bi),prefix_len=common,
                              **{f'left_{k}':v for k,v in lexical(ar['text']).items()},
                              **{f'right_{k}':v for k,v in lexical(br['text']).items()},
                              **{f'offline_right_prefix_{k}':v for k,v in p.items()}))
save_csv('a_historical_pairs.csv',pair_rows)
ps=defaultdict(list)
for r in pair_rows:ps[(r['design'],r['left'],r['right'])].append(r)
summ=[]
for (design,a,b),rr in ps.items():
    itemrow=dict(design=design,left=a,right=b,pairs=len(rr))
    for k in ('r1','r2','r3'):
        for side in ('left','right'):
            values=[r[side+'_'+k] for r in rr if r[side+'_'+k] is not None]
            itemrow[k+'_'+side]=f'{sum(values)}/{len(values)}'
        paired=[(r['left_'+k],r['right_'+k]) for r in rr if r['left_'+k] is not None and r['right_'+k] is not None]
        itemrow[k+'_paired_neg_pos']=sum(not a and b for a,b in paired)
        itemrow[k+'_paired_pos_neg']=sum(a and not b for a,b in paired)
        itemrow[k+'_prefix_positive']=sum(r['offline_right_prefix_'+k] is True for r in rr)
        itemrow[k+'_prefix_evaluable']=sum(r['offline_right_prefix_'+k] is not None for r in rr)
    summ.append(itemrow)
save_csv('a_historical_pair_summary.csv',summ)

l0=csv_rows(STUDY/'L0/l0_semantic_capacity.csv')
save_csv('a_e8_l0_paired_fact_metrics.csv',[{k:r[k] for k in (
    'image_id','condition','L','B','S','actual_nfe','effective_length','supported_frozen_facts',
    'frozen_correct_facts_per100_effective_tokens','confirmed_claim_mentions','repeated_confirmed_mentions',
    'confirmed_redundancy_fraction','erroneous_mentions','unsupported_mentions','word_r1_present',
    'word_r2_present','formal_r3_present','r3_evaluable','fact_support_sentences_timed',
    'fact_support_sentences_total')} for r in l0])

native_path=R/'EXP13-A/native_projection.jsonl.gz'
sources={r['image_id']:r for r in rows(native_path)}
path_commit={r['image_id']:r for r in rows(EXP4/'paths.jsonl.gz') if r['config']=='block32_threshold_090'}
assert set(sources)==set(path_commit)
split=json.loads((R/'EXP13-A/dataset_split.json').read_text())
source_split={i:k for k in ('dev','test') for i in split[k]}
reviews={int(r['image_id']):r for r in csv_rows(EXP4/'output_review.csv')}
facts=defaultdict(list)
for r in rows(EXP4/'atomic_mentions.jsonl'):facts[r['image_id']].append(r)

def state_history(frames,start_len=256):
    state=[MASK]*start_len
    commits={}
    audit=[]
    for idx,f in enumerate(frames,1):
        stop=state.index(EOT) if EOT in state else start_len
        for j,t in f['writes']:
            assert state[j]==MASK
            assert j<stop and j//32==f['block']
            commits[j]=(idx,t)
            state[j]=t
        end=state.index(EOT) if EOT in state else start_len
        prefix=next((j for j,t in enumerate(state[:end]) if t==MASK),end)
        audit.append(dict(forward=idx,contiguous_committed_prefix=prefix,
                          mask_in_prefix=state[:end].count(MASK),eot_positions=[j for j,t in enumerate(state) if t==EOT]))
    return state,commits,audit

inventory=[]
timelines={}
b_summary=[]
stops=[]
c_native=[]
for image,path in sources.items():
    old=path_commit[image]
    txt=path['text']
    assert old['ids']==path['ids'] and old['text']==txt
    ids=path['ids']
    enc=TOK.encode(txt,add_special_tokens=False)
    roundtrip=enc.ids==ids
    state,commit,audit=state_history(path['frames'])
    assert state==path['raw_ids'] and eot_trim(state)==ids and len(audit)==old['nfe']
    image_events=[]
    for atom in facts[image]:
        lo,hi=atom['char_start'],atom['char_end']
        char_ok=txt[lo:hi].strip()==atom['context'].strip()
        mapped=[j for j,(start,end) in enumerate(enc.offsets) if start<end and start<hi and end>lo] if roundtrip and char_ok else []
        if mapped and TOK.decode([ids[j] for j in mapped],skip_special_tokens=False).strip()!=atom['context'].strip():
            mapped=[]
        event=dict(image_id=image,split=source_split[image],fact=atom['fact'],visual_status=atom['visual_status'],
                   narrative_novelty=atom['novelty'],context=atom['context'],char_start=lo,char_end=hi,
                   sentence_support_token_positions=mapped,token_start=mapped[0] if mapped else None,
                   token_end=mapped[-1]+1 if mapped else None,
                   first_support_token_forward=min(commit[j][0] for j in mapped) if mapped else None,
                   sentence_support_complete_forward=max(commit[j][0] for j in mapped) if mapped else None,
                   span_method='supporting_sentence_upper_bound' if mapped else 'MISSING')
        image_events.append(event)
        inventory.append(event)
    timings=[e for e in image_events if e['token_end'] is not None and e['visual_status']!='necessary']
    supported=[e for e in image_events if e['visual_status']=='supported']
    timed_support=[e for e in timings if e['visual_status']=='supported']
    all_unique={e['fact'] for e in supported}
    byorder={}
    # End of the supporting sentence is the conservative availability coordinate.
    for axis,key,extent,step in [('token','token_end',len(ids),32),
                                 ('commit','sentence_support_complete_forward',len(audit),32)]:
        previous=set()
        series=[]
        for edge in [*range(step,extent,step),extent]:
            completed=[e for e in timed_support if e[key]<=edge]
            know={e['fact'] for e in completed}
            now={e['fact'] for e in timed_support if (series[-1]['edge'] if series else 0)<e[key]<=edge}
            old_count=series[-1]['cumulative_supported_mentions'] if series else 0
            window_mentions=len(completed)-old_count
            new=len(know-previous)
            series.append(dict(edge=edge,new_supported=new,repeat_supported=window_mentions-new,
                               cumulative_supported_unique=len(know),cumulative_supported_mentions=len(completed),
                               cumulative_supported_repeats=len(completed)-len(know),window_mentions=window_mentions,
                               local_supported_redundancy=(window_mentions-new)/window_mentions if window_mentions else None,
                               rementioned_existing_types=len(now&previous)))
            previous=know
        byorder[axis]=series
    timelines[image]=byorder
    rep=[e for e in supported if e['narrative_novelty']=='repeat']
    rep_coords=[e['token_end'] for e in rep if e['token_end'] is not None]
    byfact=defaultdict(list)
    for e in timed_support: byfact[e['fact']].append(e['sentence_support_complete_forward'])
    repeat_order_differences=0
    for e in timed_support:
        if e['narrative_novelty']=='repeat' and e['sentence_support_complete_forward']==min(byfact[e['fact']]):
            narrative_first=[f for f in timed_support if f['fact']==e['fact'] and f['narrative_novelty']=='first']
            repeat_order_differences+=bool(narrative_first and min(f['sentence_support_complete_forward'] for f in narrative_first)>e['sentence_support_complete_forward'])
    verifiable=sorted({e['fact'] for e in image_events if e['visual_status']=='supported'})
    b_summary.append(dict(image_id=image,split=source_split[image],source_category=reviews[image]['category'],
                          nfe=len(audit),length=len(ids),sentence_offset_roundtrip=roundtrip,
                          supported_unique=len(verifiable),supported_mentions=len(supported),
                          supported_repeat_mentions=len(rep),supported_mapping=len(timed_support),
                          required_transitions=sum(e['visual_status']=='necessary' for e in image_events),
                          contradicted_mentions=sum(e['visual_status']=='contradicted' for e in image_events),
                          supported_unique_per100_tokens=100*len(verifiable)/len(ids),
                          first_repeat_support_sentence_end=min(rep_coords,default=None),
                          narrative_repeat_completed_before_narrative_first=repeat_order_differences,
                          **lexical(txt)))
    o=[a for a in audit if a['eot_positions']]
    ef=o[0] if o else None
    epos=ef['eot_positions'][0] if ef else None
    eot_ob=old['commits'].get(str(epos))
    assert eot_ob is None or eot_ob[1]==EOT
    c_native.append(dict(image_id=image,nfe=len(audit),length=len(ids),first_predicted_terminal=
                  next((f['t'] for f in path['frames'] if f['virtual'][-1]==EOT),None),
                  first_eot_commit=ef['forward'] if ef else None,first_eot_position=epos,
                  mask_before_stop_after_first_eot=ef['mask_in_prefix'] if ef else None,
                  last_active_block_first_forward=next(f['t'] for f in path['frames'] if f['block']==7),
                  eot_p_at_actual_commit=eot_ob[2] if eot_ob else None,
                  non_top_eot_ranks='MISSING'))

with (HERE/'b_fact_timeline.jsonl').open('w') as f:
    for row in inventory:f.write(json.dumps(row,ensure_ascii=False)+'\n')
save_csv('b_per_image.csv',b_summary)
write_json('b_time_curves.json',timelines)
save_csv('c_native_eot.csv',c_native)

# Explore candidates on development only. Maximize development opportunities
# retaining all supported facts. A zero-trigger candidate is kept visible.
def assess(axis,w,minimum,selected):
    evaluations=[]
    key='token_end' if axis=='token' else 'sentence_support_complete_forward'
    for r in selected:
        image=r['image_id']
        annotated=[e for e in facts_by_image[image] if e['visual_status']=='supported']
        if not annotated or any(e[key] is None for e in annotated):
            records=dict(status='MISSING',position=None,lost_unique=None,tail_redundant=None)
        else:
            extent=r['length'] if axis=='token' else r['nfe']
            total={e['fact'] for e in annotated}
            found=None
            for t in range(w,extent-w+1,w):
                start={e['fact'] for e in annotated if e[key]<=t-w}
                now={e['fact'] for e in annotated if e[key]<=t}
                if (len(start)>=minimum and now==start and
                    any(t-w<e[key]<=t for e in annotated)):
                    found=(t,now)
                    break
            if found is None:
                records=dict(status='NO_TRIGGER',position=None,lost_unique=0,tail_redundant=None)
            else:
                t,now=found
                tail=[e for e in annotated if e[key]>t]
                records=dict(status='TRIGGER',position=t,lost_unique=len(total-now),
                             tail_redundant=sum(e['fact'] in now for e in tail),
                             tail_mentions=len(tail),total_unique=len(total))
        evaluations.append(dict(image_id=image,split=r['split'],axis=axis,window=w,min_prior_facts=minimum,
                                **{k:records.get(k) for k in ('status','position','lost_unique','tail_redundant','tail_mentions','total_unique')}))
    return evaluations

facts_by_image=defaultdict(list)
for event in inventory:facts_by_image[event['image_id']].append(event)
dev=[r for r in b_summary if r['split']=='dev']
test=[r for r in b_summary if r['split']=='test']
choices=[]
for axis in ('token','commit'):
    rules=[]
    for w in (16,32,48):
        for m in (3,5):
            rr=assess(axis,w,m,dev)
            tr=[r for r in rr if r['status']=='TRIGGER']
            safe=sum(q['lost_unique']==0 and q['tail_redundant']>0 for q in tr)
            unsafe=sum(q['lost_unique']>0 for q in tr)
            rules.append(dict(axis=axis,window=w,min_prior_facts=m,safe_positive_tail=safe,unsafe=unsafe,triggers=len(tr)))
    choices.extend(rules)
    winner=min(rules,key=lambda q:(-q['safe_positive_tail'],q['unsafe'], -q['window'],-q['min_prior_facts']))
    w,m=winner['window'],winner['min_prior_facts']
    stops.extend(assess(axis,w,m,dev)+assess(axis,w,m,test))
save_csv('b_development_rule_selection.csv',choices)
save_csv('b_frozen_stop_test.csv',stops)

c_rewrites=[]
for ph in ('p1_dev','p1_test'):
    for r in rows(R/'EXP14-P/evidence'/f'{ph}_latest.jsonl'):
        if r['status']!='MEASURED':continue
        frames=r['trace']
        state,commits,audit=state_history(frames)
        assert eot_trim(state)==r['ids']
        all_eot=[(j,fr) for j,(fr,tok) in commits.items() if tok==EOT]
        first=all_eot[0] if all_eot else (None,None)
        c_rewrites.append(dict(image_id=r['image_id'],split=r['split'],arm=r['arm'],nfe=r['nfe'],
                               length=r['visible_tokens'],first_eot_position=first[0],first_eot_forward=first[1],
                               first_forward_in_last_block=next(f['t'] for f in frames if f['block']==7),
                               remaining_body_masks_after_first_eot=audit[first[1]-1]['mask_in_prefix'] if first[1] else None,
                               eot_prob_any_mask='MISSING',eot_rank_any_mask='MISSING'))
assert len(c_rewrites)==140
save_csv('c_exp14_eot.csv',c_rewrites)
write_json('manifest.json',dict(historical_configs=len(groups),native_annotated_images=len(sources),
        audited_exp14_runs=len(c_rewrites),new_gpu_forwards=0,
        assets={str(p.relative_to(ROOT)):sha(p) for p in (native_path,EXP4/'paths.jsonl.gz',EXP4/'atomic_mentions.jsonl',
            EXP8/'exp8/history.csv',archive_path,STUDY/'E8/e8_length_generation.jsonl',STUDY/'L0/l0_semantic_capacity.csv',
            STUDY/'L0/l0_eos_timeline.csv',R/'EXP13-A/dataset_split.json',
            R/'EXP14-P/evidence/p1_dev_latest.jsonl',R/'EXP14-P/evidence/p1_test_latest.jsonl')}))
