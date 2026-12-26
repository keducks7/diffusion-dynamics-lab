"""Freeze per-image Oracle events from the prior exact factual witnesses."""
import csv
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE=Path(__file__).resolve().parent
PRE=HERE.parent/'EXP13-A'
sys.path.insert(0,str(PRE))
from build import rows, TOK, MASK, EOT, aligned_annotations, sha, text_segments

data={r['image_id']:r for r in rows(PRE/'native_projection.jsonl.gz')}
witness={w['image_id']:w for w in rows(HERE.parent/'EXP7_EXP10_SEMANTIC/exp7/retrospective.jsonl')}
atoms=defaultdict(list)
for a in rows(HERE.parent/'EXP4_EXP6_COCO100/atomic_mentions.jsonl'):atoms[a['image_id']].append(a)
split=json.loads((PRE/'dataset_split.json').read_text())
test=set(split['test'])
held_seeds=(1,2,4)
revision='0.10 maximum per-position difference on original Top-1 confidence'

def plan_for(w,path):
    pos=set(w.get('positions') or [])
    ref=set(w.get('reference') or [])
    if w.get('status')!='MEASURED' or not pos or not ref:return 'MISSING_ALIGNMENT',None
    if w.get('visual')!='supported':return 'TARGET_FACT_VISUAL_SUPPORT_NOT_CONFIRMED',None
    if pos&ref or len(pos)!=max(pos)-min(pos)+1:return 'NONCONTIGUOUS_OR_SHARED',None
    review=aligned_annotations(path,atoms[w['image_id']])
    target_sentences=[(js,facts) for js,facts in review.items() if pos.issubset(js)]
    if len(target_sentences)!=1:return 'TARGET_SENTENCE_FACT_MAPPING_MISSING',None
    sentence, target_atoms=target_sentences[0]
    protected=[a['fact'] for a in target_atoms if a['novelty']=='first' and a['visual_status']=='supported']
    if protected:return 'MIXED_TARGET_REQUIRES_EXACT_PROTECTED_FACT_ALIGNMENT',None
    writes={j:f['t'] for f in path['frames'] for j,_ in f['writes']}
    current=[MASK]*256
    last=w['t_target']
    assert last==max(writes[j] for j in pos)
    candidates=[]
    failures=Counter()
    for f in path['frames']:
        t=f['t']
        if w['t_reference']<t<=last:
            original=dict(f['writes'])
            eligible=set(f['eligible'])
            selected=sorted(pos&eligible&original.keys())
            if selected and all(f['virtual'][j]==path['ids'][j] for j in pos) and not any(current[j]==MASK for j in ref):
                block=f['block']
                previous=sum(g['block']==block for g in path['frames'][:t-1])
                block_slots=32-previous
                available=sorted(eligible-pos-ref)
                # Draw from interchangeable actual writes so B and C both prevent a real write.
                stats={j:p for j,p,_ in f['stats']}
                choices={j:[k for k in available if k in original and original[k]!=EOT and abs(stats[k]-stats[j])<=.10] for j in selected}
                seed=int.from_bytes(hashlib.sha256(f'A2:{w["image_id"]}:{t}'.encode()).digest()[:8],'big')
                rng=random.Random(seed)
                rng_lists={j:rng.sample(choices[j],len(choices[j])) for j in selected}
                def assign(ordered,used):
                    if not ordered:return {}
                    j,*rest=ordered
                    for k in rng_lists[j]:
                        if k not in used:
                            sub=assign(rest,used|{k})
                            if sub is not None:return {j:k,**sub}
                    return None
                matched=assign(sorted(selected,key=lambda j:(len(choices[j]),j)),set())
                if matched is None:
                    failures['NO_CONFIDENCE_MATCHED_PLANNED_WRITE']+=1
                elif len(eligible)-len(selected)<4:
                    failures['INSUFFICIENT_DISTINCT_WRITABLE_ALTERNATIVES_FOR_HOLD4']+=1
                elif len(eligible)+4>block_slots:
                    failures['INSUFFICIENT_CONSERVATIVE_ACTIVE_BLOCK_BUDGET']+=1
                else:
                    indexed=path['frames'][last-1]
                    used_after=sum(g['block']==block for g in path['frames'][:last])
                    post_eligible=set(indexed['eligible'])-{j for j,_ in indexed['writes']}
                    post_ok=indexed['block']==block and len(post_eligible)+len(selected)<=32-used_after
                    candidates.append(dict(image_id=w['image_id'],split='test' if w['image_id'] in test else 'dev',
                        frame=t,block=block,prior_block_forwards=previous,remaining_nominal=(8-block)*32-previous,
                        source_sha=path['sha'],image_sha=path['image_sha'],state_sha=hashlib.sha256(json.dumps(current,separators=(',',':')).encode()).hexdigest(),
                        target_span=sorted(pos),reference_span=sorted(ref),target_token_ids=[path['ids'][j] for j in sorted(pos)],
                        fact=w['fact'],target_quote=w['target_quote'],reference_quote=w['reference_quote'],target_sentence=list(sentence),
                        reference_complete_at=w['t_reference'],first_observed=w['first'].get('active_virtual'),native_fact_complete_at=last,
                        target_pending=selected,matched=matched,confidence_differences={j:abs(stats[j]-stats[k]) for j,k in matched.items()},
                        active_writable=sorted(eligible),native_planned=f['writes'],hold_options=held_seeds,post_feasible=post_ok,
                        other_supported_facts=[dict(sentence_positions=list(js),facts=sorted({a['fact'] for a in aa if a['novelty']=='first' and a['visual_status']=='supported'})) for js,aa in review.items() if js!=sentence and any(a['novelty']=='first' and a['visual_status']=='supported' for a in aa)]))
        for j,v in f['writes']:current[j]=v
    if not candidates:return (';'.join(f'{k}={v}' for k,v in failures.items()) or 'NO_WRITABLE_PLANNED_INTERSECTION'),None
    return 'FROZEN_CPU_ELIGIBLE',candidates[0]

results=[]; frozen=[]
for i,w in sorted(witness.items()):
    status,row=plan_for(w,data[i])
    results.append(dict(image_id=i,status=status,split='test' if i in test else 'dev',target=w['fact'],frame=row['frame'] if row else '',post_feasible=row['post_feasible'] if row else ''))
    if row:frozen.append(row)
# Limit to one state per image and do not expand the historically defined witness source.
frozen.sort(key=lambda r:(r['split'], hashlib.sha256(f'A2-panel:{r["image_id"]}'.encode()).digest()))
frozen=frozen[:30]
smoke=[r['image_id'] for r in frozen if r['split']=='dev' and r['post_feasible']][:3]
with (HERE/'sample_selection.csv').open('w',newline='') as stream:
    out=csv.DictWriter(stream,fieldnames=list(results[0]));out.writeheader();out.writerows(results)
manifest=dict(source_sha=sha(PRE/'native_projection.jsonl.gz'),matching=revision,hold_development=[1,2,4],
              smoke_ids=smoke,cases=frozen)
(HERE/'frozen_panel.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
print(Counter(r['status'] for r in results))
print('Frozen',[(r['image_id'],r['split'],r['frame'],r['target_pending'],r['post_feasible']) for r in frozen])
