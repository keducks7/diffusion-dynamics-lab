"""Audit archived candidate evolution and seal E12 comparisons before any new inference."""
from collections import Counter
from csv import DictWriter
import itertools
import json
from pathlib import Path
import re
from statistics import mean

from read_traces import BASE,HERE,TK,MASK,EOS,SPECIAL,e1,ids_sha,sha,read,dec,observed,preview,load_traces

# Manually reviewed local constituents of the earliest archived qualifying
# frames. The selections use only these frames and prior context. Full-span
# output quality is evaluated separately, after the comparison is frozen.
PICKS={
    '022_sky_phrase':dict(forward=27,positions=[86,87],ordinary=None,phrase='striking contrast',
        why='Coherent adjective–noun constituent, with committed night sky as local context. Both slots are still MASK and naturally deferred.',
        class_='C',available_fact='The original visible description already mentions the dark sky and illuminated clock. The candidate describes a contrast, with no distinct verified new object.'),
    '066_reference':dict(forward=42,positions=[161,162,163],ordinary=[167,168,169],phrase='brush is positioned',
        why='Combines the committed subject prefix The toilet with current Top-1 into a subject and predicate. The ordinary phrase of the toilet is grammatical and disjoint but conditions on the same noun.',
        class_='C',available_fact='A complete, already visible sentence at the end describes the toilet brush on the right. The replacement is locally different, but the fact is already visible in the same input.'),
}
SOURCE_MANIFESTS={'E9-R':'e9r_manifest.json','E10':'e10_manifest.json','E11':'e11_manifest.json'}


def write(path,obj,frozen=False):
    path=HERE/path
    raw=json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+'\n'
    if frozen and path.exists():
        assert path.read_text()==raw
    else:
        path.write_text(raw)


def dump_csv(path,rows,default=('status',)):
    cols=list(dict.fromkeys(k for row in rows for k in row)) or list(default)
    with (HERE/path).open('w',newline='') as f:
        w=DictWriter(f,cols)
        w.writeheader()
        for row in rows:
            w.writerow({k:json.dumps(v,ensure_ascii=False,allow_nan=False) if isinstance(v,(list,dict)) else v for k,v in row.items()})


def words(text):
    return tuple(v.casefold() for v in re.findall(e1.WORD,text))


def committed_fragments(ids):
    return [dec(list(group)) for state,group in itertools.groupby(ids,lambda i:i in (MASK,EOS)) if not state]


def classification(a,f,text,scoped):
    label=a['label']; F=f['forward']
    plain=words(text)
    if not scoped:
        return 'NO_ACTIVE_TARGET','该步目标区已提交，只有其它区域仍在去噪。'
    if plain==words(dec([a['source_state'][j] for j in a['scope']])):
        return 'A','仍为原重复片段。'
    if label=='007_lane' and F>=21:
        return 'A','原位置模板仍在。lane 是此前设置的 Anchor，暂无可独立核实的新关系。'
    if label=='059_hold' and F>=35:
        return 'META_NONFACT','I will analyze 类元话语，句式可能完整，但不构成可执行的视觉修订候选。'
    if label=='022_phrase' and F>=26:
        return 'C','局部修饰语围绕画面深度或氛围，未增加独立可核实的新事实。'
    if label=='022_sentence' and F>=30:
        return 'D','局部蓝色天空为可核实的属性细化，当前可见描述已经提到暗天空。归档没有证据表明这是新的物体或关系。'
    if label=='022_sky_phrase' and F>=27:
        return 'C','局部夜空对比片段可读，原图支持其基本背景，未增加独立的新对象或命题。'
    if label=='022_sky_sentence' and F>=31:
        return 'C','已有夜空和剪影的局部短语，F31 仍有双逗号和未完成的前半句。'
    if label=='066_reference' and F>=42:
        return 'C','开头的马桶刷位置描述可读，全区后半部分可有重复虚词；右侧马桶刷已在本轮可见文本中。'
    if label=='066_ordinary' and 'silver can' in text:
        return 'B','部分句法可读，但同句仍重建原方位模板。silver can 的实体或关系没有在当前证据中独立核实。'
    if label=='055_full' and F>=63:
        return 'B','灰色屋顶短语局部可读，但更早可见内容已提到屋顶；句子带有 part on 错配。'
    if label=='069_hold' and F>=35:
        return 'C','局部中心位置模板可读，同一个状态中已经可见这项描述。不是独立新事实。'
    return 'B','当前目标拼接不完整、有句法问题或没有足够合法语义上下文。'


def lifetime(a):
    frames=a['frames']; scope=a['scope']; out=[]
    before=a['source_state']; final=a['arm']['final_ids']; table=[observed(f) for f in frames]
    for j in scope:
        first=table[0].get(j)
        if first is None:
            continue
        old=before[j]
        first_new=first['top1']!=old
        changed=next(((i,d[j]['top1']) for i,d in enumerate(table) if j in d and d[j]['top1']!=old),None)
        writei=next(i for i,f in enumerate(frames) if j in f['positions'])
        stay=rev=None
        if changed:
            q,v=changed
            stay=0
            for d in table[q:]:
                if j not in d or d[j]['top1']!=v:
                    break
                stay+=1
            rev=next((frames[i]['forward'] for i in range(q+1,len(frames))
                      if j in table[i] and table[i][j]['top1']==old),None)
        next_top=table[1][j]['top1'] if len(table)>1 and j in table[1] else None
        exact_next=(next_top==first['top1']) if first_new and next_top is not None else None
        carried=(frames[0]['after'][j]==first['top1'] if writei==0 else exact_next) if first_new else None
        out.append(dict(row_type='POSITION',trace=a['label'],case=a['case'],position=j,old_id=old,
            first_forward=frames[0]['forward'],first_frame_top1=first['top1'],first_frame_differs=first_new,
            first_changed_forward=frames[changed[0]]['forward'] if changed else None,first_changed_id=changed[1] if changed else None,
            consecutive_same_new_prediction_frames=stay,old_top1_returns_forward=rev,
            next_mask_top1=next_top,same_new_prediction_if_still_masked=exact_next,one_step_survival_including_commit=carried,
            commit_forward=frames[writei]['forward'],committed_id=frames[writei]['after'][j],final_id=final[j],
            first_new_id_matches_final=first['top1']==final[j] if first_new else None))
    changed=[r for r in out if r['first_frame_differs']]
    nextmask=[r for r in changed if r['same_new_prediction_if_still_masked'] is not None]
    carry=[r for r in changed if r['one_step_survival_including_commit'] is not None]
    nr=lambda y,z:sum(r[z] for r in y)
    out.insert(0,dict(row_type='TRACE',trace=a['label'],case=a['case'],first_forward=frames[0]['forward'],
        observed_positions=len(out),first_frame_changed=len(changed),
        pcr_next_mask_numerator=nr(nextmask,'same_new_prediction_if_still_masked'),pcr_next_mask_denominator=len(nextmask),
        pcr_next_mask=nr(nextmask,'same_new_prediction_if_still_masked')/len(nextmask) if nextmask else None,
        pcr_including_commit_numerator=nr(carry,'one_step_survival_including_commit'),pcr_including_commit_denominator=len(carry),
        pcr_including_commit=nr(carry,'one_step_survival_including_commit')/len(carry) if carry else None,
        same_first_changed_final_numerator=nr(changed,'first_new_id_matches_final'),same_first_changed_final_denominator=len(changed),
        same_first_changed_final=(nr(changed,'first_new_id_matches_final')/len(changed) if changed else None)))
    return out


def audit_sky(p10,a):
    stage='full_sentence' if a['label'].endswith('sentence') else 'full_phrase'
    p=next(s for s in p10['main'] if s['case']==a['case'] and s['stage']==stage)
    path=BASE/'E10/evidence/run'/f"{a['case']}_{stage}_B.json"
    z=read(path)
    x=p['initial_masked_state'].copy()
    x[p['position']]=p['anchor_ids']['B2']
    assert ids_sha(x)==z['states']['B2']['state_sha256']
    top=next(row for row in z['provisional'] if row['arm']=='B2')['target_provisional_sequence']
    rows=[]
    for f in a['frames']:
        differences=[j for j,(u,v) in enumerate(zip(x,f['before'],strict=True)) if u!=v]
        rows.append(dict(forward=f['forward'],same_full_input=not differences,
                         outside_target_differences=[j for j in differences if j not in a['scope']],
                         inside_target_differences=[j for j in differences if j in a['scope']],
                         hypothetical_top1_text=dec(top),
                         same_target_provisional_ids=top==[preview(f,a['scope'])[j] for j in a['scope']]))
    return rows


def legal_span(x,positions,observed_here,K):
    if len(positions)!=K or any(j not in observed_here or x[j] in SPECIAL for j in positions):
        return False
    if positions!=list(range(positions[0],positions[-1]+1)):
        return False
    # Check contiguous decoded context on both sides. The whole surrounding
    # provisional state need not be fully resolved because it still has masks.
    a,b=positions[0],positions[-1]+1
    if a==0 or b>=len(x)-1 or x[a-1] in SPECIAL or x[b] in SPECIAL:
        return False
    text=dec(x[a:b])
    if not text.startswith((' ','\n')) or not dec(x[b:b+1]).startswith((' ','\n','.',',',';',':','!','?')):
        return False
    return '\ufffd' not in text and TK.encode(text,add_special_tokens=False).ids==x[a:b] and len(words(text))>=2


def freeze(a):
    label=a['label']
    s=PICKS[label]
    idx=next(i for i,f in enumerate(a['frames']) if f['forward']==s['forward'])
    f=a['frames'][idx]; x=preview(f,a['scope']); pred=observed(f)
    span=s['positions']; K=len(span)
    assert K<=f['quota'] and legal_span(x,span,pred,K)
    assert dec([x[j] for j in span]).strip()==s['phrase']
    assert words(dec([x[j] for j in span]))!=words(dec([a['source_state'][j] for j in span]))
    assert set(span)-set(f['positions']) and not f.get('known_anchor') and not f.get('forced_anchor') and not f.get('held')
    isolate=f.get('isolated_before',[])
    assert not set(span)&set(isolate)
    pool=[j for j in sorted(pred) if j not in set(span+isolate) and pred[j]['top1'] not in SPECIAL]
    assert len(pool)>=K
    c=lambda j:pred[j]['top1_probability']
    key=lambda x:(sum(abs(cv-ctrl) for cv,ctrl in zip(sorted(map(c,span)),sorted(map(c,x)),strict=True)),x)
    b2=list(min(itertools.combinations(pool,K),key=key))
    ordinary=s['ordinary']
    if ordinary:
        assert lawful_ordinary(x,ordinary,pool,pred,K)
    remaining=f['quota']
    future=a['frames'][idx:]
    init=f['before']
    limit=a['arm']['logical_nfe']
    assert sum(r['quota'] for r in future)+len(isolate)==init.count(MASK)
    assert len(future)+f['forward']-1==limit
    m=a['meta']; orig=a['native_ids']
    if a['label']=='066_reference':
        geom=read(BASE/'E11/evidence/run'/f"{a['case']}_validation.json")['geometry']
    else:
        geom=read(BASE/'E10/evidence/run'/f"{a['case']}_full_phrase_B.json")['geometry']
    return dict(label=label,case=a['case'],forward=f['forward'],gen_len=len(init),limit=limit,remaining_forward=len(future),
                state=init,state_sha256=ids_sha(init),selected=span,selected_ids=[x[j] for j in span],candidate_class=s['class_'],
                phrase=s['phrase'],why=s['why'],visible_fact_note=s['available_fact'],target=a['scope'],reference=a['reference'],
                controls={'B0':[],'B1':span,'B2':b2,'B3':ordinary},ordinary_status='WEAK_ORDINARY_PP' if ordinary else 'NOT_RUN_NO_LEGAL_DISJOINT_SPAN',
                confidence_match_objective='Minimize sorted absolute Top-1 probability gaps with lexicographic coordinate ties.',
                top1_p_by_arm={k:[c(j) for j in v] if v is not None else None for k,v in {'B1':span,'B2':b2,'B3':ordinary}.items()},
                confidence_gap_mean_B2=key(tuple(b2))[0]/K,first_diag=pred,quota=[r['quota'] for r in future],
                archived_suffix=future,archived_final=a['arm']['final_ids'],native_ids=orig,old=a['source_state'],
                anchor=a['arm'].get('anchor'),isolated=isolate,archive_geometry=geom,
                # The removed reference IDs are archived in the unperturbed
                # state, independent of any observed continuation outcomes.
                restore=[[j,a['source_state'][j]] for j in isolate],
                archive=a['archive'],archive_sha256=a['archive_sha256'],
                **{k:m[k] for k in ('image','image_id','image_sha256','prompt','conv_template','expanded_prompt_tokens')})


def lawful_ordinary(x,span,pool,obs,K):
    return set(span)<=set(pool) and legal_span(x,span,obs,K)


def main():
    p10,p11,ts=load_traces()
    hist={}
    for name,f in SOURCE_MANIFESTS.items():
        p=BASE/name/f
        hist[name]=sha(p)
        manifest=read(p)
        for filename,h in manifest.get('deliverable_sha256',{}).items():
            assert sha(p.parent/filename)==h
        for filename,h in manifest.get('local_evidence_sha256',{}).items():
            assert sha(p.parent/'evidence'/filename)==h
    evo=[];persistence=[];sky={}
    for a in ts:
        if a['label'].startswith('022_sky_'):
            sky[a['label']]=audit_sky(p10,a)
        persistence+=lifetime(a)
        for i,f in enumerate(a['frames']):
            d=observed(f)
            projection=preview(f,a['scope'])
            filled=[projection[j] for j in a['scope']]
            text=dec(filled)
            cat,reason=classification(a,f,text,d)
            next_diag=observed(a['frames'][i+1]) if i+1<len(a['frames']) else {}
            prospective={k:q['top1'] for k,q in d.items()}
            next_target={p:q['top1'] for p,q in next_diag.items()}
            forced=f.get('known_anchor') or f.get('forced_anchor')
            evo.append(dict(trace=a['label'],case=a['case'],archive=a['archive'],forward=f['forward'],before_sha256=ids_sha(f['before']),
                input_token_ids=f['before'],committed_positions=[j for j,id in enumerate(f['before']) if id!=MASK],
                mask_positions=[j for j,id in enumerate(f['before']) if id==MASK],observed_target_MASK_positions=sorted(d),
                all_non_target_MASK_predictions='NOT_RECORDED_IN_SOURCE',target_preview_ids=filled,target_preview_text=text,
                candidate_class=cat,candidate_reason=reason,visible_context_fragments=committed_fragments(f['before']),
                planned_positions_under_archived_rules=f['positions'] if not forced else None,
                actual_commit_positions=f['positions'],actual_committed_ids=f['ids'],forced_anchor=forced,
                original_quota=f['quota'],archived_isolation=f.get('isolated_before'),
                explicit_restore=f.get('explicit_restore'),target_observed_topk=d,next_forward_target_top1=next_target,
                next_target_top1_changes={p:[v,next_target[p]] for p,v in prospective.items() if p in next_target and v!=next_target[p]},
                final_target_ids_for_offline_attribution=[a['arm']['final_ids'][j] for j in a['scope']]))
    dump_csv('e12_candidate_evolution.csv',evo)
    dump_csv('e12_prediction_persistence.csv',persistence)
    proposals=[freeze(a) for a in ts if a['label'] in PICKS]
    sealed='\n'.join(json.dumps(s,ensure_ascii=False,allow_nan=False,separators=(',',':')) for s in proposals)+'\n'
    path=HERE/'e12_frozen_proposals.jsonl'
    if path.exists(): assert path.read_text()==sealed
    else: path.write_text(sealed)
    plan=dict(states=proposals,seed=p10['seed'],environment=p10['environment'],source_lock=p10['source_lock'],
              tokenizer_sha256=p10['tokenizer_sha256'],source_manifests=hist,
              sky_state_equivalence=sky,source_traces=[{k:a[k] for k in ('label','archive','archive_sha256')} for a in ts],
              visual_novelty_boundary='One possible color refinement of the already described sky; neither sealed constituent introduces an independent verified visual fact.',
              candidate_cap=3,selection_rule='Inspect chronological frames on the two input contexts with prior sky and reference effects. Freeze the first qualifying coherent constituent with an altered selection and a legal disjoint control within quota. Keep two independent images; no third subgroup search.',
              prefill_policy='Same prompt embedding and computation receipt independently verified before changing commits.')
    write('plan.json',plan,True)
    write('seal.json',dict(plan_sha256=sha(HERE/'plan.json'),proposals_sha256=sha(path)),True)
    for s in proposals: print(s['label'],s['forward'],s['controls'],s['top1_p_by_arm'])
    print('frames',len(evo),'persistence rows',len(persistence))
    for r in persistence:
        if r['row_type']=='TRACE': print(r)
    for label,r in sky.items():
        print(label,'matches',sum(z['same_full_input'] for z in r),'closest',min(r,key=lambda z:len(z['outside_target_differences'])+len(z['inside_target_differences'])))


if __name__=='__main__':
    main()
