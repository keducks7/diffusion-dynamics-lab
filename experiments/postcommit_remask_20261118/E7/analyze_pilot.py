"""Verify GPU trajectories and generate structured and control comparisons."""
import base64
from collections import Counter
from hashlib import sha256
import html
import json
import sys

from prepare import HERE, BASE, TK, SPECIAL, MASK, EOS, e1, csv_out, read, save, sha, detect
sys.path.insert(0,str(BASE/'e2b'))
from judgment import assess
from native import matching_anchor

PLAN=read(HERE/'plan.json')
ARMS=('A_native','B_structured_t2m','C_normal_t2m','D_target_t2m')
REFERENCE='D_target_t2m'

def field_sha(value):
    return sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def verify(s,name,branch):
    t=s['forward']
    spec=s['e7']
    trace=branch['trace']
    assert t+len(trace)==33 and branch['logical_generation_nfe']==32
    tracked=(spec['structured']['positions'] if name==ARMS[1] else spec['normal']['positions']
             if name==ARMS[2] else [s['i']] if name==REFERENCE else [])
    quotas=spec['quota'] if name in ARMS[1:3] else ([5]+[4]*(31-t) if name==REFERENCE else [4]*(32-t))
    assert [f['quota'] for f in trace]==[4]+quotas
    expected=s['before'].copy()
    for index,f in enumerate(trace):
        assert f['forward']==t+index and f['before']==expected
        ids=f['before'].copy()
        n=f['quota']
        assert len(set(f['positions']))==len(f['proposed'])==n
        for pos,token in zip(f['positions'],f['proposed'],strict=True):
            assert ids[pos]==MASK and pos<127 and token not in SPECIAL and token==f['policy_top1'][pos]
            ids[pos]=token
        assert f['after_commit']==ids
        if index==0:
            assert ids==s['after']
            assert f.get('remask_positions',[])==([] if name==REFERENCE else tracked)
            for pos in tracked:
                assert ids[pos] not in SPECIAL
                ids[pos]=MASK
        assert ids==f['after'] and f['mask_remaining']==ids.count(MASK) and ids.index(EOS)==127
        expected=ids
    assert expected==branch['final_ids'] and MASK not in expected
    return tracked

def timeline(s,name,branch,watched,native):
    t=s['forward']
    remembered={i:s['after'][i] for i in watched}
    target=set(s['target']['first_legal_positions']+s['target']['later_legal_positions'])
    out=[]
    for f,n in zip(branch['trace'],native['trace'],strict=True):
        forward=f['forward']
        observed=f.get('watched_original_id_probabilities',{})
        for p in watched:
            value=observed.get(str(p))
            if forward>t and f['before'][p]==MASK and name in ARMS[1:3]:
                assert 0<=value<=1,(name,forward,p)
            elif name in ARMS[1:3]:
                assert value is None
        old_event=detect(TK,f['after'],SPECIAL)[0]
        sentences=[e for e in old_event if e['kind']=='Sentence_R3']
        mask_changed=[p for p in sorted(target) if n['before'][p]==f['before'][p]==MASK and
                      n['policy_top1'][p]!=f['policy_top1'][p]]
        changed_lexical=[]
        retained_differences=[]
        for p in sorted(target):
            a=f['policy_top1'][p] if f['before'][p]==MASK else f['before'][p]
            b=n['policy_top1'][p] if n['before'][p]==MASK else n['before'][p]
            if a!=b:changed_lexical.append(p)
            if f['after'][p]!=n['after'][p]:retained_differences.append(p)
        tracked=[dict(position=p,old_id=remembered[p],input_is_mask=f['before'][p]==MASK,
                     original_token_probability=observed.get(str(p)),
                     selected_id=f['policy_top1'][p] if f['before'][p]==MASK else None,
                     selected_probability=f['policy_confidence'][p] if f['before'][p]==MASK else None,
                     predicted_original=(f['policy_top1'][p]==remembered[p] if f['before'][p]==MASK else None),
                     actual_commit=p in f['positions'],actual_retained_id=f['after'][p])
                 for p in watched]
        out.append(dict(forward=forward,tracked=tracked,quota=f['quota'],mask_remaining=f['mask_remaining'],
            target_common_mask_prediction_changes=mask_changed,target_resolved_prediction_changes=changed_lexical,
            target_retained_state_changes=retained_differences,
            target_full_visible=any(matching_anchor(e,s['target']) for e in sentences),
            formal_sentence_pairs=sentences,formal_counts=dict(Counter(e['kind'] for e in old_event)),
            all_masks=f['mask_input'],planned_positions=f['unmodified_positions'],actual_positions=f['positions'],
            forward_seconds=f['forward_seconds']))
    return out

def verdict(s,arm,quality,branch,watched,observations):
    ids=branch['final_ids']
    base=s['original_ids']
    original=ids==base
    review=quality.get(s['case'],{}).get(field_sha(ids))
    if original:
        review=dict(syntax='相同 IDs',visual='与原文相同',information_loss=False,note='逐 ID 相同，原生事实遗漏与原句法问题仍在。')
    if review is None:
        review=dict(syntax='待审阅',visual='待审阅',information_loss=None,note='')
    text=TK.decode(ids[:127],skip_special_tokens=True)
    diff=assess(TK,dict(eos_position=127,original_text=s['original_text'],events=s['events'],target=s['target']),
                dict(raw_ids_after=ids,metrics_after={'text':text}))
    now=detect(TK,ids,SPECIAL)[0]
    old=detect(TK,base,SPECIAL)[0]
    target_present=any(e['kind']=='Sentence_R3' and matching_anchor(e,s['target']) for e in now)
    if target_present:
        assert diff['target_sentence_repeat_eliminated'] is not True
    removed=False if target_present else diff['target_sentence_repeat_eliminated']
    new_full=[e for e in now if e['kind']=='Sentence_R3' and not any(
        b['kind']=='Sentence_R3' and b['words']==e['words'] and set(b['first'])&set(e['first']) and
        set(b['second'])&set(e['second']) for b in old)]
    active=any(diff[x] is True for x in ('new_r1','new_r2','new_r3','new_punctuation_repeat','same_sentence_repeat_relocated'))
    if removed is False or active or new_full or review['information_loss'] is True or review['syntax']=='退化':
        result='NO_EFFECTIVE_REPAIR'
    elif removed is None or review['information_loss'] is None or any(diff[x] is None for x in (
          'new_r1','new_r2','new_r3','new_punctuation_repeat','same_sentence_repeat_relocated')):
        result='UNRESOLVED'
    else:
        result='EXPLORATORY_SUCCESS'
    changes=[i for i,(a,b) in enumerate(zip(base,ids,strict=True)) if a!=b]
    target_pos=set(s['target']['first_legal_positions']+s['target']['later_legal_positions'])
    r=e1.content_metrics(text)
    recovery={}
    for pos in watched:
        found=[(f['forward'],x) for f in observations if f['forward']>s['forward']
               for x in f['tracked'] if x['position']==pos]
        recovery[str(pos)]=dict(orig=s['after'][pos],result=ids[pos],
            first_original_top1=next((t for t,x in found if x['predicted_original']),None),
            first_frame_probability=found[0][1]['original_token_probability'] if found else None,
            actual_commit=next((t for t,x in found if x['actual_commit']),None))
    actual=0 if arm==REFERENCE else branch['new_model_forwards']
    return dict(case=s['case'],arm=arm,k=len(watched),positions=watched,effective_repair=result,
        target_r3_eliminated=removed,target_full_forward=next((f['forward'] for f in observations if f['target_full_visible']),None),
        formal_r3_pairs=sum(e['kind']=='Sentence_R3' for e in now),new_formal_r3_pairs=len(new_full),
        formal_r3_events=[e for e in now if e['kind']=='Sentence_R3'],new_formal_r3=new_full,
        global_r1=r['R1'],global_r2=r['R2'],global_r3=r['R3'],global_r3_free=diff['global_r3_free'],
        new_r1=diff['new_r1'],new_r2=diff['new_r2'], new_r3=diff['new_r3'],
        new_punctuation=diff['new_punctuation_repeat'],relocated=diff['same_sentence_repeat_relocated'],
        word_count_change=diff['word_count_change'],roundtrip=diff['after_roundtrip_exact'],
        eos=ids.index(EOS),effective_length=ids.index(EOS),remaining_mask=ids.count(MASK),
        changes=changes,target_changed_positions=sorted(set(changes)&target_pos),
        remasked_ids_restored=sum(ids[p]==s['after'][p] for p in watched),remask_recovery=recovery,
        peak_target_common_mask_changes=max(len(f['target_common_mask_prediction_changes']) for f in observations),
        quality=review,logical_generation_nfe=32,new_gpu_forwards=actual,new_diagnostic_forwards=0,
        archived_source_forwards=branch['new_model_forwards'] if arm==REFERENCE else None,
        shared_trigger_forward=arm in ARMS[1:3],forward_seconds=branch['per_forward_seconds'],
        continuation_wall_seconds=branch.get('continuation_wall_seconds'),output_sha256=field_sha(ids),
        image=s['image'],text=text)

def html_review(states,rows):
    page=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>E7 图文质量审阅</title>',
          '<style>body{font:16px system-ui;max-width:980px;margin:2rem auto;padding:0 1rem}img{width:min(100%,640px)}'
          'article{border:1px solid #bbb;padding:1rem;margin:1rem 0}.body{white-space:pre-wrap}</style>',
          '<h1>E7 图文质量审阅</h1><p>以最终 IDs 去重。展开条目可看到分支和助手定性审阅结果。</p>']
    for s in states:
        case=s['case']
        jpg=BASE/'sources/images/images'/s['image']
        assert sha(jpg)==s['image_sha256']
        data=base64.b64encode(jpg.read_bytes()).decode('ascii')
        page.append(f'<h2>{html.escape(case)}</h2><img src="data:image/jpeg;base64,{data}" alt="{html.escape(s["image"])}">')
        by={}
        for r in rows:
            if r['case']==case:by.setdefault(r['output_sha256'],[]).append(r)
        for key,items in sorted(by.items()):
            r=items[0]
            roles=', '.join(x['arm'] for x in items)
            note=r['quality']
            page.append(f'<article><h3>候选 {key[:10]}</h3><p class="body">{html.escape(r["text"])}</p>'
                        f'<details><summary>显示分支与审阅</summary><p>{html.escape(roles)}</p>'
                        f'<p>{html.escape(note["note"])}</p></details></article>')
    (HERE/'e7_quality_review.html').write_text('\n'.join(page+['</html>'])+'\n')

def main(quality_path):
    raw=[json.loads(line) for line in (BASE/'E5-F/e5f_interventions.jsonl').read_text().splitlines()]
    old={(row['summary']['case'],row['summary']['arm']):row for row in raw}
    assert sha(BASE/'E5-F/e5f_interventions.jsonl')==read(BASE/'E6/plan.json')['e5f_trajectories_sha256']
    assert sha(HERE/'plan.json')==read(HERE/'seal.json')['plan_sha256']
    quality=read(quality_path) if quality_path.exists() else {}
    outcomes=[]
    records=[]
    execution={}
    for s in PLAN['states']:
        gpu=2 if s['case'].endswith('022') else 4
        root=HERE/f'gpu{gpu}'
        run=root/'run'
        launcher=read(root/'launcher_state.json')
        validation=read(run/'validation.json')
        assert launcher['stage']=='complete' and launcher['returncode']==0 and validation['native_exact']
        complete=read(run/'complete.json')
        nl=s['e7']['remaining_nfe']
        assert complete['gpu_forwards']==1+3*nl and complete['diagnostic_forwards']==0
        assert validation['state_sha256']==s['before_sha256'] and validation['same_native_commit']
        native=read(run/(ARMS[0]+'.json'))
        assert native['final_ids']==s['original_ids'] and native['new_model_forwards']==nl+1
        for name in ARMS:
            branch=old[s['case'],name]['trace'] if name==REFERENCE else read(run/(name+'.json'))
            watched=verify(s,name,branch)
            obs=timeline(s,name,branch,watched,native)
            summary=verdict(s,name,quality,branch,watched,obs)
            outcomes.append(summary)
            records.append(dict(case=s['case'],arm=name,summary=summary,timeline=obs,raw_trace=branch['trace'],
                                source='E5-F archived K1' if name==REFERENCE else f'gpu{gpu}/run/{name}.json'))
        execution[s['case']]=dict(gpu=gpu,**complete,archive_native_validated=True,
            max_native_probability_abs_delta=max(r['probability_abs_gap'] for r in validation['comparisons']))
    assert sum(r['new_gpu_forwards'] for r in outcomes)==sum(r['gpu_forwards'] for r in execution.values())==71
    csv_out('e7_repair_comparison.csv',outcomes)
    (HERE/'e7_interventions.jsonl').write_text(''.join(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n' for record in records))
    html_review(PLAN['states'],outcomes)
    save('pilot_audit.json',dict(execution=execution,outcomes=outcomes))
    for x in outcomes:
        print(x['case'],x['arm'],x['effective_repair'],x['target_r3_eliminated'],x['formal_r3_pairs'],
              x['new_formal_r3_pairs'],x['remasked_ids_restored'],x['target_full_forward'],x['output_sha256'])

if __name__=='__main__':
    main(HERE/'quality_notes.json')
