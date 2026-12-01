"""Rebuild the E9-R matched outcomes, native/extra costs, and review assets."""
import base64
from collections import Counter
import csv
import hashlib
import html
import json
import re
from statistics import mean
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path[:0]=[str(BASE/'E6'),str(BASE/'E8'),str(BASE/'e2b')]
from native import TK,MASK,EOS,SPECIAL,e1,detect,matching_anchor
from analyze_length import lexical_metrics
from judgment import assess
from freeze_e9r import canonical,read,sha

def out_csv(name,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r)) or ['status']
    with (HERE/name).open('w',newline='') as f:
        w=csv.DictWriter(f,keys)
        w.writeheader()
        for row in rows:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list,tuple)) else v for k,v in row.items()})

def json_out(name,x):
    (HERE/name).write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,indent=2)+'\n')

def jsonl(name,rows):
    with (HERE/name).open('w') as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')

def words(ids):
    txt=TK.decode(ids,skip_special_tokens=True)
    return [w.casefold() for w in re.findall(e1.WORD,txt)]

def quality_for(base,id,status,key,review_data):
    if id==base['original_ids']:
        return dict(state='same_as_native',quality_loss=False,semantic_repeat_removed=False,
                    note='完整输出 ID 逐一相同。')
    if key in review_data:
        return review_data[key]
    return dict(state='pending',quality_loss=None,semantic_repeat_removed=None,note='未图文审阅。')

def verify_branch(state,r,init):
    fs=r['trace']
    if 'final_ids' not in r:
        return
    x=init.copy()
    for p in r['remask']:
        assert x[p] not in SPECIAL and p<127
        x[p]=MASK
    assert x==fs[0]['before'] and x[-1]==EOS
    assert sum(f['quota'] for f in fs)==x.count(MASK)==r['total_quotas']
    assert len(fs)==r['logical_remaining_forwards']
    if r['budget']=='extra_revision':
        assert r['logical_nfe']==36 and fs[0]['forward']==33 and fs[-1]['forward']==36
    else:
        assert r['logical_nfe']==32 and fs[-1]['forward']==32
    for f in fs:
        assert x==f['before']
        assert len(f['positions'])==len(set(f['positions']))==f['quota']
        assert all(f['before'][p]==MASK for p in f['positions'])
        assert not set(f['positions'])&set(f['held'])
        q=f['forced_anchor']
        if q:
            assert q['position'] in f['positions'] and q['id']==f['after'][q['position']]
        expected=x.copy()
        for p,id in zip(f['positions'],f['ids'],strict=True):
            assert id not in SPECIAL
            expected[p]=id
        assert expected==f['after']
        x=expected
    assert x==r['final_ids'] and MASK not in x and x.index(EOS)==127
    if r['anchor'] is not None:
        assert sum(f['forced_anchor'] is not None for f in fs)==1
        assert r['next_forward_active_target']==len(fs[1]['watch_mask_before'])

def outcome(s,r,chapter,init,scope,ref,review,events):
    name=r['name']
    case=s['case']
    status=r['status']
    id=r.get('final_ids')
    block=dict(case=case,chapter=chapter,branch=name,status=status,budget=r.get('budget'),
        remask=r.get('remask'),hold=r.get('hold'),anchor=r.get('anchor'),reason=r.get('reason'),
        logged_frames=len(r.get('trace',[])),logical_nfe=r.get('logical_nfe'),
        new_forward_calls=r.get('real_new_forward_calls'),seconds=r.get('seconds'),
        frame1_scope_mask=len(r['trace'][0]['watch_mask_before']) if r.get('trace') else None,
        anchor_exposure=r.get('next_forward_active_target'),commit_deferral=r.get('first_commit_deferral'))
    if id is None:
        return block
    key=canonical(id)
    text=TK.decode(id[:127],skip_special_tokens=True)
    m=lexical_metrics(id[:127],text)
    old=dict(original_text=s['original_text'],target=s['target'],events=events,eos_position=127)
    diff=assess(TK,old,dict(raw_ids_after=id,metrics_after={'text':text}))
    final_events=detect(TK,id,SPECIAL)[0]
    same_target=any(e['kind']=='Sentence_R3' and matching_anchor(e,s['target']) for e in final_events)
    target_removed=False if same_target else diff['target_sentence_repeat_eliminated']
    literal_pair=any(e['type']=='S' and e['words']==s['target']['words'] for e in e1.spans(text))
    if target_removed is None:
        coords=s['target']['first_legal_positions']+s['target']['later_legal_positions']
        if all(id[p]==s['original_ids'][p] for p in coords):target_removed=False
    ph_equal=words([id[i] for i in scope])==words([id[i] for i in ref]) if scope and ref else None
    q=quality_for(s,id,status,key,review)
    local_removed=not ph_equal if ph_equal is not None else None
    is_early=chapter.startswith('R4')
    objective=local_removed if is_early else target_removed
    bad=any(diff[k] is True for k in ('new_r1','new_r2','new_r3','same_sentence_repeat_relocated')) or q['quality_loss'] is True
    if objective is False or bad or q.get('semantic_repeat_removed') is False:
        effective='NO_EFFECTIVE_REPAIR'
    elif objective is True and not bad and q.get('semantic_repeat_removed') is True and q.get('quality_loss') is False:
        effective='SUPPORTED_FIXED_CASE_ONLY'
    else:
        effective='INCONCLUSIVE'
    tracked=r.get('remask',[])
    before_changes=[i for i in range(127) if id[i]!=s['original_ids'][i]]
    block.update(**m,output_sha256=key,original_ids_restored=sum(id[p]==init[p] for p in tracked) if init else None,
        target_scope_after=words([id[p] for p in scope]) if scope else None,
        reference_scope_after=words([id[p] for p in ref]) if ref else None,
        target_span_equal_at_frozen_slots=ph_equal,target_sentence_r3_eliminated=target_removed,
        target_literal_sentence_pair_still_present=literal_pair,
        new_r1=diff['new_r1'],new_r2=diff['new_r2'],new_r3=diff['new_r3'],repeat_relocated=diff['same_sentence_repeat_relocated'],
        effective_length=127,final_eos=127,remaining_masks=0,target_final_diff=sum(p in before_changes for p in scope),
        final_diff=len(before_changes),diff_positions=before_changes,
        final_strict_sentence_events=[e for e in final_events if e['kind']=='Sentence_R3'],
        visual_quality=q,effective=effective,text=text,quality_key=key)
    return block

def history_rows(s):
    """Use verified fixed branch artifacts from E5-F and E7, never relaunch them."""
    hist=[json.loads(x) for x in (BASE/'E5-F/e5f_interventions.jsonl').read_text().splitlines()]
    q1=next(x for x in hist if x['summary']['case']==s['case'] and x['summary']['arm']=='D_target_t2m')
    e7=[json.loads(x) for x in (BASE/'E7/e7_interventions.jsonl').read_text().splitlines()]
    q7=next(x for x in e7 if x['case']==s['case'] and x['arm']=='B_structured_t2m')
    h0=q1['trace']['final_ids']
    h7=q7['raw_trace'][-1]['after']
    span=s['stages'][0]['span']
    k1=q1['summary']['target_i']
    p7=q7['summary']['positions']
    assert k1 in span and set(p7)<set(span) and len(h7)==len(h0)==128
    return [dict(name='native_reference',final_ids=s['original_ids'],remask=[],status='HISTORICAL_NATIVE',budget='native_reference',logical_nfe=32,trace=[]),
      dict(name='K1_E5F',final_ids=h0,remask=[k1],status='HISTORICAL_MATCHED_F0',budget='native_reference',logical_nfe=32,trace=[]),
      dict(name='partial_span_E7',final_ids=h7,remask=p7,status='HISTORICAL_MATCHED_F0',budget='native_reference',logical_nfe=32,trace=[])]

def main(evidence):
    plan=read(HERE/'plan.json')
    assert canonical([]) and sha(HERE/'plan.json')==read(HERE/'seal.json')['plan_sha256']
    validation={}
    selected=[]
    catalog={}
    for fname in ('quality_notes.json',):
        f=HERE/fname
        if f.exists():catalog=read(f)
    candidates=[]
    diag=[]
    attention=[]
    targets=[]
    curves=[]
    holds=[]
    early=[]
    combinations=[]
    unique={}
    rows_check=[]
    for s in plan['states']:
        case=s['case']
        v=evidence/(case+'_validation.json')
        if not v.exists():continue
        validation[case]=read(v)
        if validation[case]['status']!='passed':
            continue
        native=s['original_ids']
        orig_events=e1.spans(s['original_text'])
        e1.map_events(orig_events,e1.align(TK,s['original_text'],native[:127],True))
        labels=[]
        a,b=s['stages']
        for r in history_rows(s):
            labels.append(('R1_phrase',r,a['after'],a['span'],a['reference']))
        for suffix in ('_R1.json','_R2.json','_R3_R5.json'):
            file=evidence/(case+suffix)
            if not file.exists():continue
            obj=read(file)
            if suffix=='_R1.json':
                for r in obj:
                    v0=b if 'sentence' in r['name'] else a
                    chapter='R1_sentence' if v0 is b else 'R1_phrase'
                    labels.append((chapter,r,v0['after'],v0['span'],v0['reference']))
            elif suffix=='_R2.json':
                validation[case]['identity_check']=obj['identity']
                for r in obj['branches']:
                    labels.append(('R2_hold',r,a['after'],a['span'],a['reference']))
            else:
                for r in obj['branches']:
                    labels.append(('R3_R5_anchor',r,a['after'],a['span'],a['reference']))
                if not obj['candidates']:
                    candidates.append(dict(case=case,label='late_external',status='NO_LEGAL_ANCHOR',
                        suffix_initial_masks=obj['suffix_initial_masks']))
                candidates.extend(dict(case=case,**r) for r in obj['candidates'])
                diag.extend(dict(case=case,**r) for r in obj['comparisons'])
                attention.extend(dict(case=case,**r) for r in obj['attention'])
        for f in sorted(evidence.glob(case+'_R4_F*.json')):
            o=read(f)
            e=o['early']
            t=e['f']
            start=s['trace'][t-1]['before']
            e7_native=dict(name='native_early_reference',status='HISTORICAL_NATIVE',final_ids=native,remask=[],
                           budget='native_reference',trace=[],logical_nfe=32)
            for r in [e7_native]+o['branches']:
                labels.append((f'R4_F{t}',r,start,e['forming'],e['reference']))
            candidates.extend(dict(case=case,**r) for r in o['candidates'])
        birth={p:(f['forward'],c) for f in s['trace'] for p,c in zip(f['positions'],f['confidence'],strict=True)}
        for chapter,r,init,scope,ref in labels:
            if r['status'].startswith('MEASURED'):
                verify_branch(s,r,init)
            o=outcome(s,r,chapter,init,scope,ref,catalog.get(case,{}),orig_events)
            selected.append(o)
            if chapter.startswith('R4'):
                early.append(o)
            if chapter in ('R2_hold','R3_R5_anchor') or chapter=='R1_phrase' and r['name'] in ('full_phrase','native_reference'):
                combinations.append(o)
            if 'text' in o:
                h=o['quality_key']
                unique.setdefault(case,{}).setdefault(h,dict(text=o['text'],arms=[],quality=o['visual_quality']))['arms'].append([chapter,r['name']])
            for f in r['trace']:
                mask=f['watch_mask_before']
                qs=f['diagnostics']
                history={p:(t,c) for p,(t,c) in birth.items() if p in r.get('remask',[])}
                for q in qs:
                    pos=q['pos']
                    appears,pos_p=history.get(pos,(None,None))
                    later=r.get('final_ids')
                    recom=next((g['forward'] for g in r['trace'] if pos in g['positions']),None)
                    row=dict(case=case,chapter=chapter,branch=r['name'],budget=r['budget'],**q,
                        historical_native_forward=appears,historical_native_probability=pos_p,
                        actual_recommit=recom,final_id=later[pos] if later else None,
                        context_writes=len(f['context_writes']),held=pos in f['held'],
                        model_call_this_frame=f['actual_new_forward'],target_mask_count=len(mask))
                    targets.append(row)
                origs=[q['original_probability'] for q in qs if q['original_probability'] is not None]
                watched=[q for q in qs if q['original_id'] is not None]
                cr=dict(case=case,chapter=chapter,branch=r['name'],budget=r['budget'],forward=f['forward'],quota=f['quota'],
                       active_span_masks=len(mask),hold_positions=f['held'],context_writes=f['context_writes'],
                       original_probability_mean=mean(origs) if origs else None,
                       minimum_original_probability=min(origs,default=None),
                       original_top1_n=sum(q['top1']==q['original_id'] for q in watched),original_top1_den=len(watched),
                       target_predictions=[(q['pos'],q['top1']) for q in qs],full_span_provisional=f['same_position_risk'],
                       anchor=f['forced_anchor'],native_gpu_forward=f['actual_new_forward'])
                curves.append(cr)
                if chapter=='R2_hold' or chapter=='R1_phrase' and r['name']=='full_phrase':
                    holds.append(cr)
        rows_check.extend(validation[case]['scores'])
    out_csv('e9r_full_span_comparison.csv',[r for r in selected if r['chapter'].startswith('R1')])
    out_csv('e9r_confidence_recovery.csv',targets)
    jsonl('e9r_topk_candidates.jsonl',targets)
    out_csv('e9r_hold_trajectories.csv',holds)
    out_csv('e9r_anchor_candidates.csv',candidates)
    out_csv('e9r_anchor_counterfactual.csv',diag)
    out_csv('e9r_anchor_attention.csv',attention)
    out_csv('e9r_early_span_results.csv',early)
    out_csv('e9r_combined_ablation.csv',combinations)
    out_csv('all_branch_results.csv',selected)
    json_out('e9r_state_validation.json',validation)
    json_out('analysis_data.json',dict(outcomes=selected,unique=unique,holds=holds,curve_rows=len(curves),
              audit_frames=len(rows_check),anchor_diagnostics=diag,candidates=candidates))
    render(plan,unique,holds)
    for case,x in unique.items(): print(case,'unique',len(x),[v[:8] for v in x])
    print('measured',Counter((r['chapter'],r['status']) for r in selected))

def render(plan,unique,holds):
    page=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>E9-R 图文审阅</title><style>body{font:15px system-ui;max-width:1050px;margin:auto}img{max-width:550px}p{white-space:pre-wrap}details{border:1px solid #ddd;padding:1rem;margin:.5rem}</style>',
          '<h1>E9-R 重复修复图文审阅</h1><p>按完整输出 ID 去重。展开查看分支与助手的图文核对意见。</p>']
    for s in plan['states']:
        p=BASE/'sources/images/images'/s['image']
        assert sha(p)==s['image_sha256']
        data=base64.b64encode(p.read_bytes()).decode()
        case=s['case']
        page.append(f'<h2>{case}</h2><img src="data:image/jpeg;base64,{data}" alt="{s["image"]}">')
        for h,v in unique.get(case,{}).items():
            page.append(f'<article><p>{html.escape(v["text"])}</p><details><summary>{h[:10]} · 分支与审阅</summary><p>{html.escape(str(v["arms"]))}</p><p>{html.escape(str(v["quality"]))}</p></details></article>')
    (HERE/'e9r_quality_review.html').write_text('\n'.join(page+['</html>']))
    cell=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>E9-R 旧 ID 置信度</title><style>body{font:15px system-ui;max-width:1100px;margin:auto}td,th{padding:6px;border:1px solid #ccc;text-align:right}table{border-collapse:collapse;margin:10px}.p{color:#123}</style>',
          '<h1>完整短语的旧 ID 置信度曲线</h1><p>色深对应当前仍为 MASK 的已撤销位置的平均旧 ID 概率。空格表示目标已写完。</p>']
    by={}
    for q in holds:by.setdefault(q['case'],{}).setdefault(q['branch'],[]).append(q)
    for case,arms in by.items():
        t=sorted({f['forward'] for xs in arms.values() for f in xs})
        cell.append(f'<h2>{case}</h2><table><tr><th>分支</th>'+''.join(f'<th>F{f}</th>' for f in t)+'</tr>')
        for tag,a in arms.items():
            q={f['forward']:f for f in a}
            cell.append('<tr><th>'+html.escape(tag)+'</th>')
            for f in t:
                q0=q.get(f)
                v=q0['original_probability_mean'] if q0 else None
                if v is None:cell.append('<td>—</td>')
                else:cell.append(f'<td style="background:rgba(53,156,199,{v:.4f})">{v:.3f}<br><small>{q0["original_top1_n"]}/{q0["original_top1_den"]}</small></td>')
            cell.append('</tr>')
        cell.append('</table>')
    (HERE/'e9r_confidence_heatmap.html').write_text('\n'.join(cell+['</html>']))

if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'evidence/run')
