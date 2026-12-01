"""Validate E5-F state transitions and report image-paired outcomes."""
import base64
import csv
import html
import json
from pathlib import Path
import sys

from freeze import BASE, HERE, MASK, EOS, canonical_sha, e1, read, sha

sys.path[:0]=[str(BASE/'e2b'),str(BASE/'E5-A')]
from judgment import assess
from prediction import detect, signature

PLAN=read(HERE/'plan.json')
QUALITY=HERE/'quality_notes.json'
ARMS=('A_native','B_risk_veto','C_matched_veto','D_target_t2m','E_context_no_hold','E_context_hold')


def save(name,value):
    (HERE/name).write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+'\n')


def csv_out(name,rows):
    with (HERE/name).open('w',newline='') as f:
        fieldnames=list(dict.fromkeys(k for r in rows for k in r)) or ['status']
        w=csv.DictWriter(f,fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in r.items()})


def md(headers,rows):
    def line(items):
        return '| '+' | '.join(str(x if x is not None else '—').replace('|','\\|').replace('\n',' ') for x in items)+' |'
    return '\n'.join([line(headers),line(['---']*len(headers)),*[line(row) for row in rows]])+'\n'


def get(path):
    return read(path) if path.is_file() else None


def fmt(x):
    return '—' if x is None else f'{x:.5g}'


def diff_events(tk,sp,before,after):
    old={signature(e) for e in detect(tk,before,sp)[0]}
    return [e for e in detect(tk,after,sp)[0] if signature(e) not in old]


def mask_list(tokens):
    return [i for i,x in enumerate(tokens) if x==MASK]


def partial_for_i(events,i):
    return any(e['kind']=='Partial_R3' and i in e['first']+e['second'] for e in events)


def target_visible(events,s):
    expected=s['target']
    a=set(expected['first_token_overlaps'])
    b=set(expected['later_token_overlaps'])
    return any(e['kind']=='Sentence_R3' and e['words']==expected['words'] and
               set(e['first'])&a and set(e['second'])&b for e in events)


def verify_branch(s,arm,result,c):
    t=s['forward']
    i=s['i']
    j=s['context_j']
    before=s['before'].copy()
    if arm in ('E_context_no_hold','E_context_hold'):
        before[j]=MASK
    trace=result['trace']
    assert len(trace)==result['remaining_nfe']==33-t and result['logical_generation_nfe']==32
    for index,f in enumerate(trace):
        assert f['forward']==t+index and before==f['before']
        plan=f['positions']
        count=5 if ((arm=='D_target_t2m' and index==1) or arm.startswith('E_context') and index==0) else 4
        assert len(set(plan))==f['quota']==count
        assert len(plan)==len(f['proposed'])
        assert all(before[p]==MASK and p<127 for p in plan)
        after=before.copy()
        for p,y in zip(plan,f['proposed'],strict=True):
            after[p]=y
        if f.get('after_commit') is not None:
            assert after==f['after_commit']
        r=f.get('remask_after_commit')
        if arm=='D_target_t2m' and index==0:
            assert r==i and i in plan
            after[i]=MASK
        else:
            assert r is None
        assert before.count(MASK)-len(plan)+int(r is not None)==after.count(MASK)
        assert after==f['after'] and after.count(MASK)==f['mask_remaining']
        assert after.index(EOS)==127
        if index==0 and arm in ('B_risk_veto','C_matched_veto'):
            excluded=i if arm=='B_risk_veto' else c['matched']
            assert set(plan)==set(c['native_first_plan'])-{excluded}|{c['replacement']}
            assert after[excluded]==MASK
        if arm=='E_context_hold' and index<2:
            assert before[j]==MASK
            if index==0:assert after[j]==MASK and f['held_through_forward']==j
            else:assert f['held_through_forward'] is None
        before=after
    assert before==result['final_ids'] and MASK not in before and before.index(EOS)==127
    return result


def archived_context(s,tk,sp):
    item=s['e5e_context_t2m']
    b=item['branch']
    assert sha(BASE/item['source'])==item['sha256'] and read(BASE/item['source'])==b
    frames=[]
    for f in b['trace']:
        d2=diff_events(tk,sp,f['before'],f['after'])
        frames.append(dict(**f,after_commit=f['after'],mask_input=mask_list(f['before']),
            mask_remaining=f['masks_remaining'],i_is_mask=f['after'][s['i']]==MASK,
            j_is_mask=f['after'][s['context_j']]==MASK,eos=f['after'].index(EOS),
            d2_original_plan=d2,d2_actual_commit=d2,d2_retained_state=d2,
            unmodified_positions=f['positions'],native_four_positions=None,remask_after_commit=None,
            held_through_forward=None,forward_seconds=None))
    return dict(arm='E_context_no_hold',source='reused_E5E_same_case_same_gpu',
                source_sha256=item['sha256'],source_path=item['source'],final_ids=b['final_ids'],
                trace=frames,logical_generation_nfe=32,remaining_nfe=b['remaining_nfe'],
                new_model_forwards=0,shared_first_forward=False,per_forward_seconds=b['latency_seconds'])


def rank(vectors,p):
    return vectors[p] if vectors is not None else None


def timeline(s,b,tk,sp):
    i=s['i']
    j=s['context_j']
    first_risk=None
    first_partial=None
    first_transient_partial=None
    first_sentence=None
    first_transient_sentence=None
    rows=[]
    visual_events={}
    def events(ids):
        key=tuple(ids)
        if key not in visual_events:visual_events[key]=detect(tk,ids,sp)[0]
        return visual_events[key]
    for step in s['prefix_trace']:
        n=step['forward']
        live=events(step['after'])
        if partial_for_i(live,i) and first_partial is None:first_partial=n
        if target_visible(live,s) and first_sentence is None:first_sentence=n
        if i in step['positions'] and first_risk is None and partial_for_i(diff_events(tk,sp,step['before'],step['after']),i):
            first_risk=n
    first_transient_partial=first_partial
    first_transient_sentence=first_sentence
    for f in b['trace']:
        n=f['forward']
        retained=events(f['after'])
        instantaneous=events(f['after_commit'])
        is_risk=partial_for_i(f['d2_original_plan'],i)
        visible_partial=partial_for_i(retained,i)
        instant_partial=partial_for_i(instantaneous,i)
        visible_sentence=target_visible(retained,s)
        instant_sentence=target_visible(instantaneous,s)
        if is_risk and first_risk is None:first_risk=n
        if visible_partial and first_partial is None:first_partial=n
        if instant_partial and first_transient_partial is None:first_transient_partial=n
        if visible_sentence and first_sentence is None:first_sentence=n
        if instant_sentence and first_transient_sentence is None:first_transient_sentence=n
        rows.append(dict(case=s['case'],arm=b['arm'],forward=n,source=b['source'],target_i=i,context_j=j,
            mask_input=f['mask_input'],remaining_mask=f['mask_remaining'],
            native_four_positions=f.get('native_four_positions'),unmodified_positions=f['unmodified_positions'],
            actual_positions=f['positions'],proposed_ids=f['proposed'],i_before=f['before'][i],
            i_after_write=f['after_commit'][i],i_after=f['after'][i],j_before=f['before'][j],j_after=f['after'][j],
            i_predicted_id=rank(f.get('policy_top1'),i) if 'policy_top1' in f else f['target_i_predicted'],
            i_predicted_probability=rank(f.get('policy_confidence'),i),j_predicted_id=
            (rank(f.get('policy_top1'),j) if 'policy_top1' in f else f['remask_j_predicted']),
            remask_after_commit=f['remask_after_commit'],held_through_forward=f['held_through_forward'],
            d2_original=f['d2_original_plan'],d2_actual=f['d2_actual_commit'],d2_retained=f['d2_retained_state'],
            partial_actual=visible_partial,partial_at_write=instant_partial,
            target_r3_actual=visible_sentence,target_r3_at_write=instant_sentence,eos=f['eos'],
            quota=f['quota'],timing_seconds=f['forward_seconds']))
    return rows,dict(first_d2_i_forward=first_risk,first_visible_partial_i_forward=first_partial,
                 first_transient_partial_i_forward=first_transient_partial,first_visible_target_r3_forward=first_sentence,
                 first_transient_target_r3_forward=first_transient_sentence,
                 d2_to_retained_partial_steps=first_partial-first_risk if first_partial is not None and first_risk is not None else None,
                 d2_to_retained_sentence_steps=first_sentence-first_risk if first_sentence is not None and first_risk is not None else None)


def judge(s,b,tk,quality,context):
    ids=b['final_ids']
    original=s['original_ids']
    same=ids==original
    body=tk.decode(ids[:127],skip_special_tokens=True)
    old=dict(original_text=s['original_text'],target=s['target'],events=s['events'],eos_position=127)
    assessed=assess(tk,old,dict(raw_ids_after=ids,metrics_after={'text':body}))
    r=e1.content_metrics(body)
    removed=assessed['target_sentence_repeat_eliminated']
    method='token_anchored'
    if removed is None:
        a=s['target']['first_token_overlaps']+s['target']['later_token_overlaps']
        keep=all(ids[p]==original[p] for p in a)
        lexical=any(e['type']=='S' and e['words']==s['target']['words'] for e in e1.spans(body))
        if keep and lexical:removed=False
        method='retained_exact_copy_ids_and_sentence' if removed is False else 'token_alignment_unresolved'
    h=canonical_sha(ids)
    reviewed=quality.get(s['case'],{}).get(h)
    if same:
        review=dict(visual='identical_output',syntax='identical_output',information_loss='none_by_identity',note='完整 IDs 一致。')
    elif reviewed:
        review=reviewed
    else:
        review=dict(visual='pending',syntax='pending',information_loss='pending',note='')
    no_replacement=[assessed[k] for k in ('new_r1','new_r2','new_r3','new_punctuation_repeat','same_sentence_repeat_relocated')]
    if removed is False or any(p is True for p in no_replacement):
        verdict='FAIL'
    elif removed is None or any(p is None for p in no_replacement) or review['visual']=='pending':
        verdict='UNRESOLVED'
    elif assessed['word_count_change']<0 or review['visual']!='no_observed_degradation' or \
            review['information_loss']!='none_observed' or review['syntax']=='degraded':
        verdict='FAIL'
    else:
        verdict='PASS_EXPLORATORY'
    i=s['i']
    j=s['context_j']
    by_i=[f['forward'] for f in b['trace'] if i in f['positions']]
    by_j=[f['forward'] for f in b['trace'] if j in f['positions']]
    changed=[p for p,(a,v) in enumerate(zip(original,ids,strict=True)) if a!=v]
    summary=dict(case=s['case'],arm=b['arm'],source=b['source'],target_i=i,
                 target_original_id=original[i],target_final_id=ids[i],i_changed=i in changed,
                 i_write_forwards=by_i,i_final_commit_forward=by_i[-1] if by_i else None,
                 context_j=j,j_original_id=original[j],j_final_id=ids[j],j_recommit_forward=by_j[-1] if by_j else None,
                 j_restored=ids[j]==original[j] if b['arm'].startswith('E_context') else None,
                 vetoed_position=i if b['arm']=='B_risk_veto' else (context['matched'] if b['arm']=='C_matched_veto' else None),
                 vetoed_final_commit_forward=next((f['forward'] for f in b['trace'] if context['matched'] in f['positions']),None)
                     if b['arm']=='C_matched_veto' else (by_i[-1] if b['arm']=='B_risk_veto' else None),
                 target_r3_eliminated=removed,target_assessment=method,global_r1=r['R1'],global_r2=r['R2'],global_r3=r['R3'],
                 new_r1=assessed['new_r1'],new_r2=assessed['new_r2'],new_r3=assessed['new_r3'],
                 new_punctuation=assessed['new_punctuation_repeat'],repeat_relocated=assessed['same_sentence_repeat_relocated'],
                 eos_pos=ids.index(EOS),effective_length=ids.index(EOS),remaining_mask_count=ids.count(MASK),
                 changed_token_count=len(changed),changed_positions=changed,word_count_change=assessed['word_count_change'],
                 quality=review,verdict=verdict,logical_generation_nfe=32,remaining_nfe=b['remaining_nfe'],
                 new_model_forwards=b['new_model_forwards'],new_diagnostic_forwards=0,seconds=b['per_forward_seconds'],
                 timing_basis='E5E archived wall time' if b['arm']=='E_context_no_hold' else 'new synchronized Forward and scoring; B/C/D include same F0 time',
                 output_sha256=h)
    return dict(summary=summary,trace=b,original_text=s['original_text'],final_text=body,image=s['image'])


def review_html(rows):
    buf=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>E5-F 图文审阅</title>',
         '<style>body{font:16px system-ui;max-width:970px;margin:2rem auto;padding:0 1rem}'
         'img{width:min(100%,530px)}article{border:1px solid #ddd;padding:1rem;margin:1rem 0}.body{white-space:pre-wrap}</style>',
         '<h1>E5-F 图文审阅</h1><p>按图像及最终 IDs 去重。文案标注来自助手定性核查。</p>']
    for s in PLAN['states']:
        case=s['case']
        jpg=BASE/'sources/images/images'/s['image']
        image_bytes=base64.b64encode(jpg.read_bytes()).decode('ascii')
        buf.append(f'<h2>{case}</h2><img src="data:image/jpeg;base64,{image_bytes}" alt="{s["image"]}"><h3>原始输出</h3>')
        buf.append(f'<p class="body">{html.escape(s["original_text"])}</p>')
        unique={}
        for row in rows:
            info=row['summary']
            if info['case']==case:unique.setdefault(info['output_sha256'],[]).append(row)
        for h,items in sorted(unique.items()):
            a=items[0]
            q=a['summary']['quality']
            roles=', '.join(x['summary']['arm'] for x in items)
            buf.append(f'<article><h3>{h[:12]}</h3><p class="body">{html.escape(a["final_text"])}</p>'
                f'<p>视觉 {q["visual"]} · 句法 {q["syntax"]} · 信息 {q["information_loss"]}</p>'
                f'<p>{html.escape(q["note"])}</p><details><summary>显示分支</summary>{html.escape(roles)}</details></article>')
    buf.append('</html>')
    (HERE/'e5f_quality_review.html').write_text('\n'.join(buf)+'\n')


def main():
    assert sha(HERE/'plan.json')==read(HERE/'seal.json')['plan_sha256']
    assert sha(BASE/'E5-E/e5e_manifest.json')==PLAN['e5e_manifest_sha256']
    assert sha(BASE/'E5-D/e5d_repair_gate.json')==PLAN['e5d2_sha256']
    tk=e1.Tokenizer.from_file(str(e1.TOKENIZER))
    sp=set(PLAN['policy']['risk_detector_special_ids'])
    quality=get(QUALITY) or {}
    previous=get(BASE/'E5-E/quality_notes.json') or {}
    for key,rows in previous.items():
        for h,row in rows.items():quality.setdefault(key,{}).setdefault(h,row)
    records=[]
    times=[]
    checks={}
    controls=[]
    outcomes={}
    for s in PLAN['states']:
        case=s['case']
        raw=HERE/f"evidence_gpu{s['gpu']}"
        if (HERE/f"evidence_gpu{s['gpu']}_retry1"/'remote_hashes.json').exists():
            raw=HERE/f"evidence_gpu{s['gpu']}_retry1"
        hashes=get(raw/'remote_hashes.json') or {}
        for p,h in hashes.items():assert sha(raw/p)==h,p
        status=get(raw/'launcher_state.json') or {}
        run=raw/'run'
        v=get(run/'validation.json')
        done=get(run/'complete.json') or {}
        receipt=get(raw/'deployment.json')
        if receipt:
            assert receipt['case']==case and receipt['plan_sha256']==sha(HERE/'plan.json')
        checks[case]=dict(host='A800-80G',gpu=s['gpu'],source=raw.name,validation=v,
                          status=status,execution=done,hashes=hashes)
        if not v or not v['native_replay_passed']:continue
        assert all(not row['mismatch'] for row in v['native_comparisons'])
        c=read(run/'frozen_controls.json')
        assert v['image_embedding_matches_E5E'] and c['state_sha256']==s['before_sha256']
        assert c['target']==s['i'] and c['native_first_plan']==s['archived_step']['positions']
        first=read(run/'A_native.json')['trace'][0]
        assert first['d2_original_plan']==c['online_d2']
        c.update(matched_live_top1=first['native_top1'][c['matched']] if c['matched'] is not None else None,
                 target_live_top1=first['native_top1'][s['i']],
                 replacement_live_top1=first['native_top1'][c['replacement']] if c['replacement'] is not None else None)
        c['matched_token_text']=tk.decode([c['matched_live_top1']],skip_special_tokens=False) if c['matched'] is not None else None
        controls.append(c)
        outcomes[case]=done.get('arms',{})
        case_rows=[]
        for arm in ARMS:
            if arm=='E_context_no_hold':
                b=archived_context(s,tk,sp) if done.get('arms',{}).get(arm)=='REUSED_EXACT_ARCHIVE' else None
            else:
                b=get(run/(arm+'.json'))
            if b is None:continue
            assert b['arm']==arm
            verify_branch(s,arm,b,c)
            tt,first=timeline(s,b,tk,sp)
            times.extend(tt)
            row=judge(s,b,tk,quality,c)
            row['summary'].update(first)
            case_rows.append(row)
        if status.get('stage')=='complete':
            assert sum(row['summary']['new_model_forwards'] for row in case_rows)==done['actual_language_model_forwards']
        records.extend(case_rows)
    flat=[r['summary'] for r in records]
    csv_out('e5f_frozen_controls.csv',controls)
    csv_out('e5f_token_timeline.csv',times)
    fields=('case','arm','first_d2_i_forward','first_visible_partial_i_forward','first_transient_partial_i_forward',
           'first_visible_target_r3_forward','first_transient_target_r3_forward','d2_to_retained_partial_steps',
           'd2_to_retained_sentence_steps','i_write_forwards','i_final_commit_forward','j_recommit_forward',
           'vetoed_position','vetoed_final_commit_forward')
    csv_out('e5f_trigger_and_commit.csv',[{k:s[k] for k in fields} for s in flat])
    csv_out('e5f_repair_results.csv',flat)
    (HERE/'e5f_interventions.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in records))
    save('e5f_state_validation.json',dict(cases=checks,arm_status=outcomes,e5d2_status='NOT_RUN_unchanged',
                                       e5e_manifest_sha256=PLAN['e5e_manifest_sha256']))
    review_html(records)
    report(checks,controls,flat,outcomes)
    outputs=[p for p in HERE.glob('e5f_*') if p.is_file() and p.name!='e5f_manifest.json']
    save('e5f_manifest.json',dict(plan_sha256=sha(HERE/'plan.json'),policy=PLAN['policy'],host='A800-80G',
        e5e_manifest_sha256=PLAN['e5e_manifest_sha256'],e5d2_sha256=PLAN['e5d2_sha256'],e5d2_status='NOT_RUN',
        source_trace_sha256={s['case']:s['source_trace_sha256'] for s in PLAN['states']},
        gpu_evidence_hashes={case:d['hashes'] for case,d in checks.items()},arm_status=outcomes,
        cases_complete=sum(d['status'].get('stage')=='complete' for d in checks.values()),
        outcomes=dict(arms_measured=len(flat),new_interventions=sum(r['arm'] in
            ('B_risk_veto','C_matched_veto','D_target_t2m','E_context_hold') for r in flat),
            effective_repairs=sum(r['verdict']=='PASS_EXPLORATORY' for r in flat)),
        quality_notes_sha256=sha(QUALITY) if QUALITY.exists() else None,
        actual_model_forwards=sum(r['new_model_forwards'] for r in flat),
        deliverable_sha256={p.name:sha(p) for p in outputs}))


def report(checks,controls,rows,arm_status):
    title={
        'A_native':'A · 原生',
        'B_risk_veto':'B · 风险 veto',
        'C_matched_veto':'C · 普通 veto',
        'D_target_t2m':'D · 目标 T2M',
        'E_context_no_hold':'背景 T2M（E5-E）',
        'E_context_hold':'E · 背景 T2M + Hold',
    }
    f1=[r for r in rows if not r['arm'].startswith('E_context')]
    f2=[r for r in rows if r['arm'].startswith('E_context')]
    interventions=[r for r in rows if r['arm'] in ('B_risk_veto','C_matched_veto','D_target_t2m','E_context_hold')]
    advantages=[r for r in interventions if r['verdict']=='PASS_EXPLORATORY']
    del_removed=[r for r in interventions if r['target_r3_eliminated']]
    complete=len(interventions)==8 and all(d['status'].get('stage')=='complete' for d in checks.values())

    def results_table(group):
        return md(('图像','分支','i 写入步','i 最终 ID','j 最后提交步','目标 R3 消除',
                   '全文 R1/R2/R3','新增 R1/R2/R3','目标迁移','变化 IDs','有效长度','EOS','残 MASK',
                   '生成 NFE','额外诊断','耗时秒','结论'),[
            (r['case'],title[r['arm']],r['i_write_forwards'],r['target_final_id'],r['j_recommit_forward'],
             r['target_r3_eliminated'],'/'.join(str(r[k]) for k in ('global_r1','global_r2','global_r3')),
             '/'.join(str(r[k]) for k in ('new_r1','new_r2','new_r3')),r['repeat_relocated'],
             r['changed_token_count'],r['effective_length'],r['eos_pos'],r['remaining_mask_count'],
             r['logical_generation_nfe'],r['new_diagnostic_forwards'],fmt(r['seconds']),r['verdict'])
            for r in group])
    prompt='A800-80G 卡 0 运行 022，卡 1 运行 007，两卡共享显存。'
    text=f"""# E5-F · 提交时机与整句重复干预

{prompt} E5-D2 保持 `NOT_RUN`，E5-E 冻结结果及文档通过哈希复核。两张固定图像。{'F0、F1、F2 均已完成。' if complete else '记录可用分支及未执行状态。'}

## F0 · 提交前 D2 与冻结对照

"""+md(('图像','Forward','风险位置 i','原生提交','实时 D2 命中','普通对照','普通对照候选集',
        '置信度 i / 对照','位置差','普通对照词面','补位','补位置信度'),[
    (c['case'],c['forward'],c['target'],c['native_first_plan'],c['target_triggered'],c['matched'],
     c['matched_eligible'],f"{fmt(c['target_confidence'])} / {fmt(c['matched_confidence'])}",c['matched_position_gap'],
     c['matched_token_text'].strip() if c['matched_token_text'] else None,c['replacement'],fmt(c['replacement_confidence'])) for c in controls])+"""
触发使用当步一次原生 Forward 给出的 logits 和拟提交计划。先在临时状态写入拟提交 IDs 并计算新增 D2，真实状态仍未写入。检测器只访问当步前状态和当前预测。最终句子标签仅在离线结果审核中使用。普通对照来自原生拟提交集合，排除当步 D2 的所有参与位置，再按置信度差、绝对距离、位置编号选择。veto 保留其他三个原生提交位置，并以当前 Forward 的最高置信度合法候选补齐第四个位置。实际匹配差异见表，未做事后重选。

验收的原生续推逐步匹配 E5-E 与 P2 保存的提交位置、IDs、状态链和最终输出。当前图像 embedding、绝对位置的 SHA 与 E5-E 一致。

"""+md(('图像','首帧按归档匹配','完整原生续推匹配','归档置信度最大偏差'),[
    (name,d['validation']['current_same_as_archive'],d['validation']['native_replay_passed'],
     fmt(max(v['archive_probability_abs_delta'] for v in d['validation']['native_comparisons'])))
    for name,d in checks.items() if d['validation']])+"""

## F1 · Commit Veto 和目标 T2M

"""+results_table(f1)+'\n'+md(('图像','分支','首个 i D2','首个持续可见部分重复','首个持续可见目标整句',
    'D2 到实际部分重复间隔','D2 到完整目标句间隔','veto 位置','veto 位置实际提交'),
    [(r['case'],title[r['arm']],r['first_d2_i_forward'],r['first_visible_partial_i_forward'],
      r['first_visible_target_r3_forward'],r['d2_to_retained_partial_steps'],r['d2_to_retained_sentence_steps'],
      r['vetoed_position'],r['vetoed_final_commit_forward']) for r in f1])+"""
原生 A 与 B/C/D 的首个状态相同，共用当次 Forward 的真实预测。B/C 在写入前只替换一个位置，保持四个写入；D 先完成原来四个写入，再把 i 变回 MASK，下一步补偿为五个提交。其余步数和原定预算保持一致。D 的瞬态写入与写入后立即撤销状态分开记录，首次可见时间按持久状态统计，瞬态时间另附于 CSV。B/C 的给定位置只被 veto 一次，后续自由竞争。D 及 F2 复用 E5-E 的 pre-EOS 特殊 Token 屏蔽。所有新分支记录预测的全生成区 Top-1 和可编辑状态，归档分支保留实际存过的字段。

两个案例里，B 与 D 都使 i 晚一轮稳定提交，最后都写回原 ID。D 的最终输出与 A 逐值相同。022 的 B 将完整目标句首次出现从 F27 推到 F28，同时改写 12 个其他位置并引入 R1。007 的 B 最终输出与 A 相同。两个 C 都保留目标整句，022 的 C 改写了 20 个位置。022 的普通对照距 i 33 个 Token，置信度差 0.458。007 的对照是标点，虽置信度更接近，语义角色仍有差别。

## F2 · 背景 T2M 与跨一轮 Hold

"""+results_table(f2)
    timing=[]
    for s in PLAN['states']:
        same={r['arm']:r for r in f2 if r['case']==s['case']}
        a=same.get('E_context_no_hold')
        b=same.get('E_context_hold')
        if a and b:
            timing.append((s['case'],s['context_j'],a['j_recommit_forward'],b['j_recommit_forward'],
                           a['j_restored'],b['j_restored'],a['target_r3_eliminated'],b['target_r3_eliminated']))
    text+='\n'+md(('图像','j','普通 T2M 的重新提交','Hold 的重新提交','普通 j 恢复','Hold j 恢复','普通目标消失','Hold 目标消失'),timing)+"""
普通 Context T2M 精确复用 E5-E 相同卡、相同输入与配额的分支。Hold 从同一个 j 置 MASK 的状态开始。j 在首轮处于 MASK 并被排除出该轮写入，下一次 Forward 输入仍含该 MASK，随后恢复提交资格。首帧 Hold 屏蔽前的拟提交位置和 IDs 逐项核对归档普通 T2M。首轮保持原补偿配额五个名额，因此替换了其他位置的提交时序。这里同时测到了 MASK 持续时间与提交调度改变。

022 的 j 从 F24 延后到 F25，007 从 F17 延后到 F18。Hold 中 j 在两图都恢复旧 ID，最终输出各自与普通 Context T2M 逐值相同。007 中 i 在 Hold 下反而提前到 F17，说明额外名额和候选竞争能改变其他位置的调度。这个配对没有观察到延长一轮 MASK 的整句修复收益。

## 图文质量与证据边界

"""+md(('图像','分支','句法','视觉事实','信息差异','说明'),[
    (r['case'],title[r['arm']],r['quality']['syntax'],r['quality']['visual'],r['quality']['information_loss'],
     r['quality']['note']) for r in rows if r['changed_token_count']])+"""
图文审阅以最终 ID 去重。相同输出继承原描述的事实状态，变化输出采用助手定性审阅。准确率和独立人工评分无实测。目标消失后仍需检查替代重复、信息删除、句法和事实，缩短内容不计作有效修复。两个案例的普通候选与重复候选在置信度、距离和语义上可能不平衡。每张图内多个分支共享状态，不能作为独立样本。

## 统一研究判断

"""
    contrasts=[]
    for s in PLAN['states']:
        paired={r['arm']:r for r in rows if r['case']==s['case']}
        def arm(name):
            r=paired.get(name)
            if not r:return '未测'
            return '目标消失' if r['target_r3_eliminated'] else ('目标保留' if r['target_r3_eliminated'] is False else '目标无法确认')
        contrasts.append((s['case'],arm('B_risk_veto'),arm('C_matched_veto'),arm('D_target_t2m'),arm('E_context_no_hold'),arm('E_context_hold')))
    text+=md(('图像','B','C','D','背景 T2M','E Hold'),contrasts)+'\n'
    text+=md(('问题','判断'),[
        ('Q1 · 提交前能否合法检测风险',f'{sum(c["target_triggered"] for c in controls)}/{len(PLAN["states"])} 个固定状态由当步 D2 触发'),
        ('Q2 · 风险 veto 是否优于普通 veto','两类 veto 各 0/2 有效。风险 veto 推迟了目标提交。普通对照带有位置和词类差异'),
        ('Q3 · 目标 T2M 是否优于背景 T2M','两类 T2M 各 0/2 有效。目标 T2M 最终逐值复原，背景 T2M 的 022 改写了其他位置'),
        ('Q4 · 跨一轮 Hold 是否延长干预','两个 j 都跨过一次完整 Forward，随后恢复旧 ID。各自最终输出同普通 T2M'),
        ('Q5 · 哪些分支真正改变最终重复',
         ('目标 R3 消失的探针为 '+ '、'.join(f"{r['case']} {title[r['arm']]}" for r in del_removed)
          if del_removed else '新干预中未观察到目标 R3 消失')),
        ('Q6 · 原生 NFE 内是否有效','有效个案 '+str(len(advantages))+' 个。生成与诊断的成本分列'),
    ])
    if complete and not advantages:
        text+="""
## 下一步

B/C/D/E 未观察到有效修复。按停止规则结束单位置干预，在当前样本上不扩大 K 或 Hold 时间。
"""
    elif advantages:
        text+="""
## 下一步

有可行性证据的分支规则已冻结。当前两图作为机制案例，确认实验需要独立图像。独立样本审计见随附记录。
"""
    actual=sum(r['new_model_forwards'] for r in rows)
    text+=f"""
每条分支的 32 步包括归档前缀。本轮新执行 **{actual}** 次语言模型 Forward，无独立诊断 Forward。A/B/C/D 共用首帧，表内各自的逻辑轨迹计入这一帧，实际计算只计一次。两条背景对照使用历史续推。新分支耗时是各帧 GPU 同步后的预测与打分时间之和，共享显存下供描述。历史背景对照计时沿用 E5-E 的整段壁钟时间。

[状态验收](e5f_state_validation.json) · [冻结对照](e5f_frozen_controls.csv) · [提交时间线](e5f_trigger_and_commit.csv) · [逐步记录](e5f_token_timeline.csv) · [修复结果](e5f_repair_results.csv) · [图文审阅](e5f_quality_review.html) · [执行清单](e5f_manifest.json)
"""
    (HERE/'e5f_report.md').write_text(text)


if __name__=='__main__':
    main()
