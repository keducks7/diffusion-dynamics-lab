"""Audit E5-E continuations, pair image/text outcomes, and produce the report."""
import csv
import html
import json
from pathlib import Path
import re
import sys

from freeze import BASE, HERE, MASK, EOS, canonical_sha, e1, read, sha

sys.path.insert(0,str(BASE/'e2b'))
from judgment import assess

PLAN=read(HERE/'plan.json')
QUALITY=HERE/'quality_notes.json'


def write_json(name,value):
    (HERE/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def csv_out(name,data,default=None):
    fields=list(dict.fromkeys(k for row in data for k in row)) if data else (default or ['status'])
    with (HERE/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fields)
        writer.writeheader()
        for r in data:
            writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in r.items()})


def md(headers,rows):
    def row(vals):
        return '| '+' | '.join(str(v if v is not None else '—').replace('|','\\|').replace('\n',' ') for v in vals)+' |'
    return '\n'.join([row(headers),row(['---']*len(headers)),*[row(r) for r in rows]])+'\n'


def fmt(x,n=5):
    return '—' if x is None else f'{x:.{n}g}'


def verify_branch(s,branch):
    t0=branch['prefix_forward']
    stage=branch['timing']
    assert (stage,t0) in (('before',s['forward']-1),('after',s['forward']))
    j=branch['j']
    expected=s[stage].copy()
    if j is not None:
        assert s[stage][j] not in PLAN['specials'] and j<127
        expected[j]=MASK
    assert expected==branch['initial_ids']
    quotas=branch['quota']
    assert quotas==[4+int(j is not None)]+[4]*(32-t0-1) and sum(quotas)==expected.count(MASK)
    assert len(branch['trace'])==len(quotas)==branch['remaining_nfe'] and branch['total_generation_nfe']==32
    before=expected.copy()
    changed=set()
    for n,quota,frame in zip(range(t0+1,33),quotas,branch['trace'],strict=True):
        assert frame['forward']==n and frame['before']==before and frame['quota']==quota
        assert len(set(frame['positions']))==quota
        for p,v in zip(frame['positions'],frame['proposed'],strict=True):
            assert p<127 and before[p]==MASK and v not in PLAN['specials'] and p not in changed
            before[p]=v
            changed.add(p)
        assert before==frame['after'] and before.count(MASK)==frame['masks_remaining']
    assert before==branch['final_ids'] and MASK not in before and before.index(EOS)==127 and branch['valid']
    if branch['source']=='reused_exact_archive':
        path=BASE/branch['archive_path']
        assert sha(path)==branch['archive_sha256']
    elif j is None:
        assert before==s['original_ids']
    return branch


def native_after(s,native):
    tail=dict(native,arm='Native_after',timing='after',initial_ids=s['after'],prefix_forward=s['forward'],
              quota=native['quota'][1:],trace=native['trace'][1:],source='reused_native_tail',
              remaining_nfe=native['remaining_nfe']-1,latency_seconds=None)
    return tail


def candidates(s):
    records=[]
    for r in s['candidates']:
        records.append(dict(case=s['case'],forward=s['forward'],i=s['i'],image=s['image'],
            before_sha256=s['before_sha256'],**r))
    return records


def match_audit(s):
    high=next(r for r in s['candidates'] if r['role']=='high_support')
    matched=[]
    for control in s['candidates']:
        if control is high:
            continue
        same=high['token_type']==control['token_type']
        distance=abs(abs(high['rel_distance'])-abs(control['rel_distance']))
        relation=high['rel_distance']*control['rel_distance']>0
        matched.append(dict(case=s['case'],i=s['i'],high_j=high['j'],control_j=control['j'],
              role=control['role'],high_signed_distance=high['rel_distance'],control_signed_distance=control['rel_distance'],
              absolute_distance_gap=distance,exact_absolute_distance=distance==0,same_side=relation,
              same_token_class=same,high_class=high['token_type'],control_class=control['token_type'],
              complete_word_pair=high['word_boundary']['complete_word'] and control['word_boundary']['complete_word'],
              commit_forward_gap=abs(high['commit_forward']-control['commit_forward']),
              commit_prob_gap=abs(high['history_probability']-control['history_probability']),
              local_mask_fraction_gap=abs(high['local_mask_ratio']-control['local_mask_ratio']),
              exploratory_unbalanced=True))
    return matched


def judge(tk,s,branch,quality):
    original=s['original_ids']
    ids=branch['final_ids']
    same=ids==original
    eos=ids.index(EOS)
    text=tk.decode(ids[:eos],skip_special_tokens=True)
    old=dict(eos_position=original.index(EOS),events=s['events'],target=s['target'],original_text=s['original_text'])
    value=assess(tk,old,dict(raw_ids_after=ids,metrics_after={'text':text}))
    levels=e1.content_metrics(text)
    by_pos=next((r for r in s['candidates'] if r['j']==branch['j']),None)
    baseline_hash=canonical_sha(original)
    output_sha=canonical_sha(ids)
    if same:
        fact=dict(visual='identical_output',syntax='identical_output',information_loss='none_by_identity',
                  note='完整 Token IDs 相同。继承原描述的事实状态。')
    else:
        fact=quality.get(s['case'],{}).get(output_sha,dict(visual='pending',syntax='pending',information_loss='pending',
                                                             note=''))
    removed=value['target_sentence_repeat_eliminated']
    target_assessment='token_anchored'
    # A failed round trip cannot prove elimination. It can still certify retention
    # when both original copy ranges have unchanged IDs and the same complete
    # normalized sentence remains duplicated in the actual decoded output.
    if removed is None:
        anchors=s['target']['first_token_overlaps']+s['target']['later_token_overlaps']
        retains_ranges=all(ids[p]==original[p] for p in anchors)
        same_signature=[e for e in e1.spans(text) if e['type']=='S' and e['words']==s['target']['words']]
        if retains_ranges and same_signature:
            removed=False
            target_assessment='retained_by_unchanged_copy_ids_and_lexical_sentence'
        else:
            target_assessment='unresolved_token_alignment'
    flags=[value[k] for k in ('same_sentence_repeat_relocated','new_r1','new_r2','new_r3','new_punctuation_repeat')]
    if removed is False or any(x is True for x in flags):
        effective='FAIL'
    elif removed is not True or any(x is None for x in flags) or fact['visual']=='pending' or fact['information_loss']=='pending' or fact['syntax']=='pending':
        effective='UNRESOLVED'
    elif fact['visual']!='no_observed_degradation' or fact['information_loss']!='none_observed' or fact['syntax']=='degraded':
        effective='FAIL'
    else:
        effective='PASS_EXPLORATORY'
    traces=branch['trace']
    j=branch['j']
    t_i=next((t['forward'] for t in traces if s['i'] in t['positions']),None)
    t_j=next((t['forward'] for t in traces if j in t['positions']),None)
    if j is not None:assert t_j is not None
    if branch['timing']=='after':
        assert t_i is None and ids[s['i']]==original[s['i']]
    result=dict(case=s['case'],mode=branch['timing'],arm=branch['arm'],j=j,
        target_i=s['i'],target_i_original_id=original[s['i']],target_i_final_id=ids[s['i']],
        target_i_changed=ids[s['i']]!=original[s['i']],target_i_commit_forward=t_i or s['forward'],
        j_original_id=s[branch['timing']][j] if j is not None else None,j_final_id=ids[j] if j is not None else None,
        j_recommit_forward=t_j,j_restored=ids[j]==s[branch['timing']][j] if j is not None else None,
        target_r3_eliminated=removed,target_assessment=target_assessment,
        global_r1=levels['R1'],global_r2=levels['R2'],global_r3=levels['R3'],
        new_r1=value['new_r1'],new_r2=value['new_r2'],new_r3=value['new_r3'],new_punctuation_repeat=value['new_punctuation_repeat'],
        target_repeat_relocated=value['same_sentence_repeat_relocated'],event_count_after=value['post_target_signature_event_count'],
        r3_copies_after=value['post_anchor_texts'],
        tokenizer_roundtrip_exact=value['after_roundtrip_exact'],
        final_change_count=sum(x!=y for x,y in zip(ids,original,strict=True)),
        changed_positions=[p for p,(x,y) in enumerate(zip(ids,original,strict=True)) if x!=y],
        eos_position_zero_based=eos,effective_length=eos,residual_mask_count=ids.count(MASK),valid=True,
        historical_d_support_nats=by_pos['support'] if by_pos and branch['timing']=='before' else None,
        live_first_frame_p_i=traces[0].get('target_i_native_four_filter_p') if branch['timing']=='before' else None,
        quality=fact['visual'],syntax=fact['syntax'],information_loss=fact['information_loss'],quality_note=fact['note'],
        effectiveness=effective,remaining_generation_nfe=branch['remaining_nfe'],generation_total_nfe=32,
        newly_executed_forward=branch['remaining_nfe'] if branch['source']=='new_gpu' else 0,
        source=branch['source'],latency_seconds=branch['latency_seconds'],
        source_latency_scope='archive_other_host' if branch['source']=='reused_exact_archive' else
                             ('A800_shared_memory' if branch['source']=='new_gpu' else 'not_separately_timed'),
        historical_probe_forward_per_frozen_candidate=(1 if by_pos and branch['timing']=='before' else 0),
        new_selection_probe_forward=0,output_sha256=output_sha,baseline_ids_sha256=baseline_hash)
    return dict(summary=result,branch=branch,final_text=text,original_text=s['original_text'],image=s['image'])


def load_case(s):
    preferred=[HERE/f"evidence_gpu{s['gpu']}{tag}" for tag in ('_recovery','_retry1','')]
    evidence=next(x for x in preferred if (x/'remote_hashes.json').is_file())
    hashes=read(evidence/'remote_hashes.json')
    for p,h in hashes.items():
        assert sha(evidence/p)==h,p
    status=read(evidence/'launcher_state.json')
    root=evidence/'run'
    receipt=read(evidence/'deployment.json')
    assert receipt['case']==s['case'] and receipt['plan_sha256']==sha(HERE/'plan.json')
    validation=root/'validation.json'
    data=dict(root=str(root),path=evidence.name,status=status,receipt=receipt,
              hashes=hashes,validation=read(validation) if validation.is_file() else None)
    if (root/'complete.json').is_file():
        data['complete']=read(root/'complete.json')
        assert status['stage']=='complete' and data['complete']['case']==s['case']
    initial=HERE/f"evidence_gpu{s['gpu']}"
    if initial!=evidence and (initial/'remote_hashes.json').exists():
        old_hashes=read(initial/'remote_hashes.json')
        for p,h in old_hashes.items():
            assert sha(initial/p)==h,p
        data['preserved_initial_attempt']=dict(path=initial.name,
            status=read(initial/'launcher_state.json'),failure=read(initial/'run/failed.json'),
            hashes=old_hashes)
    return data


def quality_html(s,rows):
    body=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>E5-E 图文质量</title>',
          '<style>body{font:16px system-ui;max-width:1000px;margin:2rem auto;padding:0 1rem}'
          'article{border:1px solid #ddd;padding:0.8rem;margin:1rem 0}img{display:block;width:min(95%,520px)}'
          '.text{white-space:pre-wrap;line-height:1.55}dt{font-weight:700}</style>',
          '<h1>E5-E 图文审阅</h1><p>每组使用对应的真实 COCO 图片，按最终 ID 去重。审阅为固定样本的助手定性核查。</p>']
    for state in s:
        label=state['case']
        src=BASE/'sources/images/images'/state['image']
        body.append(f'<h2>{html.escape(label)}</h2><img src="{html.escape(src.as_uri())}" alt="{html.escape(state["image"])}">')
        body.append(f'<h3>原始描述</h3><p class="text">{html.escape(state["original_text"])}</p>')
        groups={}
        for r in rows:
            v=r['summary']
            if v['case']==label:
                groups.setdefault(v['output_sha256'],[]).append(r)
        for h,items in sorted(groups.items()):
            row=items[0]
            y=row['summary']
            arms=', '.join(f"{r['summary']['mode']}:{r['summary']['arm']}" for r in items)
            body.append(f'<article><h3>{h[:12]}</h3><p class="text">{html.escape(row["final_text"])}</p>'
                        f'<p>事实：{y["quality"]}。句法：{y["syntax"]}。信息丢失：{y["information_loss"]}。</p>'
                        f'<p>{html.escape(y["quality_note"])}</p><details><summary>显示分支</summary>'
                        f'{html.escape(arms)}</details></article>')
    body.append('</html>')
    (HERE/'e5e_quality_review.html').write_text('\n'.join(body)+'\n')


def main():
    assert sha(HERE/'plan.json')==read(HERE/'seal.json')['plan_sha256']
    assert sha(BASE/'E5-D/e5d_repair_gate.json')==PLAN['e5d_gate_sha256'] and PLAN['e5d_status']=='NOT_RUN'
    assert sha(BASE/'E5-D/evidence/run/D1_support.json')==PLAN['e5d_support_sha256']
    quality=read(QUALITY) if QUALITY.exists() else {}
    tokenizer=e1.Tokenizer.from_file(str(e1.TOKENIZER))
    checks={}
    details=[]
    times=[]
    frozen=[]
    matches=[]
    archived_proof=read(BASE/'E5-D/evidence/run/prior_signal.json')
    for s in PLAN['states']:
        data=load_case(s)
        root=Path(data['root'])
        checks[s['case']]=data
        assert canonical_sha(s['before'])==s['before_sha256'] and canonical_sha(s['after'])==s['after_sha256']
        v=data['validation']
        assert sha(ROOT_ARCH/s['source_trace_path'])==s['source_trace_sha256']
        frozen.extend(candidates(s))
        matches.extend(match_audit(s))
        if not v or not v['passed']:
            continue
        assert v['before_sha256']==s['before_sha256'] and v['after_sha256']==s['after_sha256']
        baseline=verify_branch(s,read(root/'native.json'))
        assert all(not f['mismatched_fields'] for f in v['replay']) and baseline['trace'][0]['after']==s['after']
        details.append(judge(tokenizer,s,baseline,quality))
        for c in s['candidates']:
            off=root/(f"offline_{c['j']}.json")
            if off.is_file():
                r=verify_branch(s,read(off))
                r['arm']=c['role']
                details.append(judge(tokenizer,s,r,quality))
        post=root/'online_policy.json'
        online=read(post) if post.exists() else {}
        data['online_policy']=online
        times.append(dict(case=s['case'],timing='before_offline_oracle',prefix_executed_forward=s['forward']-1,
             prior_signal_at_forward=s['forward']-1,prior_signal='absent_in_E5D',masks_without_intervention=s['before'].count(MASK),
             masks_after_K1=s['before'].count(MASK)+1,remaining_native_steps=33-s['forward'],native_total_nfe=32,
             native_replay_exact=True,current_forward_rerun=False,initial_k1_quota=5,all_later_quota=4,
             historic_support_probe_calls=s['prior_probe_count'],historical_baseline_probe_calls=1,
             new_support_probe_calls=0,oracle_full_pool_end_to_end_nfe=33+s['prior_probe_count'],
             status='MEASURED' if data.get('complete') else 'PARTIAL'))
        times.append(dict(case=s['case'],timing='after_forward_online',prefix_executed_forward=s['forward'],
             prior_signal_at_forward=s['forward'],prior_signal='current_native_commit_plan' if online.get('target_events') else 'not_observed',
             masks_without_intervention=s['after'].count(MASK),masks_after_K1=s['after'].count(MASK)+1,
             remaining_native_steps=32-s['forward'],native_total_nfe=32,native_replay_exact=True,current_forward_rerun=False,
             initial_k1_quota=5,all_later_quota=4,historic_support_probe_calls=0,historical_baseline_probe_calls=0,
             new_support_probe_calls=0,oracle_full_pool_end_to_end_nfe=None,status=online.get('status','NOT_RUN'),
             online_j=online.get('picked'),reason=online.get('reason')))
        if online.get('status')=='MEASURED':
            assert online['picked'] in [c['j'] for c in s['candidates']] and online['target_events']
            details.append(judge(tokenizer,s,verify_branch(s,native_after(s,baseline)),quality))
            r=verify_branch(s,read(root/'online_selected.json'))
            assert r['j']==online['picked'] and r['timing']=='after'
            r['arm']='online_copy_from_current_risk'
            details.append(judge(tokenizer,s,r,quality))
        if data.get('complete'):
            executed=sum(x['summary']['newly_executed_forward'] for x in details if x['summary']['case']==s['case'])
            assert executed==data['complete']['actual_language_model_forwards']
    full=[d['summary'] for d in details]
    (HERE/'e5e_interventions.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in details))
    csv_out('e5e_frozen_candidates.csv',frozen)
    csv_out('e5e_match_audit.csv',matches)
    csv_out('e5e_repair_comparison.csv',full)
    csv_out('e5e_timing_budget.csv',times)
    write_json('e5e_state_validation.json',dict(states=checks,prior_signal_archived=archived_proof,
         reuse_audit={s['case']:s['reuse']['scans'] for s in PLAN['states']},e5d2='NOT_RUN_preserved'))
    quality_html(PLAN['states'],details)
    write_report(checks,full,times,matches)
    output=[p for p in HERE.glob('e5e_*') if p.is_file() and p.name!='e5e_manifest.json']
    interventions=[r for r in full if r['j'] is not None]
    high=[r for r in interventions if r['arm'] in ('high_support','second_high_support')]
    write_json('e5e_manifest.json',dict(plan_sha256=sha(HERE/'plan.json'),protocol=PLAN['policy'],host='A800-80G',
         pinned_model_sources=PLAN['source_lock'],e5d2_status='NOT_RUN_preserved',e5d2_gate_sha256=PLAN['e5d_gate_sha256'],
         e5d_support_sha256=PLAN['e5d_support_sha256'],archived_support_provenance='E5-D, server22986',
         source_trace_sha256={s['case']:s['source_trace_sha256'] for s in PLAN['states']},
         repair_status={k:v['status']['stage'] for k,v in checks.items()},
         quality_notes_sha256=sha(QUALITY) if QUALITY.exists() else None,
         outcome_counts=dict(offline_k1=sum(r['mode']=='before' for r in interventions),
              after_forward_k1=sum(r['mode']=='after' for r in interventions),
              high_support_arms=len(high),high_support_eliminated=sum(r['target_r3_eliminated'] is True for r in high),
              effective_repairs=sum(r['effectiveness']=='PASS_EXPLORATORY' for r in interventions)),
         source_evidence_hashes={k:v['hashes'] for k,v in checks.items()},
         deliverable_sha256={p.name:sha(p) for p in output}))


ROOT_ARCH=BASE.parents[1]


def write_report(checks,rows,budgets,matches):
    before=[r for r in rows if r['mode']=='before']
    after=[r for r in rows if r['mode']=='after']
    maximum=[r for r in before if r['arm']=='high_support']
    high=[r for r in before if r['arm'] in ('high_support','second_high_support')]
    effective=[r for r in rows if r['effectiveness']=='PASS_EXPLORATORY']
    all_done=all(x['status']['stage']=='complete' for x in checks.values())
    highs_measure=len(maximum)==2
    all_high_fail=highs_measure and all(r['target_r3_eliminated'] is False for r in high)
    successes=sum(r['effectiveness']=='PASS_EXPLORATORY' for r in high)
    reused=[r for r in rows if r['source']=='reused_exact_archive']
    new_forwards=sum(r['newly_executed_forward'] for r in rows)
    offline_k1=[r for r in before if r['j'] is not None]
    online_k1=[r for r in after if r['j'] is not None]
    alternatives=[r for r in offline_k1 if r['target_r3_eliminated'] and r['new_r3']]
    alternatives_note=''.join(f'{r["case"].split("_")[-1]} 的普通对照 j={r["j"]} 打断了原目标句，'
                              '同时产生另一条整句重复，全文 R3 仍为阳性。' for r in alternatives)
    per_arm_notes=[]
    for r in maximum:
        per_arm_notes.append(f'{r["case"].split("_")[-1]} 的最高 Support 分支最终改变 {r["final_change_count"]} 个 IDs，'
            f'i 在 Forward {r["target_i_commit_forward"]} 提交，j 在 Forward {r["j_recommit_forward"]} 恢复旧 ID。')
    states_table=md(('图像','卡','干预前时点','原生提交目标 i','原生首帧计划','完整原生续推 NFE','逐步 ID/提交匹配','归档概率最大偏差'),[
        (s['case'],s['gpu'],f'Forward {s["forward"]} 前',s['i'],s['archived_step']['positions'],
         proof['nfe'] if proof else None,proof['passed'] if proof else None,
         fmt(max(k['confidence_delta_max'] for k in proof['replay'])) if proof else '未测')
        for s in PLAN['states'] for proof in [checks[s['case']]['validation']]])
    report=f"""# E5-E · 定向 Support 的 K1 修复可行性

A800-80G 的卡 0 运行 022，卡 1 运行 007。两卡按共享显存准入。{('两组均完成。' if all_done else '保留已获得的部分结果。')} E5-D2 维持 `NOT_RUN`，原筛选阈值和证据保留。E5-E 是两个固定案例的探索性实验。

## E0 · 原生状态与候选匹配

{states_table}

验收校对真实图片字节、同版 Prompt 的文本与 Token IDs、展开后输入长度、绝对位置和归档 32 步轨迹。每个案例从冻结的 Forward 执行前状态完成原生剩余续推，并逐步核对提交集合、提交 IDs、执行后状态和最终 IDs。首帧真实提交后状态另行保存，用于 E2。007 的置信度存在归档偏差，两条路径的逐步提交和最终 ID 完全一致。

"""+md(('图像','j','词面','词类','相对 i','提交步','本地 MASK','完整词边界','Attention','历史 Support (nat)'),[
        (s['case'],j['j'],j['token_text'].strip(),j['token_type'],j['rel_distance'],j['commit_forward'],
         f'{j["local_mask_num"]}/{j["local_mask_den"]}',j['word_boundary']['status'],
         fmt(j['attention']),fmt(j['support']))
        for s in PLAN['states'] for j in s['candidates']])+"""
本地 MASK 比例取位置 j 前后各 4 个生成位置，排除 j 与 EOS。词边界来自已验收的 Tokenizer 回环。022 的 j86 是同方向同粗词类的近邻，距离差 1。j83 与最高 Support 的 j85 距离相等，分别为标点和功能词，且方向相反。007 的 j35 与 j37 等距离，分别为功能词和普通词，且方向相反。007 的普通对照 j30 从 E5-D 的冻结 C4 池选择，规则是最接近 1 的绝对距离，位置编号用于破同分。表中对照都带探索性不平衡标记。

"""+md(('图像','高 Support j','参考 j','绝对距离差','同侧','同粗词类','提交步差','历史置信度差','局部 MASK 比例差'),[
        (m['case'],m['high_j'],m['control_j'],m['absolute_distance_gap'],m['same_side'],
         m['same_token_class'],m['commit_forward_gap'],fmt(m['commit_prob_gap']),fmt(m['local_mask_fraction_gap']))
        for m in matches])+"""
E2/E3/E4 逐条检查是否具有相同的起始状态、K、位置、剩余步数及 EOS/配额规则。前状态的同位置实验均不等价。后状态存在两条经 SHA 和轨迹验收可复用的跨副本 K1 记录。仅在 E2 的实时规则选中对应位置时复用。首次启动的特殊 Token 清单断言在两卡进入语言模型 Forward 前触发，原日志保留。后续分别使用 E3/E4 采样器注册的特殊 Token 清单与 E5-D 检测器的后端清单。

## E1 · Forward 前离线 Oracle

"""
    headers=('图像','分支','j','剩余生成 NFE','i 最终改变','j 恢复','目标 R3 消除','全文 R1/R2/R3',
        '新增 R1/R2/R3','目标迁移','变化 IDs','有效长度','残留 MASK','质量','有效修复')
    def rt(data):
        return md(headers,[(r['case'],r['arm'],r['j'],r['remaining_generation_nfe'],
            r['target_i_changed'],r['j_restored'],r['target_r3_eliminated'],
            '/'.join(str(r[k]) for k in ('global_r1','global_r2','global_r3')),
            '/'.join(str(r[k]) for k in ('new_r1','new_r2','new_r3')),
            r['target_repeat_relocated'],r['final_change_count'],r['effective_length'],
            r['residual_mask_count'],r['quality'],r['effectiveness']) for r in data])
    report+=rt(before)
    report+='\n'+md(('图像','分支','j','历史 Support (nat)','当轮首帧 p(历史目标 ID)','i 最终提交步','j 重新提交步','续推秒'),[
        (r['case'],r['arm'],r['j'],fmt(r['historical_d_support_nats']),
         fmt(r['live_first_frame_p_i']),r['target_i_commit_forward'],r['j_recommit_forward'],
         fmt(r['latency_seconds'])) for r in before])
    first_q=[]
    for native in (r for r in before if r['arm']=='Native'):
        c=[r for r in high if r['case']==native['case']]
        for r in c:
            first=native['live_first_frame_p_i']
            last=r['live_first_frame_p_i']
            if first is not None and last is not None:
                first_q.append(f'{r["case"].split("_")[-1]} j={r["j"]} 的首帧四项屏蔽口径概率由 {first:.4f} 降到 {last:.4f}，'
                               f'目标 i 最终{"改变" if r["target_i_changed"] else "保留原 ID"}，'
                               f'目标 R3 {"消除" if r["target_r3_eliminated"] else "保留"}。')
    report+=f"""
{''.join(first_q)}

{''.join(per_arm_notes)} 两个最高 Support 分支都没有改变 i 的最终 Token。{alternatives_note}离线 {len(offline_k1)} 条 K1 中，有效修复 {sum(r['effectiveness']=='PASS_EXPLORATORY' for r in offline_k1)} 条，j 恢复 {sum(bool(r['j_restored']) for r in offline_k1)} 条。

022 的 j83 输出无法完整通过 Tokenizer 回环。两个目标副本的 Token 范围逐位保持原 ID，解码文本也仍出现相同的整句重复，因此可确认目标保留。依赖完整映射的新增 R3 归因留空。

E1 所有干预都执行 K1，使用同一真实图、Prompt、位置和原生剩余 NFE。原生配额函数对初始 MASK 数重新分配。022 剩余 9 步，MASK 从 36 增到 37，提交配额为 5、随后八次 4。007 剩余 16 步，MASK 从 64 增到 65，配额为 5、随后十五次 4。原生分支每步 4。EOS 槽固定在位置 127，K1 沿用 E3/E4 的 pre-EOS 特殊 Token 保护。CPU 复核每一步状态链与 MASK 数，两边的总生成预算均为 32。

历史定向 Support 来自 E5-D 的独立 Forward。每个 j 对应一个支持探针。若实际按完整冻结池重选，两个案例各需 12 次探针和 1 次未干预参考，端到端为 45 次 Forward。E5-E 直接使用已冻结的结果，新增选位探针为 0。本轮表中的续推秒只计各分支续推，共享显存与跨服务器历史分支的延迟不可直接比较。

## E2 · Forward 后原生信号时机

"""
    report+=rt(after)
    report+='\n'+md(('图像','时机','已执行前缀 Forward','风险信号','K1 初始 MASK','余下 NFE','首步配额',
        '历史归因探针','新归因探针','重做当步','选中 j','状态'),[
        (t['case'],t['timing'],t['prefix_executed_forward'],t['prior_signal'],t['masks_after_K1'],
         t['remaining_native_steps'],t['initial_k1_quota'],t['historic_support_probe_calls'],t['new_support_probe_calls'],
         t['current_forward_rerun'],t.get('online_j'),t['status']) for t in budgets])
    report+=f"""
上一 Forward 的归档诊断在两个目标上均无可用重复信号。本轮 after-forward 规则只从当前原生首帧的拟提交事件中识别另一个副本，在已经提交且属于冻结池的 Token 里选最近位置，由绝对位置破同分。规则不读历史 Support。执行后状态一经固定，尚有 8 / 15 步。现在 i 已经提交，因此修复只能通过 j 或以后尚未填充的位置完成。首帧是续推原生对照的一部分，K1 不复算当前 Forward。已复用等价归档分支 {len(reused)} 条。用于该时机的原生参考是同机原生回放的尾部。{sum(r['final_change_count']==0 for r in online_k1)}/{len(online_k1)} 个 after-forward K1 得到与原生完全相同的最终 IDs。

## 图文质量与证据边界

"""
    reviewed=[r for r in rows if r['final_change_count'] and r['quality']!='pending']
    report+=md(('图像','时机','分支','句法','视觉事实','信息损失','说明'),[
        (r['case'],r['mode'],r['arm'],r['syntax'],r['quality'],r['information_loss'],r['quality_note'])
        for r in reviewed])
    unresolved=[r for r in rows if r['final_change_count'] and r['quality']=='pending']
    report+=f"""
输出按最终 IDs 去重，并与同一真实原图及原描述逐一对照。相同 IDs 仅表明与原描述一致。不同文本的事实和信息损失由助手定性核查，缺少助手审阅记录的不同文本分支行数为 {len(unresolved)}。未组织独立人工评分。保留目标 R3、出现替代重复或明显信息损失均无法达到有效修复。仅改变标点或大小写还需通过归一化的重复检查。结论来自两个独立图像，同图分支共享状态。

## 统一研究判断

"""
    results=[
        ('1. 高 Support 是否消除目标 R3',
         '探索性有效修复 '+str(successes)+' 条' if successes else ('高 Support 各臂均保留目标 R3' if all_high_fail else '见逐分支的 R3 与质量结果')),
        ('2. 是否优于同距离与跨副本对照',
         '高 Support、同距离低 Support 和跨副本对照均未获得有效修复。同距离对照仍有词类和方向差异'),
        ('3. 首帧概率和最终 Token 的差异',
         '沿 i 的预测、提交时间和最终 ID 分别报告。概率下降本身不计修复'),
        ('4. 句法、视觉事实、完整性',
         '全部分支保留 EOS 且无 MASK。022 三个变体丢失窗洞与材质细节，两个变体出现新增句法问题'),
        ('5. 原生 NFE 内的时机',
         '前一步没有这个风险信号。完成当前 Forward 后仍有预算，i 已写入并冻结'),
        ('6. 作为在线选择指标的证据',
         '固定案例的离线 Oracle 没有修复收益，Support 选位需要额外探针。after-forward 规则也未改变最终输出'),
    ]
    report+=md(('问题','结果'),results)
    if all_high_fail:
        report+="""
## 下一步

依据预设停止条件，暂停把单点 Support 作为独立 Remasking 选择器。本轮只保留位置恢复、提交时点和配额变化作为机制证据。
"""
    elif effective:
        report+="""
## 下一步

把成功的固定状态保留为个案。后续确认需要另建独立图像和预先冻结同 K 对照。
"""
    report+=f"""
本轮新执行语言模型 Forward **{new_forwards}** 次。原生回放、正式续推、归档复用及额外选位成本见逐分支数据和执行记录。

[状态验收](e5e_state_validation.json) · [冻结候选](e5e_frozen_candidates.csv) · [匹配审计](e5e_match_audit.csv) · [逐分支结果](e5e_repair_comparison.csv) · [时机和预算](e5e_timing_budget.csv) · [图文审阅](e5e_quality_review.html) · [执行清单](e5e_manifest.json)
"""
    (HERE/'e5e_report.md').write_text(report)


if __name__=='__main__':
    main()
