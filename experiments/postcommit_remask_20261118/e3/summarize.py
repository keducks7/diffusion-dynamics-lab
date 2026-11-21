"""Verify saved continuations and render the E3 report without model calls."""
import json
from pathlib import Path
import sys

from audit_trajectory import BASE,HERE,MASK,EOS,TOKENIZER,csv_write,read,sha,write
from tokenizers import Tokenizer
sys.path.insert(0,str(BASE/'e2b'))
from judgment import assess

OUT=HERE/'run'
TARGET='target_sentence_repeat_eliminated'


def yes(value):
    return '是' if value is True else '否' if value is False else '—'


def audit_branch(tk,choice,state,result,native):
    before=state['trace'][choice['step']-1]['after']
    assert result['initial_ids_before_remask']==before
    positions=result['positions']
    expected=[] if result['branch']=='A0' else choice['positions_by_k'][result['branch'][-1]]
    assert positions==expected and set(positions)<=set(choice['current_second_copy_positions'])&set(state['legal'])
    assert all(before[p]!=MASK for p in positions)
    initial=[MASK if i in positions else t for i,t in enumerate(before)]
    assert result['initial_ids_after_remask']==initial
    frozen={i:t for i,t in enumerate(initial) if t!=MASK}
    remaining=choice['remaining_native_steps']
    assert len(result['trace'])==result['actual_remaining_forward']==remaining
    assert result['actual_total_trajectory_forward']==choice['step']+remaining==32
    assert result['extra_forward']==0 and result['valid_completion']
    n=initial.count(MASK)
    assert result['initial_masks']==n==len(positions)+before.count(MASK)
    q,r=divmod(n,remaining)
    assert result['quota']==[q+int(i<r) for i in range(remaining)]
    archive=state['trace'][choice['step']:]
    for j,frame in enumerate(result['trace']):
        assert frame['forward']==choice['step']+j+1 and initial==frame['before']
        assert len(frame['positions'])==len(set(frame['positions']))==result['quota'][j]
        for p,tid in zip(frame['positions'],frame['proposed'],strict=True):
            assert initial[p]==MASK and p<127 and tid not in (EOS,MASK)
            initial[p]=tid
        assert initial==frame['after'] and initial.count(MASK)==frame['masks_remaining']
        if result['branch']=='A0' and native['passed']:
            assert all(frame[k]==archive[j][k] for k in ('before','after','positions','proposed'))
    assert initial==result['raw_ids_after'] and MASK not in initial and initial.index(EOS)==state['eos_position']==127
    assert all(initial[i]==v for i,v in frozen.items())
    assert tk.decode(initial[:127],skip_special_tokens=True)==result['final_text']
    outcome=assess(tk,state,dict(raw_ids_after=initial,metrics_after={'text':result['final_text']}))
    assert all(result[k]==v for k,v in outcome.items())


def main():
    plan=read(HERE/'input.json')
    audit=read(HERE/'e3_trajectory_audit.json')
    deployment=read(HERE/'deployment.json')
    status=read(HERE/'launcher_state.json')
    assert audit['passed'] and plan['panel_sha256']==sha((BASE/'e1_cases.jsonl').read_bytes())
    assert sha((HERE/'input.json').read_bytes())==deployment['frozen_input_sha256']
    assert all(sha((BASE/f).read_bytes())==d for f,d in audit['source_sha256'].items())
    native=read(OUT/'e3_native_replay.json') if (OUT/'e3_native_replay.json').exists() else dict(rows={})
    if not native['rows']:native.update(status='not_executed',reason=status['stage'])
    done=read(OUT/'complete.json') if (OUT/'complete.json').exists() else None
    if done:assert status['stage']=='complete'
    tk=Tokenizer.from_file(str(TOKENIZER))
    rows=[]
    traces=[]
    for c in plan['candidates']:
        ident=f"{c['case_id']}_{c['timing']}"
        meta={k:c[k] for k in ('case_id','timing','step','remaining_native_steps')}
        if c['status']!='eligible':
            rows.append(dict(meta,branch='—',status=c['status'],reason=c['reason']))
            continue
        state=plan['states'][c['case_id']]
        for tag in ('A0','A1','A2'):
            path=OUT/'branches'/f'{ident}_{tag}.json'
            replay=native['rows'].get(ident)
            if not path.exists() or not replay:
                rows.append(dict(meta,branch=tag,status='not_executed',
                    reason='native_replay_mismatch' if replay and not replay['passed'] else status['stage']))
                continue
            result=read(path)
            audit_branch(tk,c,state,result,replay)
            if tag!='A0':assert replay['passed']
            rows.append(dict({k:v for k,v in result.items() if k!='trace'},**{'remaining_native_steps':meta['remaining_native_steps']},
                status='measured' if replay['passed'] else 'native_replay_mismatch',raw_artifact_sha256=sha(path.read_bytes())))
            traces.append(dict(result,passed_native_gate=replay['passed']))
    if done:
        assert sum(r['actual_remaining_forward'] for r in traces)==done['live_forward']
        assert sum(r['status']=='measured' and r['branch']=='A0' for r in rows)==done['replay_pairs_passed']
    write(HERE/'e3_native_replay.json',native)
    csv_write(HERE/'e3_timing_results.csv',rows)
    with (HERE/'e3_intervention_trajectories.jsonl').open('w') as f:
        for row in traces:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')

    interventions=[r for r in rows if r['branch'] in ('A1','A2') and r['status']=='measured']
    contrasts=[]
    for a in (r for r in interventions if r['timing']=='T1'):
        b=next((r for r in interventions if r['timing']=='T2' and all(r[k]==a[k] for k in ('case_id','branch','positions'))),None)
        if b:
            contrasts.append(dict(case_id=a['case_id'],branch=a['branch'],positions=a['positions'],
                early=a[TARGET],later=b[TARGET],early_restored=a['original_token_restored_count'],
                later_restored=b['original_token_restored_count'],early_remaining=a['remaining_native_steps'],
                later_remaining=b['remaining_native_steps']))
    trigger=any(c['early'] is not None and c['later'] is not None and c['early']!=c['later'] for c in contrasts)
    probes=read(HERE/'e3_context_measured.json') if (HERE/'e3_context_measured.json').exists() else None
    reason='clear_matched_timing_difference' if trigger else 'no_clear_paired_timing_difference'
    csv_write(HERE/'e3_context_probes.csv',probes if probes else [dict(condition=arm,status='not_executed',reason=reason)
        for arm in ['Real Image','Blank Image','Mismatched Image','Perturbed first-copy text']])
    visual=read(HERE/'e3_visual_review_results.json')
    final_reference=archived_matches(plan,interventions)
    csv_write(HERE/'e3_t3_matched_reference.csv',final_reference)
    render(plan,audit,status,rows,done,interventions,contrasts,trigger,probes,visual,final_reference)
    def optional(p):
        return read(p) if p.exists() else None
    outputs={p.name:sha(p.read_bytes()) for p in sorted(HERE.glob('e3_*')) if p.is_file() and p.name!='e3_manifest.json'}
    write(HERE/'e3_manifest.json',dict(model='GSAI-ML/LLaDA-V',
        model_revision=plan['model_revision'],vision_revision=plan['vision_revision'],seed=plan['seed'],temperature=0,
        L=128,B=128,S=32,source_hash_lock=read(HERE/'source_lock.json'),source_sha256=audit['source_sha256'],
        panel_sha256=plan['panel_sha256'],trajectories_sha256={k:v['archived_trace_sha256'] for k,v in audit['summary'].items()},
        each_branch_native_forward_budget=True,extra_forward_per_branch=0,deployment=deployment,gpu_launcher=status,
        weights=optional(HERE/'weight_verification.json'),environment=optional(OUT/'environment.json'),
        online=done,timing_pair_contrasts=contrasts,archived_T3_exact_position_references=final_reference,
        context_gate_triggered=trigger,context=probes,
        full_original_generations_rerun=0,independent_human_visual_review_n=0,deliverable_sha256=outputs))


def archived_matches(plan,interventions):
    historical={}
    records=(BASE/'e2b/e2b_trajectories.jsonl').read_text().splitlines()
    for raw in records:
        row=json.loads(raw)['summary']
        if row['arm'] not in ('NoEdit','Gate1 replay'):
            historical[(row['case_id'],tuple(row['positions']))]=row
    executed={(x['case_id'],x['timing'],tuple(x['positions'])):x for x in interventions}
    rows=[]
    for c in plan['candidates']:
        if c['status']!='eligible':
            continue
        for positions in c['positions_by_k'].values():
            orig=historical.get((c['case_id'],tuple(positions)))
            current=executed.get((c['case_id'],c['timing'],tuple(positions)))
            rows.append(dict(case_id=c['case_id'],timing=c['timing'],positions=positions,
                exact_T3_positions_available=orig is not None,
                T3_target_eliminated=orig[TARGET] if orig else None,
                T3_restored_tokens=orig['restored_token_count'] if orig else None,
                T3_budget=orig['total_forward'] if orig else None,
                T3_reconstruction_forward=orig['reconstruction_forward'] if orig else None,
                online_target_eliminated=current[TARGET] if current else None))
    return rows


def render(plan,audit,status,rows,done,interventions,contrasts,trigger,probes,visual,final_reference):
    lines=['# E3 · LLaDA-V 整句重复的形成时机与上下文锁定','',
           '固定两个由 P2 保存的 Vanilla 状态。原始配置为 L128 / B128 / S32，使用原始 COCO 图像与描述提示词。','',
           '## E3-A · 形成时刻','',
           '|状态 / 图像|首副本首次–末次提交|第二副本首次–末次提交|局部重复 / 剩余 Forward|整句重复 / 剩余 Forward|',
           '|---|---:|---:|---:|---:|']
    for case,m in audit['summary'].items():
        lines.append(f"|{case} / {m['image_id']}|{m['copy1_first']}–{m['copy1_last']}|{m['copy2_first']}–{m['copy2_last']}|"
            f"{m['partial_step']} / {32-m['partial_step']}|{m['sentence_step']} / {32-m['sentence_step']}|")
    lines+=['','64 帧的完整前后状态和提交日志逐步一致，每步提交 4 个位置。两条轨迹的 EOS 都在第 1 次 Forward 固定于位置 127，'
           '遮盖的答案区继续填充到第 32 次。没有保存原 RNG 快照，记录的 Vanilla 配置为温度 0 的无噪声路径。','',
           '022 的第二副本在第 9 次已完整，首副本到第 19 次才开始提交。“第二”指输出文本位置。'
           '007 的首副本第 9 次完整，第二副本直到最后一步才补齐。前两次局部事件对应的片段均延续到最终整句重复。','',
           '检测器独立枚举当前帧中可回环的连续已提交词，词边界要求由当前可见字符确认。'
           '局部重复至少连续四词，完整句子还需可见的句首边界和终止标点。'
           '冻结的最终 Token 范围用于归属检测事件，不补全中间 MASK。'
           '详细过程见[热力图与逐步时间线](e3_timeline.html)。','',
           '|状态|时机|已完成原生 Forward|剩余|当前可见片段|K=1 / K=2 位置|','|---|---|---:|---:|---|---|']
    for c in plan['candidates']:
        k=c['positions_by_k']
        lines.append(f"|{c['case_id']}|{c['timing']}|{c['step'] if c['step'] is not None else '—'}|"
                     f"{c['remaining_native_steps'] if c['remaining_native_steps'] is not None else '—'}|"
                     f"{' '.join(c.get('trigger_signature',[])) or '—'}|{k.get('1','—')} / {k.get('2','—')}|")
    lines+=['','T2 按规则取晚于 T1、第一个第二副本新增提交且仍有局部重复和至少两次剩余 Forward 的观测状态。'
           '022 在 T1 前第二副本已经全部提交，因此没有符合规则的 T2。T3 只有历史 E2-B 终态诊断，'
           '其额外四次调用包含两次重建阶段调用，不能并入在线预算。','',
           '## E3-B · 同预算时机反事实','',
           '|状态 / 时机|分支|状态|实际剩余 NFE|旧 Token 恢复|目标消失|全文 R3 无|迁移 / 新 R1 / R2 / R3|',
           '|---|---|---|---:|---|---|---|---|']
    for r in rows:
        if r['branch']=='—':continue
        restored=f"{r['original_token_restored_count']}/{len(r['positions'])}" if r.get('positions') else '—'
        lines.append(f"|{r['case_id']} / {r['timing']}|{r['branch']}|{r['status']}|{r.get('actual_remaining_forward','—')}|"
            f"{restored}|{yes(r.get(TARGET))}|{yes(r.get('global_r3_free'))}|"
            f"{' / '.join(yes(r.get(k)) for k in ('same_sentence_repeat_relocated','new_r1','new_r2','new_r3'))}|")
    if done:
        lines+=['',f"实测 {len(interventions)} 个在线干预、{done['replay_pairs_passed']} 个通过的 Native 续跑。"
                 f"这批 GPU 共调用 {done['live_forward']} 次 Forward，每条有效分支合计仍为 32 次。"
                 'Native 验收逐步核对状态、提交位置、候选 IDs 和最终 IDs。']
    else:
        lines+=['',f"GPU 阶段为 {status['stage']}，当前有 {len(interventions)} 个通过 Native gate 的在线干预。"
                 '形成时刻证明存在可观察窗口。早期修复效果仍待实测。']
    if contrasts:
        lines+=['','|同状态、同位置|位置|早/晚剩余预算|早/晚旧 ID 恢复|早/晚目标消失|',
                '|---|---|---:|---:|---|']
        for c in contrasts:
            lines.append(f"|{c['case_id']} {c['branch']}|{c['positions']}|{c['early_remaining']} / {c['later_remaining']}|"
                         f"{c['early_restored']} / {c['later_restored']}|{yes(c['early'])} / {yes(c['later'])}|")
    lines+=['','A0 延续原生掩码排名和配额。A1/A2 只撤销已提交位置，采用原生配额函数重新分派剩余 MASK，'
           '保留已观察的 EOS 并排除新提前终止。干预前概率可复用对应 A0 的第一次 Forward。'
           '日志中的提交时 top-1 与终态未遮盖 probe 来自不同状态。','',
           '|状态 / 时机|位置|真实提交时 top-1|本时机原位未遮盖概率|历史终态未遮盖概率|',
           '|---|---:|---:|---:|---:|']
    historical=read(BASE/'e2b/input.json')
    for c in [c for c in plan['candidates'] if c['status']=='eligible']:
        state=plan['states'][c['case_id']]
        by_pos={r['token_position']:r for r in state['native_commit_rows']}
        tail=historical['states'][c['case_id']]['source_probe']['all_old_token_probabilities_before']
        control=next(r for r in rows if r['case_id']==c['case_id'] and r['timing']==c['timing'] and r['branch']=='A0')
        prob=control.get('pre_intervention_old_token_probability',{})
        for pos in sorted({i for ps in c['positions_by_k'].values() for i in ps}):
            old=by_pos[pos]['native_top1_confidence_at_commit']
            mid=f"{prob[str(pos)]:.6f}" if str(pos) in prob else '—'
            lines.append(f"|{c['case_id']} / {c['timing']}|{pos}|{old:.6f}|{mid}|{tail[pos]:.6f}|")
    lines+=['','历史 E2-B 终态 46 个有效分支中，43 个完全恢复原 IDs，目标消失 0 次。'
           '终态没有剩余原生步数。下表仅匹配完全相同的遮盖位置，终态使用四次额外调用。','',
           '|中间时机|位置|在线目标消失|同位置终态目标消失|同位置终态原 ID 恢复|',
           '|---|---|---|---|---|']
    for r in final_reference:
        rest=r['T3_restored_tokens']
        lines.append(f"|{r['case_id']} {r['timing']}|{r['positions']}|{yes(r['online_target_eliminated'])}|"
                     f"{yes(r['T3_target_eliminated'])}|{str(rest)+'/'+str(len(r['positions'])) if rest is not None else '—'}|")
    lines+=['',
           '## E3-C · 上下文机制','']
    if not probes:
        lines+=['本轮尚无独立上下文探测。'
                 + ('有同状态同位置的时机差异待跟进。' if trigger else '目前没有清晰的实测时机差异触发此阶段。')]
    else:
        lines+=['逐条件概率、rank、margin 和条件记录见[上下文探测](e3_context_probes.csv)。']
    lines+=['','## 视觉质量审阅 · 独立 P5-V 离线面板','',
            '沿用现有匿名材料，每种现象取固定排序中第一张尚未入选的原图。共 5 张图、20 条匿名文本。'
            '以下为助手逐图核验的定性记录，独立人工复核为待审。未调用 VLM 评分器。','',
            '|编号 / 图像|入选现象|核验与信息变化|','|---|---|---|']
    strata=dict(word_repaired='词重复修复',word_unrepaired='词重复保留',token_changed_same_label='Token 变化但重复标签不变',
                real_control_differs='真实与控制图输出不同',sentence_retained='整句重复保留')
    for r in visual['results']:
        lines.append(f"|{r['review_id']} / {r['image_id']}|{strata[r['stratum']]}|{r['confirmed']} {r['shared_errors']} "
                     f"{r['anonymous_differences']} {r['information_loss']}|")
    lines+=['','披萨描述的改写改善了措辞，形状错误仍在。滑板例的视觉条件改变了部分输出，各臂仍保留与鞋标冲突的品牌描述。'
            '小面板未确认真实图让修复后的描述更符合图像。原图和文本见[匿名审阅](e3_visual_review.html)。','',
            '## 最终研究判断','']
    successes=sum(r[TARGET] is True for r in interventions)
    restored=sum(r['original_token_restored_count'] for r in interventions)
    selected=sum(len(r['positions']) for r in interventions)
    improved_matches=sum(r['online_target_eliminated'] is True and r['T3_target_eliminated'] is False for r in final_reference)
    h2='SUPPORTED（固定窗口内的可行性）' if improved_matches else 'NOT_SUPPORTED（本轮已测窗口）' if done and interventions and not successes else 'INCONCLUSIVE'
    recovery=f'{restored}/{selected}' if selected else '尚无实测'
    eliminated=f'{successes}/{len(interventions)}' if interventions else '尚无实测'
    lines+=['- **H1 · INCONCLUSIVE。** 终态高恢复已测得，是否在形成后增强需配对时机结果，'
            f'在线旧 ID 恢复为 {recovery}。历史终态和在线预算有差异。',
            f'- **H2 · {h2}。** 两条轨迹均有早于完整句子的局部触发，共三个符合规则的时刻。'
            f'在线目标消失为 {eliminated}。同预算仅指每条轨迹总调用数。',
            '- **H3 · INCONCLUSIVE。** 提交时、冻结中间态及终态概率分别记录。隔离首副本影响需要独立上下文对照。',
            '- **H4 · INCONCLUSIVE。** 离线面板的部分措辞和重复有改变，持续的事实错误仍可见。独立人工复核 0/5。','',
            '结论限于两条固定 LLaDA-V Vanilla 轨迹与所测位置。']
    (HERE/'e3_report.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    main()
