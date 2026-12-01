"""Verify and publish the read-only E6 A1/A2/A3 analysis."""
import csv
import html
import json
from freeze import HERE, BASE
from native import PLAN, MASK, EOS, TK, collect, controls, longest, read, runs, sha
from recovery import calculate_recovery, eos_audit
from feasibility import prepare as feasibility


def write_json(name,obj):
    (HERE/name).write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+'\n')


def csv_out(name,rows):
    keys=list(dict.fromkeys(k for row in rows for k in row)) or ['status']
    with (HERE/name).open('w',newline='') as f:
        w=csv.DictWriter(f,keys)
        w.writeheader()
        for row in rows:
            w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in row.items()})


def fmt(x,places=4):
    return '—' if x is None else f'{x:.{places}g}'


def md(headers,rows):
    def fmt_row(vals):
        return '| '+' | '.join(str('—' if v is None else v).replace('|','\\|').replace('\n',' ') for v in vals)+' |'
    return '\n'.join([fmt_row(headers),fmt_row(['---']*len(headers)),*[fmt_row(row) for row in rows]])+'\n'


def threshold_live(e):
    return e['introduced_vs_before'] and e['predicted_mask_count']>0


def first_event(sample,phase,kind,anchor=True,live=False):
    es=[e for e in sample['events'] if e['phase']==phase and e['kind']==kind and
        (e['target_attributed_offline'] or not anchor) and (threshold_live(e) or not live)]
    return min((e['forward'] for e in es),default=None)


def full_position_rows(samples):
    out=[]
    for case in PLAN['primary']:
        s=samples[case]
        final=s['final']
        for copy in ('first','later'):
            for p in s['target'][copy+'_legal_positions']:
                fc=[r['forward'] for r in s['trace'] if r['before'][p]==MASK]
                first=next(r['forward'] for r in s['trace'] if p in r['positions'])
                assert fc==list(range(1,first+1))
                top=[s['top'][t]['predicted_ids'][p] for t in fc]
                out.append(dict(record_type='full_sentence_token_series',case=case,role='repeat_copy',
                          selection_key=case+':full:'+copy,position=p,actual_commit_forward=first,
                          axis_forwards=fc,top1_while_masked=top,
                          confidence_while_masked=[s['top'][t]['confidence'][p] for t in fc],
                          top1_matching_commit_frames=[t for t,val in zip(fc,top,strict=True) if val==final[p]],
                          longest_consecutive_matching_commit_id=longest(v==final[p] for v in top),
                          commit_id=final[p],decoded_native_token=TK.decode([final[p]],skip_special_tokens=False)))
    return out


def after_initial_motif(rows,case,side):
    name=case+':'+side
    return [r for r in rows if r['record_type']=='phrase_forward' and r['selection_key']==name and
            r['case']==case and r['role']=='repeat_copy']


def semantic_review(samples):
    result={}
    for case in PLAN['primary']:
        s=samples[case]
        t=first_event(s,'Committed','Sentence_R3')
        x=s['trace'][t-1]['before']
        phrases,sentences,bad=runs(tuple(x))
        # These are observations of actual clauses before the target repeat,
        # referenced in the accompanying manual language review.
        notes={
            'Vanilla_S32_022':('开头已写出有尖顶的高塔和发光钟面两条独立图像陈述。钟针之后仍有长段 MASK，描述整体尚未定稿。'),
            'Vanilla_S32_007':('街景主题已经写出，部分位置句已有句号。主体多处仍是 “A.”，同时存在 MASK，不能据此认为整段语义已完成。')
        }
        result[case]=dict(case=case,before_forward=t,
             complete_sentence_occurrences=sum(len(v) for v in sentences.values()),invalid_chunks=bad,
             text_before_repeat=TK.decode(x[:x.index(EOS)],skip_special_tokens=False),
             review='assistant qualitative reading of actual committed text',judgment=notes[case])
    return result


def render(samples,recovery):
    parts=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>E6 Token 时间线</title>',
           '<style>body{font:15px system-ui;margin:2rem auto;max-width:1100px;padding:0 1rem}'
           'h1,h2,h3{line-height:1.2}.scroll{overflow:auto;margin:0.8rem 0 1rem}table{border-collapse:collapse}'
           'th{font-size:10px;min-width:13px}th.step{position:sticky;left:0;background:white;z-index:1}'
           'td{height:14px;min-width:13px;border:1px solid #ddd}.locked{background:#2563ad}.hit{background:#6daade}'
           '.other{background:#f7b778}.gap{background:#d7d7d7}.diff{background:#da633f}.same{background:#f0f4f8}'
           '.shift{box-shadow:inset 0 0 0 2px #7369a8}.masked_diff{background:#a62e24}'
           '.tag{display:inline-block;border:1px solid #ddd;padding:0.18rem}.arrow{color:#344f87}'
           '</style><h1>E6 固定案例逐步 Token 时间线</h1>']
    parts.append('<p>位置从 0 开始。原生图的深蓝表示已提交，浅蓝表示当前 MASK 的 Top-1 与归档原 ID 相同，橙表示不同。比较图中红色是与当前步原生的解析视图差异，深红要求两臂均仍为 MASK。紫框是该步保留状态不同。灰色表示归档缺测。</p>')
    arm_names={'A_native':'原生','B_risk_veto':'风险 veto','D_target_t2m':'目标 T2M',
               'E_context_no_hold':'背景 T2M','E_context_hold':'背景 T2M + Hold'}
    for case in PLAN['primary']:
        s=samples[case]
        target=s['target']
        coords=sorted(set(target['first_legal_positions']+target['later_legal_positions']))
        def header(positions):
            return '<div class="scroll"><table><thead><tr><th class="step">F</th>'+''.join(f'<th>{p}</th>' for p in positions)+'</tr></thead><tbody>'
        parts.append(f'<h2>{html.escape(case)}</h2><p class="arrow">{html.escape(" ".join(target["words"]))}</p>')
        parts.append('<h3>目标两副本的原生预测适配</h3>'+header(coords))
        for f in s['trace']:
            t=f['forward']
            fc=s['top'][t]
            cells=[]
            for p in coords:
                tag='locked' if f['before'][p]!=MASK else ('hit' if fc['predicted_ids'][p]==s['final'][p] else 'other')
                desc=f'F{t} · {p} · 执行前 ID {f["before"][p]} · 原 ID {s["final"][p]}'
                if f['before'][p]==MASK:
                    desc+=f' · 当步 Top-1 {fc["predicted_ids"][p]} · 概率 {fc["confidence"][p]:.4f}'
                cells.append(f'<td class="{tag}" title="{html.escape(desc)}"></td>')
            parts.append(f'<tr><th class="step">{t}</th>'+''.join(cells)+'</tr>')
        parts.append('</tbody></table></div>')
        for arm,title in arm_names.items():
            steps=[r for r in recovery if r['case']==case and r['arm']==arm]
            parts.append(f'<h3>{title} · 全序列与原生差异</h3>'+header(range(128)))
            for row in steps:
                t=row['forward']
                missing=set(row['whole_view_missing_positions'])
                diff=set(row['whole_view_diff_positions'])
                shared=set(row['common_mask_prediction_diff_positions'])
                shifted=set(row['target_retained_state_diff_positions'])
                cells=[]
                for p in range(128):
                    tag='gap' if p in missing else ('masked_diff' if p in shared else ('diff' if p in diff else 'same'))
                    if p in shifted:tag+=' shift'
                    desc=f'F{t} · {p} · {tag} · {row["prediction_source"]}'
                    cells.append(f'<td class="{tag}" title="{html.escape(desc)}"></td>')
                parts.append(f'<tr><th class="step">{t}</th>'+''.join(cells)+'</tr>')
            parts.append('</tbody></table></div>')
    parts.append('</html>')
    (HERE/'e6_case_timeline.html').write_text('\n'.join(parts)+'\n')


def main():
    assert sha(HERE/'plan.json')==read(HERE/'seal.json')['plan_sha256']
    for name,key in (('E5-F/e5f_manifest.json','e5f_manifest_sha256'),('E5-E/e5e_manifest.json','e5e_manifest_sha256'),
                     ('E5-D/e5d_repair_gate.json','e5d2_gate_sha256'),('E5-A/input.json','e5a_plan_sha256'),
                     ('e1_taxonomy.csv','e1_taxonomy_sha256')):
        assert sha(BASE/name)==PLAN[key]
    assert read(BASE/'E5-D/e5d_repair_gate.json')['status']=='NOT_RUN'
    fstates={s['case']:s for s in read(BASE/'E5-F/plan.json')['states']}
    native,steps,events=collect(fstates)
    control,stability,profiles=controls(native)
    full=full_position_rows(native)
    recovery,recovery_summary=calculate_recovery(fstates)
    eos=eos_audit(native)
    semantics=semantic_review(native)
    legs,eligible=feasibility(native,control)
    assert not any(eligible.values())
    csv_out('e6_native_timeline.csv',steps)
    csv_out('e6_predicted_phrase_events.csv',events)
    csv_out('e6_commitment_stability.csv',stability+full)
    csv_out('e6_intervention_recovery.csv',recovery)
    csv_out('e6_normal_phrase_controls.csv',control)
    csv_out('e6_eos_length_audit.csv',eos)
    write_json('e6_structured_gate.json',dict(status='NOT_RUN',conditions=legs,eligible=eligible,
        reason='No fully legal independent pilot: same-state nonrepeat same-K span missing for both T2M rows, or K/control requirement fails for Deferral.',
        design_scope='Do not run new GPU or expand K'))
    render(native,recovery)
    report(native,steps,events,control,stability,full,recovery_summary,eos,semantics,legs)
    targets=[p for p in HERE.glob('e6_*') if p.is_file() and p.name!='e6_manifest.json']
    write_json('e6_manifest.json',dict(frozen_plan_sha256=sha(HERE/'plan.json'),policy=PLAN['policy'],
       preserved={k:PLAN[k] for k in ('e5e_manifest_sha256','e5f_manifest_sha256','e5d2_gate_sha256')},
       e5d2='NOT_RUN_unchanged',e6b='NOT_RUN',new_gpu_forwards=0,archive_cases=len(native),
       complete_predictive_cases=sum(bool(s['top']) for s in native.values()),
       committed_timeline_steps=len(steps),predictive_timeline_steps=sum(x['current_mask_top1'] is not None for x in steps),
       screening_events=len(events),recovery_frame_count=len(recovery),
       word_length_matched_normal_images=len({r['case'] for r in control if r['role']=='ordinary_copy'}),
       eos_rows=len(eos),visual_semantic_reading=semantics,
       deliverable_sha256={p.name:sha(p) for p in targets}))


def report(samples,steps,events,control,stability,full,recovery,eos,semantics,legs):
    counts={c:(len(s['trace']),len(s['top'])) for c,s in samples.items()}
    paper=f"""# E6 · LLaDA-V 整句重复的形成时间与结构化持续性

E6-A 使用 12 张独立图像的真实归档。{sum(bool(s['top']) for s in samples.values())} 张有全部 MASK 预测和置信度，另外 5 张仅有提交记录。运行了 {len(steps)} 个原生状态的离线分析，新增模型 Forward 为 **0**。E5-D2 维持 `NOT_RUN`，E5-E 和 E5-F 的清单与结果均通过原 SHA 复核。

## A1 · 预测、计划与真实提交

"""+md(('图像','协议','已提交轨迹步数','完整 Top-1 步数','终点整句阳性','终点 Token 回环','目标 D1 部分 / 整句','目标 D2 部分 / 整句','实际目标整句'),[
        (c,s['spec']['condition'],*counts[c],s['spec']['terminal_sentence_positive'],s['spec']['e1_terminal_roundtrip'],
         ' / '.join(fmt(first_event(s,'D1',k,live=True)) for k in ('Partial_R3','Sentence_R3')) if s['top'] and s['target'] else '未测',
         ' / '.join(fmt(first_event(s,'D2',k)) for k in ('Partial_R3','Sentence_R3')) if s['target'] else '无合法目标锚点',
         first_event(s,'Committed','Sentence_R3')) for c,s in samples.items()])+"""
D0 读当步前已提交片段。D1 把当步原生 Top-1 写入仍为 MASK 的位置，屏蔽禁用 ID，按严格词边界与局部 decode/re-encode 回环寻找暂态重复。D1_high 沿用既有 0.70 阈值，低于阈值的位置留为 MASK。D2 仅暂写本步原生计划提交的 ID，并减去当步前已出现的相同事件。Committed 读取实际写入后的文本。D1 的提前预警只计新事件，且命中区间至少包含一处当步预测的 MASK。最终文本和目标区间只在以上检测完成后用于归因和匹配，未写回任何历史 MASK。

"""
    focus=[]
    for c,p in PLAN['primary'].items():
        sample=samples[c]
        latest=p['first_forward']
        left=after_initial_motif(stability,c,'first')
        right=after_initial_motif(stability,c,'second')
        target=left if c.endswith('022') else right
        peaks=[r for r in target if r['forward']<latest]
        best=max(peaks,key=lambda r:(len(r['noncommitted_word_id_agreement']),-r['forward']))
        new_earliest=first_event(sample,'D2','Partial_R3',anchor=False)
        invalid=sum(row['invalid_tokenizer_runs']['D1']>0 for row in sample['steps'] if row['forward']<latest)
        word_count=len(best['noncommitted_word_id_agreement'])
        fc=lambda side: min(r['forward'] for r in side if r['full_words_committed_after']==7)
        earliest_hi=first_event(sample,'D1_high','Partial_R3',live=True)
        i=p['target']
        commit_i=next(f['forward'] for f in sample['trace'] if i in f['positions'])
        assert latest==commit_i==first_event(sample,'D2','Partial_R3')
        focus.append((c,latest,commit_i,first_event(sample,'Committed','Sentence_R3'),
            new_earliest,fc(left),fc(right),best['forward'],word_count,
            ' '.join(best['noncommitted_word_id_agreement']),earliest_hi,f'{invalid}/{latest-1}'))
    paper+=md(('案例','首次目标警告 D2','风险位 i 实际提交','首次目标整句可见','任意短语 D2 起点','第一核心短语齐','第二核心短语齐',
       'D2 前最多坐标对应词的 F','同帧未定词数','对应词','首次目标 D1_high 新部分事件','D2 前 D1 含未通过回环片段'),focus)
    late07=[r for r in full if r['case']=='Vanilla_S32_007' and r['actual_commit_forward']>17]
    late=[]
    for r in late07:
        t=r['actual_commit_forward']
        streak=longest(r['top1_while_masked'][f-1]==r['commit_id'] for f in range(17,t+1))
        late.append((r['selection_key'].split(':')[-1],r['position'],r['decoded_native_token'].strip(),t,
                     [f for f in r['top1_matching_commit_frames'] if f>=17],streak))
    other=[e for e in samples['Vanilla_S32_007']['events'] if e['phase']=='Committed' and
           e['introduced_vs_before'] and not e['target_attributed_offline']]
    grouped={}
    for e in other:
        if e['kind']=='Sentence_R3' or e['forward']<17:
            key=(e['kind'],' '.join(e['words']))
            grouped.setdefault(key,e)
    paper+="""
022 的第二副本核心七词在 F6 齐备，第一副本到 F24 才齐。F20 的第一副本有 4 个尚未提交的参考词在同一次预测中坐标一致，包含重复出现的功能词。007 的第二核心七词在 F17 齐。在 F15，原位置共同预测了 5 个当时仍含 MASK 的参考词，F16 有 4 个，部分子词位置跨步保持。以上坐标对应统计是事后关联，词边界条件由当步视图另外核验。两个目标核心短语都未在尚含 MASK 时通过整段严格边界判定，不能把这些共同对应词当作提前获得了一个合法的重复短语触发。

D1 全预览在两个目标 D2 前的每个 Forward 都包含未通过回环的片段。D1/D1_high 的可解析事件仍有效，缺失区间无法用于否定潜在模型预测。表中没有观测到目标的可用提前命中。D2 首次警告到目标整句实际可见相隔 3 步（022）和 15 步（007）。

### 007 在 F17 之后仍待提交的目标句位置

"""+md(('副本','位置','原生 Token','实际提交','F17 起与最终 ID 一致的当步 Top-1','最长相邻一致窗口'),late)+"""
已经写入的位置在后续步为冻结状态。上表只分析 F17 后仍有 MASK 的位置。完整 Token 逐步概率和预测 ID 保存在 [稳定性表](e6_commitment_stability.csv)。

### 007 的其他已提交副本

"""+md(('类型','词序列','首次实际可见','第一坐标','第二坐标'),[(k,w,e['forward'],e['first'],e['second']) for (k,w),e in grouped.items()])+"""
F17 关注的配对属于预先指定的目标。其他配对可更早进入可见状态，例如 F8 的 “side of the image”。F30 和 F31 已形成其余整句副本，目标整句到 F32 才成立。补充阳性未保存预提交全词表候选，保留真实 D2 和提交时间线。最终回环不通过的样本不构造具体目标坐标。

## A2 · 单点干预后的恢复

"""+md(('案例','分支','位置','重新预测 / 恢复原候选 / 实际提交','首帧共同 MASK 上的目标差异 / 分母',
    '首帧全区解析差异数','首次目标预测/解析差异','从此直到结尾可证明与原生相同',
    '同一步回归的目标位置数峰值','两边连续均为 MASK 的峰值','全覆盖帧','终态目标内 / 外变化'),[
        (r['case'],r['arm'],r['tracked_position'],
        ' / '.join(fmt(r[k]) for k in ('first_prediction_after_action','first_prediction_restoring_original_id','actual_recommit')),
        f'{r["first_affected_target_prediction_count"]}/{r["first_target_common_mask_den"]}',
        r['first_resolved_view_change'],r['first_target_resolved_view_effect'],r['stable_target_resolved_view_match'],
        r['max_joint_realigned_target_view'],r['max_joint_realigned_shared_mask_predictions'],
        f'{r["fully_observed_target_frames"]}/{r["total_frames"]}',
        f'{len(r["final_changed_target_positions"])}/{len(r["final_changed_outside_target_positions"])}') for r in recovery])+"""
解析视图在已提交位置使用实际 ID，在仍 MASK 的位置使用当步保存的 Top-1。只有两臂在相邻步都仍为 MASK 的位置，才计为纯预测同步回归。普通 Context T2M 的首帧复用相同输入且尚未执行 Hold 选择的预测，核对首帧计划及 i/j 预测后才使用。后续仅有 i/j 和真实提交处的预测，缺测不填补。最后几步即使能够确认相同，也只能说明从那一帧起有完整证据。

风险 veto 与目标 T2M 未改动首次共同 Forward 的 logits，影响来自写入和后续状态。022 的 i 在 F25 重新预测并写回，007 在 F18 写回。022 的 Context T2M／Hold 首帧在 10 个共同 MASK 中改变 4 个目标区间预测，007 为 1/6。Hold 期间两个 j 在首帧就预测原 ID，至下一轮才写回。022 的目标 T2M 与 Hold 各出现单步两个仍 MASK 位置恢复原生预测的记录。007 的目标 T2M 在整个可比目标区间没有解析视图差异，只有实际写入时序变化。

022 的干预最终在句对之外保留 12 或 19 个变化位置，目标句对内部完全复原。007 的这些分支最终都与原生相同。共同回归、已提交位置冻结和普通提交竞争同时存在。两条独立图像与单步干预的轨迹不足以确立稳定吸引子。

## A3 · 同条件正常短语对照

"""
    table=[]
    for a in (x for x in control if x['role']=='repeat_copy'):
        b=next(x for x in control if x['selection_key']==a['selection_key'] and x['role']=='ordinary_copy')
        table.append((a['selection_key'],b['case'],' '.join(b['words']),a['n_words'],f'{a["n_tokens"]}/{b["n_tokens"]}',
            fmt(a['initial_top1_abs_gap']),fmt(a['median_commit_abs_gap']),fmt(a['center_abs_gap']),
            f'{a["stable_top1_adjacent_count"]}/{a["adjacent_masked_token_pair_den"]} · {b["stable_top1_adjacent_count"]}/{b["adjacent_masked_token_pair_den"]}',
            f'{a["longest_joint_phrase_runs_before_full_commit"]}/{b["longest_joint_phrase_runs_before_full_commit"]}',
            f'{fmt(a["first_to_full_commit_gap"])}/{fmt(b["first_to_full_commit_gap"])}'))
    paper+=md(('重复副本','独立阴性图','正常七词短语','词数','Token 数重复 / 正常','F1 均置信度差','提交中位步差','中心位置差',
              '相邻 Top-1 同 ID 重复 / 正常','最长整段暂态窗口 重复 / 正常','暂态到完整提交间隔 重复 / 正常'),table)+"""
每个目标副本使用不同阴性图。匹配只根据词数、原生 F1 Top-1 置信度、提交中位步、位置和 Token 数，既有版本中五张候选图进行了固定的无放回组合比较。最长整段窗口要求整段在真实当步暂态中满足词边界，且仍有 MASK。Token 稳定性的分母只取连续两步均未提交的位置。

四个正常短语中三个的相邻 Top-1 保持比例高于所配重复副本。一条普通短语连续两步可完整识别。其余空项表示在提交前未观测到严格整段暂态。两个重复图对应四个副本，同图结果相关。不同图之间仍存在首次置信度、位置和提交时差，不支持重复特有持久性的结论。

## EOS 和长度替代解释

"""
    eos_table=[]
    for cond in ('Vanilla_S32','Vanilla_S128','CoTA++_S32'):
        for positive in (True,False):
            rr=[r for r in eos if r['condition']==cond and r['full_sentence_repeat']==positive]
            eos_table.append((cond,'阳性' if positive else '阴性',len(rr),
               sum(r['first_visible_eos_commit_forward']==1 for r in rr),
               sorted({r['effective_len'] for r in rr}),
               sum(r['final_forward_commits_in_last_eight']>0 for r in rr)))
    paper+=md(('协议','整句分层','请求数','首 EOS 在 F1','有效长度','末步仍写最后八位置'),eos_table)+'\n'
    sem=[]
    for c,row in semantics.items():
        sample=next(r for r in eos if r['case']==c)
        sem.append((c,sample['first_full_target_repeat_forward'],sample['repeat_to_eos_token_gap'],
                    sample['forwards_past_full_repeat'],row['complete_sentence_occurrences'],row['judgment']))
    paper+=md(('案例','首整句','重复右端至 EOS 间隔 Token','整句后剩余 Forward',
             '首整句之前已闭合句子数','实际提交文本的定性核对'),sem)+"""
三个归档条件各 100 条，分组报告。生成区初始全部 MASK。归档中 EOS 确实以 Top-1 候选被选中并写入。所有样本在 F1 写入位置 127 的 EOS，后续仍持续填充其前方 MASK。逐图表保存了 EOS 的原生提交概率，原始 logit 缺测。正常样本有相同有效长度和 EOS 时刻，也可在最后一轮写近尾部位置。022 的目标靠近 EOS，007 的目标距 EOS 82 个 Token。已有轨迹不能把重复归因于提前结束或 EOS 注入，也无法从早期出现独立完整句推断模型已经完成全部视觉内容。

## E6-B · CPU 可行性判定

"""+md(('案例','实时 D2','剩余 NFE','Deferral K','普通拟提交位置上界','同 K 合法普通 Span',
        'T2M K','同 K 合法普通 Span','两方式均未启动原因'),[
        (r['case'],r['forward'],r['remaining_nfe'],r['deferral_boundary_k'],r['deferral_outside_d2_planned_count'],
        len(r['deferral_same_k_controls']),r['t2m_boundary_k'],len(r['t2m_same_k_controls']),
        'Deferral 缺同 K 普通候选，T2M 缺同状态普通完整 Span' if r['case'].endswith('022') else
        'Deferral 仅一位，T2M 缺非重复普通完整 Span') for r in legs])+"""
结构候选按同一真实 D2 事件的完整短语坐标生成，未使用终点目标作为选择输入。Deferral 仅推迟拟提交候选，T2M 要求短语位置已真实提交。两种方式在同状态中都没有满足完整前提。007 有一条同长备选包含 “street scene scene”，它本身有 R1，不能作为非重复对照。E6-B 为 `NOT_RUN`，未启动 GPU 结构化修复，也未扫描 K。

## 统一研究判断

"""+md(('问题','判断','证据'),[
    ('Q1 · 目标短语在 D2 前可合法预测','INCONCLUSIVE','严格检测与 0.70 诊断均未提前命中。全虚拟视图在两案的 D2 前持续存在回环缺失'),
    ('Q2 · 多 Token 共同预测和持续','SUPPORTED（局部）','D2 前可见多个仍 MASK 的原坐标预测一致，部分连续保持。整段预测稳定性尚未成立'),
    ('Q3 · 单点干预后的恢复形式','SUPPORTED（固定两图）','i/j 局部恢复明确。022 可见部分共同 MASK 预测同步回归，007 有只改时序的分支'),
    ('Q4 · 区别于正常补全','INCONCLUSIVE','四个正常短语对照同长，其中三个的 Token 稳定性更高。独立的重复图只有两张'),
    ('Q5 · 可用的早期结构化干预窗口','NOT_SUPPORTED（当前合法条件）','已观察到具备剩余预算的 D2 触发，当前状态缺合格同 K 对照或实际 K=1'),
    ('Q6 · 是否启动结构化干预','NOT_RUN','CPU 检查未达到预注册 Pilot 的全部前提'),
])+"""
目前应优先核查可解析 D1 的覆盖与普通片段的匹配误差。D2 触发、局部概率稳定和真实整句形成的时间需继续分开。未来的结构化验证须先有独立状态和同 K 对照，当前两案不用于扩大干预规模。

[原生状态](e6_native_timeline.csv) · [预测及提交事件](e6_predicted_phrase_events.csv) · [稳定性](e6_commitment_stability.csv) · [恢复](e6_intervention_recovery.csv) · [普通对照](e6_normal_phrase_controls.csv) · [EOS 审计](e6_eos_length_audit.csv) · [热图](e6_case_timeline.html) · [启动判据](e6_structured_gate.json) · [清单](e6_manifest.json)
"""
    (HERE/'e6_report.md').write_text(paper)


if __name__=='__main__':
    main()
