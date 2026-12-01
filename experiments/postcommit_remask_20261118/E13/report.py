"""Render the fixed-panel report and seal its evidence."""
from collections import Counter
import csv
from pathlib import Path

from prepare import HERE,BASE,SOURCES,read,write,sha

FILES=('e13_visual_condition_validation.json','e13_visual_candidate_comparison.csv','e13_contrastive_logits.csv',
       'e13_guided_remasking_results.csv','e13_sampling_controls.csv','e13_ablation_results.csv',
       'e13_prediction_trajectories.csv','e13_quality_review.html','e13_cost_report.csv','e13_report.md')


def rows(name):
    with (HERE/name).open() as f:return list(csv.DictReader(f))


def val(x):
    return '—' if x is None else str(x).replace('|',r'\|').replace('\n',' ')


def tab(head,data):
    return '\n'.join(['| '+' | '.join(head)+' |','| '+' | '.join(['---']*len(head))+' |']+
                     ['| '+' | '.join(map(val,r))+' |' for r in data])


def pct(x):
    return f'{x*100:.2f}%' if x is not None else '—'


def main():
    p=read(HERE/'plan.json')
    a=read(HERE/'audit.json')
    v=read(HERE/'e13_visual_condition_validation.json')
    assert v['launcher']['stage']=='complete' and v['launcher']['returncode']==0
    assert all(x['status']=='PASS' for x in v['states'])
    assert len(a['first_summary'])==4 and len(a['results'])==16 and len(a['sampling'])==8
    all_r=a['results']+a['sampling']
    by_case={(r['case'][-3:],r['arm']):r for r in a['results']}
    guides=[r for r in a['results'] if r['arm']=='B2']
    nonnative=[r for r in all_r if r['arm']!='B0']
    assert len(nonnative)==20 and all(r['quality_layer'] in ('A','B','C','D','E') for r in nonnative)
    assert all(not r['mask_count'] and r['effective_length']==r['EOS_position'] for r in all_r)
    held=[]
    for key in ('022','007','059','066'):
        s=next(r for r in p['states'] if r['case'].endswith(key))
        u=next(r for r in v['states'] if r['case'].endswith(key))
        geo=u['geometry']['real']
        held.append((key,s['forward'],len(s['B']),str(geo['size']),geo['vision_end']-geo['vision_start'],
                     s['donor']['image'],u['gate']['old_p_max_gap'],u['gate']['top5_p_max_gap']))
    summary=[(r['case'][-3:],r['positions'],pct(r['old_p_real']),pct(r['old_p_neutral']),r['flips'],
              f"{r['median_js']:.5f}") for r in a['first_summary']]
    gtab=[]
    for case in ('022','007','059','066'):
        for r in [z for z in all_r if z['case'].endswith(case)]:
            arm=r['arm']+(f"/{r['seed']}" if r.get('seed') is not None else '')
            gtab.append((case,arm,f"{r['target_old_id_restored']}/{r['target_size']}",r['sentence_pairs'],
                         pct(r['r1_coverage']),pct(r['r2_coverage']),r['target_changes_vs_B1'],
                         r['outside_changes_vs_B1'],r['effective_length'],r['quality_layer']))
    changes=[(r['case'][-3:],r['intervened_target_decisions'],r['changed_top1_count'],
              r['changed_candidate_actually_committed'],r['first_commit_divergence_vs_B1']) for r in guides]
    ab=[(r['case'][-3:],r['trigger_forward'],r['visible_remask_positions'],r['pending_risk'],r['frozen_native_commit_slots'],
         r['remasked_masks'],r['quota_deficit'],r['status']) for r in p['ablations']]
    pcr=[r for r in rows('e12_pcr_definitions.csv') if r['scope']=='first_remask_frame']
    frac=lambda r,k:r[k+'_numerator']+'/'+r[k+'_denominator'] if int(r[k+'_denominator']) else '不可评估'
    c=rows('e13_cost_report.csv')
    costs=Counter()
    for k in ('real','neutral','donor'):
        costs[k]=sum(int(r['actual_'+k+'_calls']) for r in c)
    assert sum(costs.values())==a['actual']['actual_calls']
    hist=Counter(r['quality_layer'] for r in guides)
    assert hist=={'A':2,'C':2}
    latency=sum(sum(x['vision_time'].values()) for x in a['actual']['cases'].values())
    stamps={n:(int(start),int(end)) for n,start,end in
            (line.split() for line in (HERE/'evidence/worker_wall_clock.txt').read_text().splitlines())}
    seconds=stamps['run/complete.json'][1]-stamps['worker.log'][0]
    costs_table=[]
    for r in c:
        if r['arm'] not in ('B2','B3','B4'):continue
        costs_table.append((r['case'][-3:],r['arm']+(f"/{r['seed']}" if r['seed'] else ''),r['logical_nfe'],
            r['actual_real_calls'],r['actual_neutral_calls'],r['actual_donor_calls'],r['standalone_full_total'],
            f"{float(r['suffix_seconds_excluding_shared_first']):.2f}"))
    notes=[
      '# E13 · Visual Contrastive Re-denoising for Repetition-aware Span Remasking','',
      '**完整视觉引导实测 0/4 保质修复。三图最终与仅完整段撤销逐 ID 一致，059 的正式整句重复由 0 对增至 3 对。**','',
      '## E13-A · 同几何视觉条件验证','',
      tab(['图','冻结于 F','K','原图及灰图尺寸','视觉 Token','对照图','真实旧 p 校验差','真实 Top-5 p 校验差'],held),'',
      '三种视觉前缀的文本嵌入、原始文本 IDs、视觉 Token 区间、处理张量形状与 SDPA mask 签名均一致。实际图像条件使用真实 LLaDA-V 视觉编码。'
      'A1 为像素恒定的 RGB 128 同尺寸画布。它是中性模型输入，仍保留视觉前缀和模型对灰图的条件响应。'
      'B4 从已冻结 E8 面板选宽高比最接近的另一张图，按 COCO ID 决定并列，使用 E8 的双三次 cover fit 到原图尺寸。','',
      tab(['图','靶位置数','p(old) 原图','p(old) 灰图','Top-1 翻转数','JS 中位数（nat）'],summary),'',
      '四独立图的 50 个靶位置中，5 个 Top-1 改变。059 的位置 71 从灰图的 the 变成原图的 woman，符合可见人物且人物已经写在当前描述。'
      '066 的位置 173 从灰图的 toilet 变成原图的 sink，洗手盆无法从原图核实。022 的两次改变是 with/adding 与 against/of，均未提供新视觉事实。'
      '逐候选表区分合法局部词边界和可能指向原图的词汇，单词级指向仍不足以判断句子是否真实。','',
      '## E13-B/C · 最小视觉引导与全文质量','',
      'B0 使用归档原生全文，B1 使用同输入与同配额的历史 Full-span Remasking。B2 对被撤销的仍活跃靶 MASK 使用真实 Top-5，'
      '在前两轮以 2 log p_real − log p_gray 重排序。B3 同样限制在真实 Top-5 和前两轮，按温度 0.7 采样，'
      '种子固定为 13 和 37。B4 用冻结不同图像代替灰图。所有实验臂均按被选 ID 的真实图像概率参与原始配额排序。','',
      tab(['图','分支或种子','旧 ID 恢复','整句对','内容 R1 覆盖','内容 R2 覆盖','靶内变化 vs B1',
           '靶外变化 vs B1','有效长度','质量分层'],gtab),'',
      tab(['图 · B2','两轮观察位置数','重排改变的 Top-1','改变的候选实际提交','首次提交偏离 B1（零起算）'],changes),'',
      '**18/88 个 B2 靶位决策改变了 Top-1，当轮新增候选直接写入为 0/18。**'
      '真实概率配额使被选低概率替代词留在 MASK。它仍可能改变提交次序。059 在相同 F32 输入下，B2 延后了位置 63，'
      '位置 198 补入配额，之后生成轨迹分化。022 在 F26 也发生排序偏离，最终重新汇合至 B1 的逐 ID 结果。'
      '这个机制记录来自真实提交，没有把中间重排或后续文本变化认定为新的视觉事实。','',
      '- **022。** B2 与 B1 相同。原生的一对整句重复消失，但图中多个发光拱窗被写成一个窗，还加入无法核实的塔身天空反光。'
      '普通采样 seed 37 保留了多窗洞以及有依据的蓝天和暖色灯光对比，同时产生 it are several windows 等错误，归 C。',
      '- **007。** 所有分支与原生最终 ID 相同，靶段 7/7 恢复，仍有 5 对整句重复。道路和路灯可见，左右句缺少明确指代。',
      '- **059。** B1/B4 的正式整句对为 0，靠墙与服饰仍被列表近义复述。B2 与普通采样 seed 37 全文同 ID，'
      '最终有 3 对整句重复并出现多次 The She。原图证实倚墙、墨镜和服饰，手机及用途缺乏清楚证据。',
      '- **066。** B1、B2、B4 和两个采样均同一全文。靶段 24/24 恢复，整句对由原生 4 对增至 10 对。'
      '多处重复将无法核实的洗手盆置于相反方位。原图右侧马桶刷是原生已经覆盖的事实。','',
      'E11 五级标准以无 Remasking 的原生全文为对照，逐图对照事实、重复和句法。B2 为 A 2 条、C 2 条，D/E 0/4。'
      'B3 的两个种子合计 D/E 0/8，B4 D/E 0/4。B4 调整后的四张最终文本都与 B1 相同，'
      '所以 059 的差异说明具体对比输入可能影响路径，但四图开发组没有证据支持优势。','',
      '## Guidance-only 早期消融','',
      tab(['图','归档触发 F','已提交重复组件','待提交风险位置','同配额容量','撤销后待填 MASK','配额缺口','状态'],ab),'',
      '晚期全部靶 Token 已经提交。早期 022 与 007 的两个非空撤销触发都有当时状态证据，但固定原生实际提交数量无法多填已提交后重新遮盖的 Token。'
      '007 F15 的 Soft 风险点尚无可合法撤销的目标组件。因此四臂同实际配额的早期消融没有执行，两种作用的独立性及交互均未识别。','',
      '## 实际计算开销','',
      tab(['图','分支或种子','逻辑 NFE','新增真实图 Forward','新增灰图 Forward','新增对照图 Forward','独立全流程 Forward 口径','续推秒'],costs_table),'',
      f'22986 0 号卡实际共 {sum(costs.values())} 次语言模型 Forward，真实图 {costs["real"]}、灰图 {costs["neutral"]}、不同图 {costs["donor"]}。'
      '其中 12 次用于 A 的三条件首轮诊断，这些 logits 在相同输入时被 B 共用。其余为真实后续执行。'
      f'12 次视觉准备分列，累计约 {latency:.2f} 秒（含预处理与多模态 prefill），峰值 PyTorch reserved {a["actual"]["peak_reserved_mib"]:,.0f} MiB。'
      f'从子进程日志创建至完整结果落盘约 {seconds} 秒，包含权重加载、GPU 执行与写盘。','',
      '每个采样结果按独立完整生成计为 32 或 64 次真实图 Forward；八个采样输出完整路径口径合计 384 次。'
      '本轮两个种子共用已计入 A 的四个初始真实 logits，新增采样续推仅 154 次语言模型 Forward。'
      'B2/B4 两轮引导实际均运行，单独完整路径为 34 或 66 次。原生前段及 B0/B1 归档不重复计入本次执行。','',
      '## E12 持久率补记','',
      tab(['轨迹','PCR-next','PCR-final','Exact Persistence'],[
        (r['trace'],frac(r,'pcr_next'),frac(r,'pcr_final'),frac(r,'exact')) for r in pcr]),'',
      '表中以首个重新去噪帧已改变的目标 Top-1 为分母集合。PCR-next 只在下一轮该位置仍是 MASK 并有观测时，判断其 Top-1 是否仍异于旧 ID。'
      'PCR-final 判断最终 ID 是否仍异于旧 ID。Exact Persistence 要求最终 ID 精确等于首轮新 ID。'
      '当轮提交的下一轮缺失另有标记。逐位置表也保存了首次变化可晚于第一帧的补充分析，整个补记未调用 GPU。','',
      '## 统一判断','',
      tab(['问题','判断','依据'],[
        ('Q1 · 原图与中性视觉是否产生有价值的差异','INCONCLUSIVE','分布和用词确实有变化。woman 与真图一致且信息已出现，sink 无法核实。候选质量收益未得到支持。'),
        ('Q2 · 对比引导提高内容质量','NOT_SUPPORTED','三图同 B1，059 增加重复及新主语错误。'),
        ('Q3 · 优于普通 Full-span Remasking','NOT_SUPPORTED','B2 没有一例比 B1 更接近保质修复。'),
        ('Q4 · 优于温度采样','NOT_SUPPORTED','两组均无 D/E，059 与 seed 37 完全相同。固定两个种子不足以给出一般排名。'),
        ('Q5 · Remasking 与引导的独立或组合收益','NOT_RUN（四臂交互）','可运行的增量 B2 对 B1 未显示收益。早期同配额四臂不合格。'),
        ('Q6 · 质量保持型修复','NOT_SUPPORTED','B2 为 0/4，对照也无 D/E。'),
        ('Q7 · 额外开销是否值得','NOT_SUPPORTED','每条独立完整路径多 2 次 Forward，当前四图无质量增益。')]),'',
      '到此停止叠加修复模块。当前观察区分了三层问题：视觉条件可改预测、低概率新候选难以被实际写入、写入轨迹的改变仍可能维持或增加全文语义冗余。'
      '这四张图只支持对固定设置的开发诊断。','',
      '[视觉候选](e13_visual_candidate_comparison.csv) · [各 Query 指标](e13_visual_query_metrics.csv) · [打分明细](e13_contrastive_logits.csv) · '
      '[主结果](e13_guided_remasking_results.csv) · [采样对照](e13_sampling_controls.csv) · [成本](e13_cost_report.csv) · '
      '[图文核查](e13_quality_review.html) · [E12 持久率](e12_pcr_definitions.csv) · [运行清单](e13_manifest.json)',''
    ]
    (HERE/'e13_report.md').write_text('\n'.join(notes))
    for d,f in SOURCES.items():assert sha(BASE/d/f)==p['source_manifests'][d]
    extra=('e13_visual_query_metrics.csv','e12_pcr_definitions.csv','e12_pcr_per_position.csv',
           'quality_notes.json','e13_gpu_evidence_sha256.txt','e13_gpu_evidence.tar.gz')
    evidence=HERE/'evidence'
    write('e13_manifest.json',dict(experiment='E13',date_local='2026-11-28',status='complete_fixed_scope',
          plan_sha256=sha(HERE/'plan.json'),frozen_sources=p['source_manifests'],source_lock=p['source_lock'],
          tokenizer_sha256=p['tokenizer_sha256'],guidance=dict(weight=p['lambda_guidance'],top_k=p['top_k'],rounds=p['guide_rounds']),
          sampling=dict(temperature=p['sampling_temperature'],seeds=p['sampling_seeds'],top_k=5,rounds=2),
          images=4,measured_arms=16,reused_outputs=8,labels_B2=dict(hist),quality_D_or_E_B2=0,
          early_ablation='NOT_RUN_no_same_quota_eligible_state',execution=a['actual'],
          launcher=v['launcher'],language_forward_by_condition=dict(costs),vision_preparations=12,
          deliverable_sha256={f:sha(HERE/f) for f in FILES},
          supplementary_sha256={f:sha(HERE/f) for f in extra},
          evidence_sha256={str(f.relative_to(evidence)):sha(f) for f in sorted(evidence.rglob('*')) if f.is_file()}))

if __name__=='__main__':
    main()
