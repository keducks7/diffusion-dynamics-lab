"""Render the EXP21 evidence and operating-point comparisons."""
import json
from collections import Counter
from math import ceil

from common import H,R,csv_rows,jl,read

PRETTY={
 'M0':'字面与 N-gram','M1':'语义向量','M2':'双向 NLI','M3':'原子命题','M4':'联合文本判断',
 'D0':'仅文本 M4','D1':'加提交时刻','D2':'加置信度与熵','D3':'加 Virtual 持续性',
 'D4':'加视觉注意力','D5':'加全部可用动态特征',
}

def pct(num,den):
    return f'{int(num)/int(den):.2%}' if int(den) else '—'

def main():
    frozen=read(H/'evidence/frozen_thresholds.json')
    costs=read(H/'evidence/runtime_cost.json')
    rt=jl(H/'evidence/runtime_candidates.jsonl')
    q=csv_rows(H/'EXP-D/aggregate_operating_results.csv')
    r={(v['split'],v['method'],v['operating_point']):v for v in q}
    rank={(x['split'],x['method'],x['target']):x for x in csv_rows(H/'EXP-A/detection_rank_metrics.csv')}
    boot={(x['method'],x['metric']):x for x in csv_rows(H/'EXP-B/paired_bootstrap.csv')}
    coverage={(x['split'],x['group']):x for x in csv_rows(H/'EXP-B/dynamic_coverage.csv')}
    legacy=jl(R/'EXP20/EXP-B/offline_outputs.jsonl')
    test={r['image_id'] for r in rt if r['split']=='test'}
    dev={r['image_id'] for r in rt if r['split']=='dev'}
    assert test.isdisjoint(dev)
    union={v:sum(x['redundant_determinate'] for x in legacy if x['image_id'] in test and x['arm']==v) for v in ('A','C','D')}
    item={x['arm']:x for x in legacy if x['image_id'] in test}
    misses=[v for v in rt if not v['token_roundtrip']]
    mixed=jl(H/'EXP-C/mixed_decisions.jsonl')
    reasons=Counter(a['action'] for a in mixed)
    split_for={r['image_id']:r['split'] for r in rt}
    test_n=sum(split_for[x['image_id']]=='test' for x in mixed)
    primary=frozen['primary']
    s=['# EXP21 自动保守去重与扩散动态消融','',
       '自动文本方法在历史留出的 50 张图上取得少量保质收益。M4 的保守审核为 5/50 图，移除 56 次有证据的重复事实提及。加入提交时刻后为 6/50 图和 66 次。两组均没有丢失归档独立正确事实。提交时刻的增量集中在少数图，且另一冻结工作点可由纯文本方法复现，当前不足以支持扩散特有的去重模块。',
       '',
       '## 实验协议与权限边界',
       '',
       f'沿用 EXP13 的 50/50 图像级划分。历史面板用于机制开发与回顾。同图各候选与时间帧不跨组。自动从全部 100 个原文抽取 {costs["candidate_count"]} 个完整句子，动态特征仅从真实轨迹读取。在测试输出封存前，模型与编辑器未读取测试事实标签、人工编辑或历史审核。安全阈值只由 50 张开发图的保守标签校准。测试标签仅在封存后用来计分。',
       '',
       '自动动作要求较早参考继续保留，拦截未匹配实体、谓词、修饰词、否定、数值与模态变化，并保护邻接指代。全文采用按原顺序的联合删除校验。双向 NLI 使用 EXP13 本地量化模型，在嵌入、字面和原子评分的共同短名单上给出两向概率。浮点打分统一保留六位小数。评分与动作均在本地执行。',
       '',
       '## EXP21-A 纯文本识别与安全删除',
       '',
       '| 方法 | 重复候选 AUPRC | 安全整句候选 AUPRC | 目标保守误删预算 1% 时的有效移除 | 保守误删计数 | 正确事实损失 | 严格改善图数 |',
       '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for m in ('M0','M1','M2','M3','M4'):
        y=r['test',m,primary]
        s.append(f'| {m} {PRETTY[m]} | {float(rank["test",m,"SEMANTIC_REPEAT_PRESENT"]["AUPRC"]):.3f} | {float(rank["test",m,"WHOLE_CLAUSE_SAFE_ORACLE"]["AUPRC"]):.3f} | {y["true_safe_redundant_removal"]} | {y["local_harm_actions"]} | {y["unique_supported_loss"]} | {y["strict_qualified_images"]}/50 |')
    s+=['',
        'AUPRC 只在有参考且与档案句段对齐的候选上衡量，留出 580 条候选有 112 个重复句段和 96 个安全整句候选。删除是另外的任务。M0、M1 和 M3 在主预算下均选择保留，开发图上的最高得分并列候选在允许误触范围之外。在预设的 3% 开发工作点，M3 的留出保守误删为 8 次，有效移除为 68 次。',
        '',
        '## EXP21-B 动态消融',
        '',
        '| 方法 | 真实档案特征覆盖 | 留出动作 | 有效移除 | 保守误删率 | 原有正确事实损失 | 严格改善 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for m in ('D0','D1','D2','D3','D4','D5'):
        y=r['test',m,primary]
        v=coverage.get(('test',m))
        covered=f'{v["available_n"]}/{v["aligned_candidate_n"]}' if v else '—'
        s.append(f'| {m} {PRETTY[m]} | {covered} | {y["total_actions"]} | {y["true_safe_redundant_removal"]} | {y["local_harm_actions"]}/{y["protected_or_unknown_opportunities"]} ({pct(y["local_harm_actions"],y["protected_or_unknown_opportunities"])}) | {y["unique_supported_loss"]} | {y["strict_qualified_images"]}/50 |')
    ci=boot['D1','safe_redundant_removed']
    s+=['',
        f'D0 和 D1 在主工作点的保守误删相同。增加的 10 次有效移除来自 5 图的净变化，按图配对 Bootstrap 的 95% 区间为 [{ci["low"]}, {ci["high"]}] 次。按相同实际安全候选覆盖 26/96 比较的工作点，二者的正确事实损失均为 0，未显示保护收益。',
        '',
        '在预设的 3% 开发工作点，D1 和纯文本 M3 在留出 50 张图的编辑文本逐字相同，均有效移除 68 次，保守误删 8 次。提交时刻距离与纯文中位置距离在留出可比候选上的 Pearson 相关为 0.978。提交时刻的主工作点增量属于描述性证据。当前无法排除它主要为候选排序提供了文本顺序信号。置信度和熵、Virtual 持续性及视觉注意力均未带来一致增量，D5 也未超过 D0。',
        '',
        'D4 只从原归档第 24 层选到有查询覆盖的条目。缺失样本沿用文本分数。D3 使用参考完整提交后、目标仍有活动 MASK 的实测 Virtual 片段，比对同一个文本参考。没有给终态坐标读不到的项补造状态。匹配表区分实际达到相同率的点和接近点。测试曲线仅描述固定开发点的结果。',
        '',
        '## EXP21-C 混合事实的保守合并',
        '',
        f'机器识别到 {len(mixed)} 个可以拆为两个有主语与谓词的结构候选，其中留出图有 {test_n} 个。{reasons.get("NO_HIGH_CONFIDENCE_REDUNDANT_PROPOSITION",0)} 个未满足重复成分的安全证据，{reasons.get("BOTH_FRAGMENTS_LOOK_REDUNDANT",0)} 个的两部分都被判断为重复。没有候选同时满足一个可安全移除的旧命题和一个明确独立的保留命题。',
        '',
        '| 条件 | 自动混合事实可执行跨度 | 已编辑图数 | 保质合并可评估分母 |',
        '| --- | ---: | ---: | ---: |',
        '| 直接删整句 | 0 | 0 | 0 |',
        '| 保守合并 | 0 | 0 | 0 |',
        '| 保持原文 | 0 | 0 | 0 |',
        '',
        '394478 的猫与电脑两个独立分句可以机械分割，但系统未能确认其首句近义关系已经表达过。Oracle 事实范围没有用来补齐自动判断。三臂没有实际可编辑跨度，混合事实合并的有效性仍未验证。',
        '',
        '## EXP21-D 质量与运行成本',
        '',
        '| 方法 | 留出绝对重复提及 | 经事实清单核验的移除 | 语义冗余率 | 正确事实保留 | R1 / R2 / R3 图数 |',
        '| --- | ---: | ---: | ---: | ---: | --- |']
    native=r['test','M0',primary]
    s.append(f'| 原生 | {union["A"]} | 0 | {float(native["residual_redundancy"]):.2%} | {native["unique_source_supported"]}/{native["unique_source_supported"]} | {native["R1_images"]} / {native["R2_images"]} / {native["R3_images"]} |')
    for m in ('M2','M4','D1','D2','D3','D4','D5'):
        y=r['test',m,primary]
        d=int(y['unique_source_supported']);loss=int(y['unique_supported_loss'])
        s.append(f'| {m} | {y["remaining_redundant_mentions"]} | {y["true_safe_redundant_removal"]} | {float(y["residual_redundancy"]):.2%} | {d-loss}/{d} | {y["R1_images"]} / {y["R2_images"]} / {y["R3_images"]} |')
    s+=['',
        f'EXP20 的同一留出图 Oracle 删除与合并分别剩 {union["C"]} 和 {union["D"]} 次确定重复提及。这是标注支持下的诊断上界。自动方法在主预算下的严格改善只有 5–7 图，覆盖仍小。',
        '',
        '主工作点 D0 和 D1 的 8 次保守误删判定分别来自 6 个只含已重复且不可核实事实的句子，以及 2 个非视觉句。实际触碰到首次受支持事实、首次未核实事实或明确必要衔接的次数均为 0/449。EXP4 单列的 8 个必要衔接候选无删除。这个代理风险与真正的正确事实丢失分开报告。',
        '',
        '所有动作都是整句抽取式删除，新增错误或不可核实命题的文本写入次数为 0。删句造成的潜在指代变化仍计入质量复核范围。原子事实保留从源清单和字符范围投影，不能单独验证删除后全部语用关系。方法隐藏包包含 32 个不同的留出编辑全文，已生成供复核，尚无独立人工盲评。文本保留原拼写与既有不完整尾部，部分删除位置留下额外空行。',
        '',
        f'CPU 模型阶段累计 {costs["total_s"]:.2f} 秒。原文及分句嵌入 {costs["text_inputs"]+costs["fragment_inputs"]} 条，Virtual 新嵌入 {costs["virtual_embedded"]} 条，双向 NLI {costs["nli_directed_pairs"]} 个方向输入（{costs["bidirectional_nli_s"]:.2f} 秒），合计 {ceil((costs["text_inputs"]+costs["fragment_inputs"])/48)+ceil(costs["virtual_embedded"]/48)} 次嵌入调用和 {ceil(costs["nli_directed_pairs"]/40)} 次 NLI 批调用。',
        f'提交时刻、置信度、熵和 Virtual 读取合计 {costs["commit_confidence_and_virtual_extract_s"]:.2f} 秒，Virtual 额外编码及匹配 {costs["virtual_embedding_and_matching_s"]:.2f} 秒，视觉注意力读取与匹配 {costs["visual_reads_and_matching_s"]:.2f} 秒。校准 {frozen["cpu_calibration_s"]:.2f} 秒，封存的所有应用工作点合计 {(H/"evidence/apply_wall_s.txt").read_text().strip()} 秒。新增 LLaDA-V Forward 与外部 API 调用均为 0。',
        '',
        '## 方法判断',
        '',
        '1. 自动保守删除有实际但有限的收益，适合作为当前生成后方法的基线。自动覆盖与 Oracle 上界仍有较大差距。',
        '2. 提交时刻在主工作点改善了目标排序。结果对工作点敏感，且纯文本原子匹配在较宽预算下复现，扩散动态信息的独特增量尚未建立。这一轮不放行 Diffusion-aware Deduplication。',
        '3. 自动混合事实安全合并没有通过可执行性检查。保留这些句子，不继续叠加在线 Veto 或新的 Anchor 实验。',
        '',
        '[检测表](EXP-A/detection_rank_metrics.csv) · [逐图删除证据](EXP-A/primary_candidate_decisions.jsonl) · [动态匹配点](EXP-B/matched_descriptive_points.csv) · [混合候选](EXP-C/mixed_decisions.jsonl) · [逐图质量](EXP-D/per_image_operating_results.csv) · [方法隐藏审阅](blind_review.html)',
        '']
    (H/'EXP21_REPORT.md').write_text('\n'.join(s))

if __name__=='__main__':
    main()
