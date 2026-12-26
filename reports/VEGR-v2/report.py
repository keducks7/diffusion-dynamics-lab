"""Render the report from the final QA, reconstruction and fact review tables."""
import csv
import json
from pathlib import Path
from statistics import mean
from collections import Counter

H=Path(__file__).resolve().parent

def csv_rows(name):
    with (H/name).open() as stream:
        return list(csv.DictReader(stream))

def main():
    a=csv_rows('EXP-A/state_and_qa.csv')
    b=csv_rows('EXP-B/span_results.csv')
    c=csv_rows('EXP-C/full_text_review.csv')
    cost=csv_rows('cost_report.csv')
    cpu=csv_rows('EXP-A/candidate_cpu_cost.csv')
    n=len(a)
    measured=sum(r['qa_status']=='MEASURED' for r in a)
    parsed=sum(bool(r['candidate']) for r in a)
    layouts=sum(r['layout_constructed']=='True' for r in a)
    raw_facts=sum(r['raw_qa_new_fact']=='YES' for r in a)
    qualified=sum(r['verified_new_fact']=='True' for r in a)
    eligible=sum(r['eligible']=='True' for r in a)
    qa=[r for r in cost if r['arm']=='QA' and r['raw_calls_this_arm']]
    gpu=[r for r in cost if r['arm']!='QA' and r['raw_calls_this_arm'] and int(r['raw_calls_this_arm'])]
    total=lambda rows,k:sum(float(r[k]) for r in rows if r.get(k))
    peak=max((int(float(r['peak_reserved_MiB'])) for r in cost if r['peak_reserved_MiB']),default=0)
    q=total(qa,'raw_calls_this_arm')
    g=total(gpu,'raw_calls_this_arm')
    metrics=[r for r in c if r['arm']=='Native' and r['semantic_redundancy']]
    r1=sum(r['R1']=='True' for r in metrics)
    r2=sum(r['R2']=='True' for r in metrics)
    r3=sum(int(r['R3_pairs_beyond_first'])>0 for r in metrics if r['R3_pairs_beyond_first'])
    live=Counter(r['arm'] for r in b if r['status'] in {'MEASURED','BUDGET_INCOMPLETE','OFFLINE_VARIABLE_LENGTH','OFFLINE_SAME_GRID'})
    eligible_review=[r for r in c if r['arm']=='E' and r['target_fact_hit']]
    hits=sum(r['target_fact_hit']=='YES' for r in eligible_review)
    strict=sum(r['strict_local']=='YES' for r in eligible_review)
    s=[
        '# VEGR-v2 结构化视觉语义 Anchor 的跨图验证',
        '',
        f'## EXP-V2-A 自主视觉事实与 Anchor',
        '',
        f'{n} 个历史状态通过原始轨迹、状态与图像 SHA、目标撤销坐标、活动块和预算检查。已得到 {measured}/{n} 条完整原图 QA 轨迹。冻结提取器解析出 {parsed}/{n} 条候选，其中 {layouts}/{n} 条能构造稀疏布局。经图文复核，原始回答中 {raw_facts}/{n} 图有可核实新事实，冻结提取结果通过审核的为 {qualified}/{n} 图，满足事实与布局条件的为 {eligible}/{n} 图。',
        '',
        '| 图像 | Forward | 目标位置（含端点） | QA NFE | 自动候选 | 核验 |',
        '| --- | ---: | --- | ---: | --- | --- |',
    ]
    for r in a:
        span=json.loads(r['span'])
        s.append(f"| {r['image_id']} | {r['frame']} | {span[0]}–{span[-1]} | {r['qa_nfe'] or '—'} | {r['candidate'] or '—'} | {r['review']} |")
    s+=['',
        '沿用 LLaDA-V、SigLIP2、L256/B32/S256、温度 0 和阈值 0.90。覆盖问加入冻结时已经完整提交的正文。自动提取和布局仅访问当前可见正文与新 QA，人工旧问题、旧答案和替代句留在独立 Oracle 资料中。视觉正确性与新颖性由助手复核。若只有通过复核才执行重建，则其效果属于带候选质检的机制实验。',
        '',
        '解释长回答时，同时检查模型是否确实提出新事实和冻结规则是否能把该事实解析成合法候选。比较文字而重述前景斑马、阴天或敞开的冰箱属于事实获取失败。189152 可生成合法的稀疏布局，但牛站立已在正文中，原图也无法核验四脚着地。504970 的 “The toilet is white” 与已提交的 “a white toilet” 在词面规则下不同，实际是同一属性。422755 的分析说明天空颜色缺失，最终回答为 *Blue*，与原图浅蓝色天空相符。冻结规则要求完整陈述句，未把分析段主语和单词答案事后拼接。504977 写出了完整的灰发句，但所有格 “woman’s” 与正文 “woman” 未通过字面实体匹配。',
        '',
        '本轮采用一条通用覆盖问。缺少同图实体问和黑图配对，因此无法估计附正文相对 EXP16 原问法的因果收益，也无法由 QA 输出单独量化真实图像的增量。',
        '',
        '## EXP-V2-B 同事实方法对照',
        '',
        '| 条件 | 实际输出图数 |',
        '| --- | ---: |',
        ]
    for arm,desc in [('A','原生 Remask'),('B','同 QA 事实文本条件 Remask'),('C','同事实可变长度局部编辑'),('C_grid','同事实固定网格直接编辑'),('D','单组件 Hard Anchor'),('E','联合 Hard Anchor'),('F','Oracle 上界'),('G','同坐标原表达对照'),('H','匹配错误属性')]:
        s.append(f'| {arm} {desc} | {live[arm]} |')
    if not eligible:
        s+=['','**NOT_RUN。** 合格事实和可写布局的交集为空，未启动同事实 GPU 重建。直接编辑也未使用被复核驳回的候选。各组缺测保留在完整表中，锚点命中率和严格替换率的可执行分母均为 0。']
    else:
        s+=['',f'联合组经审核靶事实命中 {hits}/{len(eligible_review)}，严格局部保质替换 {strict}/{len(eligible_review)}。按冻结全样本分母分别为 {hits}/{n} 与 {strict}/{n}。应结合逐图事实审核区分强制写入和非 Anchor 自主补全。']
    s+=['',
        '## EXP-V2-C 全文语义收益',
        '',
        f'原生全文有 {len(metrics)}/{n} 条与 EXP4 事实标注逐字一致，可复用命题分母。可评估原文的逐图语义冗余均值为 {mean(float(r["semantic_redundancy"]) for r in metrics):.1%}。分子为可判定的重复命题提及数，分母为全部可判定提及数。不可核实内容单列。图像及原文均留在图文审核页。',
        '',
        f'原文 R1 为 {r1}/{len(metrics)}，R2 为 {r2}/{len(metrics)}，闭合整句 R3 为 {r3}/{len(metrics)}。目标事实命中、严格局部替换和全文净降重的原始字段分别保留。多个分支按同图配对，未经审核的语义指标留空。',
        '',
        '## 实际计算成本',
        '',
        f'全部自主 QA 共 {q:.0f} 个实际语言 Forward，生成 {total(qa,"language_s"):.2f} 秒，预填充 {total(qa,"prefill_s"):.2f} 秒。新增重建与验收合计 {g:.0f} 个实际语言 Forward。实验使用 server22647 的 A800 40GB GPU 3，峰值 PyTorch 保留显存为 {peak:,} MiB。原生路径 NFE 在成本表逐图单列。归档原生路径无需重复付出 GPU 成本。缺少部署级端到端实测时，表中等价 NFE 仅为逻辑路径开销。',
        f'CPU 复跑冻结规则得到相同候选与坐标。候选筛选共 {total(cpu,"screening_s")*1000:.2f} 毫秒，Anchor 布局共 {total(cpu,"anchor_layout_s")*1000:.2f} 毫秒，计入被淘汰的全部候选。助手核图时间未单独测量。 [CPU 逐图计时](EXP-A/candidate_cpu_cost.csv)',
        '',
        '## 统一判断',
        '']
    if not eligible:
        s+=['1. **自动 Anchor 跨图稳定性暂未得到支持。** 本轮同时遇到覆盖 QA 复述正文和规则漏掉短答案的问题。可构造布局的回答也可能缺乏视觉证据或新意。',
            '2. **联合相对单组件的优势未运行。** VEGR-v0/v1 的三图探索性证据仍独立保留。',
            '3. **相对直接编辑的独特价值未验证。** 本轮没有合格的同事实对照。',
            '4. **全文净降重未验证。** 原文已完成归档复核，缺少可比较的修订全文。',
            '5. **当前证据支持归档状态完整及自动筛选可复现。** 跨图自主语义重建及其全文收益仍是研究假设。本轮未启动多跨度修复。']
    else:
        s+=['效果判断以匹配图像上的事实审核为准，详见逐图完整表与图文审核。当前样本属于机制验证。']
    s+=['',
        '[A 状态及问答表](EXP-A/state_and_qa.csv) · [A 视觉核验](EXP-A/qa_review.csv) · [B 逐图对照](EXP-B/span_results.csv) · [C 全文审核](EXP-C/full_text_review.csv) · [图文审阅页](quality_review.html) · [计算成本](cost_report.csv)',
        '']
    (H/'VEGR_V2_REPORT.md').write_text('\n'.join(s))

if __name__=='__main__':
    main()
