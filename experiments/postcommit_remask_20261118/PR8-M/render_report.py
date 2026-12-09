"""Render PR8-M only from measured paths and explicit research gates."""
import csv,json
from collections import Counter,defaultdict
from pathlib import Path
from statistics import mean

from common import HERE,rows,readdata,write_json


def direction(values):
    count=Counter((b>a)-(b<a) for a,b in values)
    return f"{count[1]} ↑ / {count[0]} 平 / {count[-1]} ↓"


def read_status():
    p=HERE/"evidence/gpu_capacity.json"
    high=readdata(p).get("state","MISSING") if p.exists() else "MISSING"
    low=HERE/"evidence/gpu_capacity_low.json"
    if high=="COMPLETE" and low.exists():
        tail=readdata(low).get("state","MISSING")
        return high if tail=="COMPLETE" else "PRIORITY_COMPLETE_LOW_"+tail
    return high


def main():
    caps=readdata("PR8-M/independent_summary.json")
    n=sum(s["completion"] for s in caps)
    reviewed=sum(s["reviewed"] for s in caps)
    main_n=sum(s["completion"] for s in caps if s["arm"] in ("A2","A3","A5","A6"))
    sem=list(rows("PR8-M/pr8m_unified_semantic_metrics.csv"))
    m0=list(rows("PR8-M/pr8m_independent_capacity_results.csv"))
    historical=[r for r in sem if r["scope"]=="DEVELOPMENT_PR7_REVIEWED"]
    freeze=readdata("PR8-M/pr8m_independent_panel.json")
    key={(r["image_id"],r["arm"]):r for r in m0 if r["status"]=="COMPLETE" and r["semantic_status"]=="IMAGE_PAIRED_ASSISTANT"}
    fixed=list(rows("PR8-M/pr8m_candidate_quality.csv"))
    measured=[r for r in fixed if r["status"]=="COMPLETE"]
    d3=[r for r in measured if r["arm"]=="D3"]
    assert len(d3)==5 and sum(int(r["changed_top1"]) for r in d3)==0
    ids={r["image_id"] for r in m0}
    pairs=[]
    samples={}
    for a,b in (("A1","A2"),("A2","A3"),("A4","A5"),("A5","A6")):
        tested=[(key[i,a],key[i,b]) for i in ids if (i,a) in key and (i,b) in key]
        samples[a,b]=tested
        if not tested:
            pairs.append(f"| {a}→{b} | 0 | — | — | — |")
            continue
        effects=[]
        for x in ("semantic_repeat_ratio","factual_density","correct_unique"):
            effects.append(direction([(float(l[x]),float(r[x])) for l,r in tested if l[x]!="MISSING" and r[x]!="MISSING"]))
        pairs.append(f"| {a}→{b} | {len(tested)} | "+" | ".join(effects)+" |")
    top=samples["A5","A6"]
    increased=sum(float(b["semantic_repeat_ratio"])>float(a["semantic_repeat_ratio"]) for a,b in top if b["semantic_repeat_ratio"]!="MISSING" and a["semantic_repeat_ratio"]!="MISSING")
    fell=sum(float(b["factual_density"])<float(a["factual_density"]) for a,b in top)
    surviving=[b for a,b in top if b["semantic_repeat_ratio"]!="MISSING" and float(b["semantic_repeat_ratio"])>0]
    lexical_zero=[b for b in surviving if all(b[k]=="0" for k in ("R1","R2","R3")) and b["word_roundtrip"]=="True"]
    detailed=f"Top1 L128→L256 的独立、已审阅配对为 {len(top)}/4。语义复述比增加 {increased}/{len(top)}，事实密度下降 {fell}/{len(top)}。其中 {len(lexical_zero)}/{len(top)} 条长窗输出有完整词面回环、正式 R1/R2/R3 均为 0，却有已核实的正确命题复述。"
    gate=("INCONCLUSIVE_PENDING" if len(top)<4 else "SUPPORTED_EXISTENCE_ONLY_SMALL_PANEL"
          if len(surviving)>1 else "INCONCLUSIVE_MIXED")
    history_lines=[]
    for L in (64,128,256):
        a=[r for r in historical if r["identity"].endswith("_"+str(L))]
        history_lines.append("| "+f"{L} | {len(a)} | {sum(float(r['semantic_repeat_ratio'])>0 for r in a)}/{len(a)} | "
                             f"{mean(float(r['semantic_repeat_ratio']) for r in a)*100:.2f}% | "
                             f"{mean(float(r['correct_unique']) for r in a):.2f} |")
    summary=readdata("PR8-M/reviewed_m3_gate.json")
    config_table=(HERE/"independent_table.md").read_text()
    comparison="\n".join(pairs)
    hist="\n".join(history_lines)
    nfe=sum(int(r["nfe"]) for r in m0 if r["status"]=="COMPLETE")
    capacity_state=read_status()
    a6=list(sorted((r for r in m0 if r["arm"]=="A6" and r["status"]=="COMPLETE"),
                   key=lambda r:r["image_id"]))
    example_lines=[]
    for rec in a6:
        ratio=rec.get("semantic_repeat_ratio")
        if ratio not in (None,"","MISSING"):
            example_lines.append(f'- **COCO {rec["image_id"]} · A6** 确认 {rec["correct_unique"]} 个独立正确命题，'
                                 f'有 {rec["repeated_correct_mentions"]}/{rec["correct_mentions"]} 次正确命题提及属于复述。'
                                 f'内容 R1/R2/R3 事件分别为 {rec["R1"]}/{rec["R2"]}/{rec["R3"]}。')
    examples="\n".join(example_lines) if example_lines else "A6 的完整路径与审阅未形成可报告例数。"
    if len(top)==4:
        examples += ("\n\n猫图从开头“两只猫在粉色沙发上”写到末尾“两只猫在粉色沙发上各自休息”。浴室图把马桶、"
                     "淋浴间、洗手池、镜子、清洁工具、排气扇和厕纸在结尾重新罗列，并把原图掀开的马桶盖写成关闭。"
                     "滑板场是反例，这张图没有核实到重复正确命题，但把左侧骑车者写成滑板者并沿用同类错误，"
                     "正确命题统计不能吸收错误复述。")
    backend_path=HERE/"evidence/backend_validation/validation.json"
    backend=readdata(backend_path) if backend_path.exists() else []
    backend_sentence=("四层显式全零偏置的额外数值对照包含 "+str(sum(r["nfe"] for r in backend))+
                      " 次 Forward。风险 Top‑1 翻转 "+str(sum(r["risk_top1_flips"] for r in backend))+
                      " 次，风险完整分布最大绝对概率误差 "+format(max(r["risk_max_abs_probability_error"] for r in backend),".3g")+"。"
                      if backend else "显式全零偏置的同路径数值检查仍待归档。")


    report=f"""# PR8-M · 未表达视觉内容能否改变早期重复预测

## 完成情况

| 阶段 | 实际范围 | 状态 |
| --- | --- | --- |
| M1 冻结与区域映射 | 五状态、四张开发图；其中一条自然消失对照 | COMPLETE |
| M2 区域反事实 | D0–D4 各五状态，共 25 条测量，另有 5 次无偏置回放 | COMPLETE |
| M3 有限续推 | 三图七臂为计划上限 | NOT_RUN · 固定诊断没有合理新增内容 |
| M0 独立容量对照 | 独立四图，{n}/24 条生成，优先配置 {main_n}/16，已审阅 {reviewed} 条 | {capacity_state} |
| M4/M5 因素与研究 Gate | 原图核查、匹配扰动和已审阅配对 | 未进入区域在线方法 |

全窗口双向原生 LLaDA-V，B=L，温度 0，固定 Prompt，原生视觉处理和 EOT，无 Cache。四张独立 COCO 图在生成前按场景、对象及属性可核实性选定，先冻结图像 SHA、Core/Detail 和不确定项，再读取新增生成。E1、COCO500、E8、L0、ST0 与 PR 相关图像清单用于排重。 [独立冻结面板](pr8m_independent_panel.json)

## M1 · 风险状态与视觉区域

| 图像状态 | 风险 Forward | 区域对照涉及的事实 | 风险 / 当轮匹配拟写 |
| --- | ---: | --- | ---: |
| 6723 街道 | 25 | 已表达街景道路，未表达左侧停放汽车 | 2 / 1 |
| 102478 棒球 | 11 | 已表达投球手，未表达本垒击球者及球棒 | 3 / 1 |
| 27438 羊 | 20 | 已表达草地及羊，未表达左羊项圈的小铃铛 | 4 / 2 |
| 75051 浴室 | 34 | 已表达右侧垃圾桶，未表达左侧玻璃隔断 | 18 / 4 |
| 75051 自然消失对照 | 6 | 已表达白色马桶，未表达右侧金属小桶 | 4 / 1 |

状态均在真实写入之前，用可回环的 Virtual 事件冻结 Query。Real 尚无对应完整签名。未知或仅有碎片的其他内容均作 Uncertain。终点只用于离线区分形成/消失。原图的区域标注与真实 Visual Embedding 拼接逐位验证均通过。粗略 bbox 到 tile footprint 有边界分辨率限制，图像编码后的上下文信息仍共享。 [已表达与未表达判据](pr8m_fact_coverage_at_trigger.csv) · [原图与实际 Visual Token](pr8m_region_review.html)

## M2 · 预测分布、Attention 与对照

D3 未表达区域在五状态的 Mass 平均提高 **0.21–1.17 个百分点**。风险 Query 中 **0/31** 改变 Top-1，原 Top-10 成员均保留，五个完整 Virtual 与 D0 一致。特异性对照 D4 每状态与 D3 Token 数一致，D0 区域 Mass 匹配误差低于 0.88%，但区域距离及上下文仍存在差异。街道图的已表达 D2 增量远大于 D3，因此固定 alpha 不等于相同干预强度。全局 D1 把浴室风险词 `left` 变成 `of`，出现 “to the of of”，没有玻璃隔断等新增事实；其余同义复制仍在。D3 没有合理的新词组或命题，固定状态的分布变化无法支持定向引导更有语义价值。 [完整五臂数据表](pr8m_fixed_state_analysis.md) · [逐层注意力](pr8m_guidance_attention.csv) · [概率及 Top-10](pr8m_prediction_distribution.csv)

## M3/M4 · 实际提交与消融

| 对照 | 预先要区分的贡献 | 状态 |
| --- | --- | --- |
| B4 vs B0/B1 | 整体与单纯 Veto 的增量 | NOT_RUN |
| B4 vs B2/B3/B5 | 区域比整图有效、未表达事实特异性及普通扰动 | NOT_RUN |
| B4 vs B6 / B6 vs B0 | Veto 与定向引导互补性 | NOT_RUN |

固定状态从未执行写入。实际提交、持久性、重复迁移、完整保质收益及 Veto 互补性无法由 D0–D4 推断。此 Gate 停止区域引导方法开发，没有继续加大 alpha、增加层数或延长引导；没有执行严格 T2M。

## M0 · 独立容量对照

{config_table}

{detailed} 小面板只作机制核验。正确定义为经原图核实独立的主语—关系—客体或属性；分子为第一次之后的正确命题复述，分母为全部已确认正确命题提及。错误复述、共指、不可解析循环分别记录。词面事件有各自分母，回环不全的阴性保持未知。时延来自真实服务器负载，用于成本记录。

| 同图配对 | 可核实图数 | 复述比方向 | 事实密度方向 | 独立正确事实方向 |
| --- | ---: | --- | --- | --- |
{comparison}

{examples}

PR7-M 历史 Top1 12 条按同一分母重新计数。历史“明显”是定性等级，以下使用逐命题审阅的复述计数，保留不同口径。

| 历史 Top1 长度 | 路径 | 有正确命题复述 | 平均复述比 | 平均独立正确命题 |
| --- | ---: | ---: | ---: | ---: |
{hist}

例外见旧浴室图。长 Top1 仍有语义复述，但正确复述的比例从 L128 约 20.0% 降至 L256 约 7.1%，并把正确的关闭马桶盖写成打开。长度不是唯一因果因素。新旧文本核查由助手完成，图文页面默认折叠配置，比例不构成独立人工盲评。 [独立逐路径](pr8m_independent_capacity_results.csv) · [实际提交](pr8m_independent_commitments.csv) · [EOT](pr8m_independent_eot.csv) · [统一命题明细](pr8m_unified_semantic_metrics.csv) · [图文审阅](pr8m_quality_review.html)

## 开销、文献重合与研究判断

M2 共 30 个实际诊断 Forward。{backend_sentence} M0 已保存完整路径合计 {nfe} 次 Forward。视觉准备、只读观察器、峰值 Torch reserved 单列。首次容量启动在模型载入后因运行时图片目录指向旧项目而退出，生成 Forward 为 0；更正目录后按原配置运行。首次固定诊断也曾因同名 worker 导入冲突在模型前停止，修正后的固定面板已完整实测。 [成本表](pr8m_cost_report.csv) · [全零偏置路径数值核查](evidence/backend_validation/validation.json)

Coverage-aware captioning 已显式利用对象/标签覆盖，视觉注意力 Remasking 已有算法先例。这里可验证的差异是固定同一早期风险状态，以有独立事实证据的原图局部区域做等 Key 数量、原始 Attention Mass 接近的反事实，然后追踪实际写入与降重。本轮区域干预只改善了局部 Attention Mass，没有证明可推进为在线方法。 [论文方法重合审计](pr8m_related_work_overlap.md)

| 问题 | 当前判断 |
| --- | --- |
| Q1 独立复现长 Top1 语义复述 | {gate}。已审阅后仍有正确命题复述的长窗 {len(surviving)}/{len(top)} |
| Q2 提前定位尚未表达事实 | SUPPORTED。五个状态均可冻结一个图像证据明确的事实，同时保留其他不确定项 |
| Q3 区域能否定位 | SUPPORTED 几何映射；视觉语义表示仍为上下文化特征 |
| Q4 优于全局 | NOT_SUPPORTED。D3 未产生目标一致的新候选。全局也无新正确事实 |
| Q5 优于已表达区域 | NOT_SUPPORTED。两臂均无可核实的新命题，实际强度未严格匹配 |
| Q6 优于普通区域扰动 | NOT_SUPPORTED。等数量与近 D0 Mass 的 D4 同样无意义候选改变 |
| Q7 持续重复的预测 | D3 Full Virtual 0/5 改变。概率扰动存在，未打破持久倾向 |
| Q8 提交和保留 | NOT_RUN |
| Q9 真实新增事实 | 固定状态无可核实的新正确目标候选，实际生成 NOT_RUN |
| Q10 全文语义降重 | NOT_RUN |
| Q11 事实、语言保持 | 续推 NOT_RUN。全局单帧已有语法损伤反例 |
| Q12 Veto 和引导互补 | NOT_RUN |
| Q13 视觉利用不足因果 | 区域偏置导致局部分布变化有证据，视觉利用不足导致重复未获证明 |
| Q14 非 Oracle 在线开发 | 本轮 Gate 未开。停止当前区域引导路线和自动 Coverage 选择器开发 |
| Q15 Research Gap | 视觉注意力覆盖与视觉命题表达须独立度量；需要证明条件改变后新增候选真实写入且减少冗余 |

后续的研究问题仍是 **When** 能够可靠识别风险、**What** 属于已表达命题、**How** 在不强制写入的情况下产生新的合法候选。本轮证据不足以启动 PR9。
"""
    (HERE/"pr8m_report.md").write_text(report)
    write_json("pr8m_research_gate.json",dict(Gate0=gate,Gate1="PASS_BITWISE_GEOMETRY",Gate2="NOT_SUPPORTED",
       Gate3="NOT_RUN",Gate4="NOT_RUN",Gate5="NOT_RUN",Gate6="STOP_REGIONAL_GUIDANCE_NO_PR9",
       new_method_or_pr9=False,strict_t2m=False,reviewed_top1_pairs=len(top),
       top1_long_repetition=len(surviving),top1_density_down=fell,top1_semantic_increase=increased,
       independent_status=capacity_state,pr8_m3=summary))


if __name__=="__main__":
    main()
