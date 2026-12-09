"""Generate the fixed-state table with explicit controls and effect units."""
import csv,json
from collections import defaultdict
from statistics import mean

from common import HERE,rows,jsonlines,readdata

cases={r["case"]:r for r in jsonlines("PR8-M/pr8m_frozen_states.jsonl")}
arms=list(rows("PR8-M/pr8m_candidate_quality.csv"))
attention=defaultdict(list)
for r in rows("PR8-M/pr8m_guidance_attention.csv"):
    if r.get("delta") not in (None,"","MISSING"):
        attention[r["case"],r["arm"]].append(float(r["delta"]))
lines=["# PR8-M2 固定状态区域诊断","",
       "SigLIP2 SO400m，输入 tile 为 384 × 384，14 像素 patch。项目原生预处理为 anyres_max_4，"
       "全图副本与局部 tile 各自编码，经 MLP projector 后重排，局部拼接网格执行 unpad，并在每行附加分隔符。"
       "五个状态的最终多模态 Visual Embedding 逐位重建一致。局部事实引导只用可定位的局部 patch 索引；"
       "D1 使用带全图副本、去行分隔符的全部原生视觉 Key。局部 footprint 是几何映射，特征保持上下文化。",
       "",
       "风险 MASK Query、层 8/16/24/31（零基）、全部 Head、alpha=1 均在运行前冻结。"
       "每个状态首先做原生预测、无偏置观察器预测，两者全分布逐位相同，且与保存的原生 Top-1 及实际提交一致。"
       "下表质量中的 A 是原预测保持，B 是仅有词面变化，E 是出现病句。没有真实写入。"
       "",
       "| 案例 | 实验臂 | 风险 Query 数 | 偏置区 Mass 增量 (pp) | 原风险 ID 概率变化 (pp) | Mean JS (nat) | 风险 Top-1 翻转 | 质量 |",
       "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |"]
for r in arms:
    a=r["arm"];label=r["case"]
    if r["status"]!="COMPLETE":
        lines.append(f'| {label} | {a} | — | — | — | — | — | {r["status"]} |')
        continue
    q=json.loads(r["candidate_review"])
    d=attention[label,a]
    effect=f"{mean(d)*100:.3f}" if d else "—"
    shift=(float(r["mean_guided_p"])-float(r["mean_original_p"]))*100
    lines.append(f'| {label} | {a} | {r["queries"]} | {effect} | {shift:+.3f} | {float(r["mean_JS"]):.7f} | {r["changed_top1"]} | {q["class"]} |')
lines += ["","D3 在 5 个状态、4 张图的 31 个风险 Query 上，Top‑1 翻转为 0/31；每处原 Top‑10 候选集合也保持一致。"
          "五个 D3 的完整 Virtual 均与 D0 完全相同。D3 的 Mass 增量为约 0.21–1.17 pp，四个终点阳性状态的旧 ID 平均概率略降，"
          "自然消失对照的概率反而略升。区域注意力与风险预测概率变化可归因于同状态下已施加的扰动；"
          "这不建立视觉利用不足导致重复的因果链条。",
          "",
          "D2/D3/D4 在每个状态精确匹配局部 Key 数量（18、30、24、54、54）；D4 的 D0 Mass 与 D3 相对误差不到 0.88%。"
          "匹配容许位置不同，而且 D2 的 Mass 增量与 D3 有时相差较大，例如街道图 D2 增 3.84 pp，D3 增 0.21 pp。"
          "因此结果只约束当前一层组、一次 alpha 和选定区域，不排除其他口径局部条件的作用。",
          "",
          "全局增强使浴室一个风险词 left 翻转为 of，形成 “to the of of”。目标签名局部变化，其他完整重复副本仍存在。"
          "羊图全局增强另有一个非目标位置变化。两个变化都未形成冻结的新增事实。",
          "",
          "固定诊断总计 30 次模型 Forward，包含 5 次无偏置等价回放。D5 为可选文本压制，对本轮判定无需执行。"
          "未发现足以进入完整续推的合理内容候选，B0–B6 保留 NOT_RUN，有关实际写入、Veto 互补、迁移和保质的答案仍缺实测。",
          "",
          "[选区与原图](pr8m_region_review.html) · [逐层实测](pr8m_guidance_attention.csv) · [逐 Query 全词表 JS 与 Top-10](pr8m_prediction_distribution.csv)"]
(HERE/"pr8m_fixed_state_analysis.md").write_text("\n".join(lines)+"\n")
