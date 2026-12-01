"""Render PR1's Chinese mechanism report and content-addressed deliverables."""
from collections import Counter,defaultdict
from itertools import combinations
import json
import math
from pathlib import Path
from statistics import mean,median

from common import HERE,PR0,KINDS,LAYERS,MISSING,avg,digest,read,rows,save

CONFIGS=((128,16),(128,32),(128,64),(256,32),(256,64))
COMPLETE_FILES=(
    "pr1_archive_availability_audit.md","pr1_state_validation.json","pr1_region_attention.csv","pr1_attention_head_statistics.csv",
    "pr1_attention_matched_controls.csv","pr1_attention_redistribution.csv","pr1_entropy_step_comparison.csv",
    "pr1_entropy_mask_ratio_comparison.csv","pr1_entropy_commitment_analysis.csv","pr1_layerwise_entropy.csv",
    "pr1_layerwise_candidate_rank.csv","pr1_prediction_collision.csv","pr1_joint_dynamics.csv","pr1_event_timelines.jsonl",
    "pr1_actionable_remask_opportunities.csv","pr1_cost_report.csv","pr1_report.md")


def md(fields,rows):
    def cell(x):
        if x is None:return "MISSING"
        if isinstance(x,float):return f"{x:.5g}"
        return str(x).replace("|","\\|").replace("\n"," ")
    out=["| "+" | ".join(fields)+" |","| "+" | ".join("---" for _ in fields)+" |"]
    out.extend("| "+" | ".join(cell(z) for z in r)+" |" for r in rows)
    return "\n".join(out)


def number(x):
    return None if x in (None,"",MISSING) else float(x)


def deltas(group,metric):
    by=defaultdict(list)
    for r in group:
        value=number(r.get(metric))
        if value is not None:
            by[r["image_id"]].append(value)
    d={id:mean(v) for id,v in by.items()}
    return len(d),sum(v>0 for v in d.values()),sum(v<0 for v in d.values()),avg(d.values())


def attention_blurb(D):
    table=list(rows(HERE/"pr1_attention_matched_controls.csv"))
    control=[]
    for category in ("STRICT","WEAK"):
        for layer in LAYERS:
            for region in ("VIS","REF","LOCAL-C","NORMAL-C"):
                gr=[x for x in table if x["matching_status"]==category and x["layer"]==str(layer) and x["region"]==region]
                m=deltas(gr,"delta_mass_mean")
                d=deltas(gr,"delta_density_mean")
                control.append((category,layer,region,len(gr),m[0],m[3],f"{m[1]}/{m[2]}",d[0],d[3]))
    selected=[]
    for pool,label in (([r for r in D["native_replay"] if r["status"]=="PASS"],"原生等价状态"),
                       ([r for r in D["current_r2_geometry_replay"] if r["status"]=="PASS"],"完整周期同状态重读")):
        selected.append((label,len({r["image_id"] for r in pool}),len(pool),avg(r["seconds"] for r in pool),
                         max((r["reserved_mib"] for r in pool),default=None)))
    return control,selected


def entropy_blurb():
    source=list(rows(HERE/"pr1_entropy_commitment_analysis.csv"))
    out=[]; compare=[]
    for name,condition in (("全程",lambda r:True),("当前MASK≥90%",lambda r:float(r["mask_fraction"])>=.90)):
        groups=defaultdict(lambda:defaultdict(list))
        for r in source:
            if condition(r):
                groups[int(r["L"]),int(r["S"])][r["image_id"]].append((float(r["entropy"]),float(r["confidence"])))
        for l,s in CONFIGS:
            g=groups[l,s]
            out.append((name,l,s,l//s,len(g),sum(len(a) for a in g.values()),
                         avg(mean(z[0] for z in x) for x in g.values()),avg(mean(z[1] for z in x) for x in g.values())))
        for l,s1,s2 in ((128,16,32),(128,32,64),(256,32,64)):
            x,y=groups[l,s1],groups[l,s2]
            common=set(x)&set(y)
            d=[mean(v[0] for v in x[img])-mean(v[0] for v in y[img]) for img in common]
            compare.append((name,l,f"{s1}−{s2}",len(common),sum(x>0 for x in d),avg(d)))
    m=[r for r in rows(PR0/"pr0_matched_effects.csv") if r["feature"]=="prediction_entropy"
         and r["matching_quality"]=="MATCHED_HEURISTIC" and r["time_axis"]=="forwards_to_completion"]
    values=[(r["kind"],r["time_bin"],r["images"],r["rows"],float(r["image_mean_delta"])) for r in m]
    return out,compare,values


def lens_blurb():
    a=list(rows(HERE/"pr1_layerwise_entropy.csv"))
    v=[]
    for kind in KINDS:
        for layer in LAYERS:
            q=[x for x in a if x["kind"]==kind and (x["layer"],x["view"])==(str(layer),"retrospective")]
            v.append((kind,layer,len({z["image_id"] for z in q}),len(q),avg(float(z["entropy"]) for z in q),
                      sum(z["top1"]==z["future_id"] for z in q),sum(z["matches_native_final_top1"]=="True" for z in q)))
    return v


def collision_blurb():
    a=list(rows(HERE/"pr1_collision_matched_pairs.csv"))
    t=[]
    for kind in KINDS:
        for view in ("STRICT","WEAK"):
            g=[r for r in a if kind in r["labels"].split("+") and r["matching_status"]==view]
            n,plus,minus,value=deltas(g,"delta_js")
            t.append((kind,view,n,len(g),f"{plus}/{minus}",value))
    return t


def joint_blurb():
    a=list(rows(HERE/"pr1_attention_redistribution.csv"))
    t=[]
    for side in ("repeat","normal"):
        for layer in LAYERS:
            g=[r for r in a if r["side"]==side and r["layer"]==str(layer)]
            t.append((side,layer,len({r["image_id"] for r in g}),len(g),
                      len({r["image_id"] for r in g if number(r["delta_visual"])<0 and number(r["delta_ref"])>0}),
                      len({r["image_id"] for r in g if number(r["delta_visual"])<0 and number(r["delta_local_c"])>0})))
    return t


def opportunity_blurb():
    f=list(rows(HERE/"pr1_actionable_remask_opportunities.csv"))
    n=Counter();distinct=defaultdict(set)
    strict=[r for r in f if r.get("strict_prospective_B")=="True" and int(r["lead"])>0]
    for r in f:
        n[r["scope"],r["kind"],r["category"]]+=1
        distinct[r["scope"],r["kind"],r["category"]].add(r["image_id"])
    ftable=[(kind,scope,cat,len(distinct[scope,kind,cat]),v) for (scope,kind,cat),v in sorted(n.items())]
    first=min(strict,key=lambda r:(int(r["first_detected"]),int(r["formation"]))) if strict else {}
    return ftable,first,strict


def main():
    plan=read(HERE/"frozen_panel.json")
    src=read(HERE/"cpu_summary.json")
    summary=read(HERE/"analysis_summary.json")
    state=read(HERE/"pr1_state_validation.json")
    audit=state["lens"]
    complete=summary["attention_pass"]==24 and summary.get("r2_corrected_pass",0)==8 and audit["status"]=="COMPLETE"
    ctab,aval=attention_blurb(state)
    ent,compar,etype=entropy_blurb()
    ftab,first,strict=opportunity_blurb()
    costs=list(rows(HERE/"pr1_cost_report.csv"))
    f1=list(rows(HERE/"pr1_f1_archive_equivalence.csv"))
    heads=list(rows(HERE/"pr1_attention_head_statistics.csv"))
    n_images=len({r["image_id"] for r in state["native_replay"] if r["status"]=="PASS"})
    txt=[
      "# PR1 · 重复形成前的 Attention 分配与熵动力学","",
      f"**阶段状态 {'COMPLETE' if complete else 'INCOMPLETE'}。** 已用 {src['native_paths']} 条归档原生轨迹、8 张图。"
      f"固定状态读出合格 {summary['attention_pass']}/24、覆盖 {n_images} 图，实际完成 {summary['replay_nfe']} 次重放 Forward。"
      "用途是机制观察。PR0-D、E15 和下一轮因果干预均为 NOT_RUN。","",
      "## 归档与原生等价性","",
      f"PR0 的完整词面标签可定位 {src['fully_localizable_paths']}/40 条，但全部 40 条都可用于原生预测和提交统计。"
      "PR0 没有留下可重建文本 Attention 的 Q/K，本轮只重放冻结的局部状态。"
      "六个事件按词界、可追踪轮次、可见参考覆盖及稳定 ID 顺序确定。"
      "R2 重新核对后，PR0 的 first/second 只框住周期的首词。本轮补采同一批状态的完整周期。保留首词结果、完整周期定义及相应普通对照。"
      "相关 Layer、位置和图像范围随输入逐条验收。 [归档审计](pr1_archive_availability_audit.md) · [状态验收](pr1_state_validation.json)","",
      "## PR1-A · 文本区域 Attention","",
      md(["范围","独立图","状态","单状态均值秒","最大reserved MiB"],aval),"",
      f"输出 {len(heads)} 个 Query×Layer×区域的逐 Head 汇总单元。"
      "区域 Mass 在全部有效 Key 上归一化。分母为同区域有效 Key 数的 Density、区域内使用重归一化的 Entropy、两种 Top-k Mass 分列。"
      "视觉行分隔、模板、停止和特殊位置归入 SPECIAL。REF 只有另一个真实整段已提交副本可见时才非空。"
      "原生默认调用每轮创建空的临时 Cache 容器。旁路读出显式关闭 Cache，且与默认调用的整生成区 logits、位置 ID、Mask 和原生提交逐态验收一致。"
      "在线候选只用当前状态和当轮预测。回溯区域单列。两种视图的 Query 沿用冻结事件，以便配对，覆盖率不视为全序列在线检出率。","",
      md(["匹配","层","区域","状态行","质量差可定图","平均Mass差","图方向 + / −","密度可定图","平均Density差"],ctab),"",
      f"严格匹配实际只覆盖 {summary['strict_match_frames']} 个状态和 {summary['strict_match_images']} 张图。"
      "弱对照中的 REF、LOCAL-C 差异受跨度距离、当前完成比例和词界覆盖影响。"
      "多个状态上的注意力差异不足以断言重复特异的远端或局部依赖。"
      " [逐Head区域](pr1_region_attention.csv) · [汇总](pr1_attention_head_statistics.csv) · [匹配审计](pr1_attention_matched_controls.csv)","",
      "## PR1-B · 去噪预算与实际提交","",
      md(["分层","L","S","名义配额","图","实际写入","熵 nat","Top-1 P"],ent),"",
      md(["分层","固定L","少步−多步","配对图","少步提交熵更高图","均值差 nat"],compar),"",
      f"同图同 L 的 F1 共 {len(f1)} 对。"
      f"Top-1、Top-5 ID、视觉读出、Layer-31 归一化前隐藏字节分别一致 "
      f"{sum(x['native_top1_equal']=='True' for x in f1)}、{sum(x['top5_ids_equal']=='True' for x in f1)}、"
      f"{sum(x['visual_readouts_exact']=='True' for x in f1)}、{sum(x['pre_norm_layer31_bytes_equal']=='True' for x in f1)} 对。"
      f"拟提交集合一致 {sum(x['planned_equal']=='True' for x in f1)} 对。"
      "因此在 F1 可以把提交选择差异定位到配额与排序。后续轮的上下文随真实提交演化，不能用 F1 等价外推。"
      "在当前面板少步路径的实际写入具有更高的熵。该证据支持相对较早提交不确定预测的解释。"
      "是否存在稳定的低熵模板锁定，需要额外的正常短语配对。"
      " [绝对F及进度](pr1_entropy_step_comparison.csv) · [MASK比例](pr1_entropy_mask_ratio_comparison.csv) · [F1验收](pr1_f1_archive_equivalence.csv)","",
      md(["口径","形成前轮","档案匹配图","位置观测","重复−普通 熵 nat"],etype),"",
      "上表沿用 PR0 的同图同轮置信与词界启发式匹配。R2 这张表的来源是档案定位锚，完整周期分析单列。"
      "R1 多个提前轮次是高熵差，R2 的方向随时点和独立图覆盖改变，R3 的负差来自很少的匹配图。"
      "分离全部 MASK、计划写入、实际退出、未计划、最终事件标注、普通匹配及固定公共位置。提交后概率留空。"
      "ΔH=H(t−1)−H(t)，原 PR0 熵差仍有独立字段。","",
      "## PR1-C · 层间候选形成","",
      md(["口径","实际层","独立图","Query×时点","预测熵 nat","最终写入ID已是Top-1","原生当轮Top-1相同"],lens_blurb()),"",
      f"Logit Lens 使用真实 Final RMSNorm 与 {audit['lm_head_shape'][0]}×{audit['lm_head_shape'][1]} FP16 LM Head。"
      f"全生成区见证 logits 逐字节复现，{sum(x['pass_rows'] for x in audit['state_validation'])}/"
      f"{len(audit['state_validation'])} 个代表时点的末层预测也通过定量比对。"
      "原始头输出和采样约束后的 logits 分列。所选示例的最终写入 ID 主要到 Layer 31 才成为 Top-1。"
      "8/16/24 层是采样点，无法定位 25–30 的具体转变层。非末层投影仅用于内部诊断。"
      " [逐层熵](pr1_layerwise_entropy.csv) · [候选排名](pr1_layerwise_candidate_rank.csv)","",
      "## PR1-D · 跨位置预测碰撞","",
      md(["口径","匹配","独立图","配对行","图JS差 + / −","平均JS差（重复−普通）"],collision_blurb()),"",
      f"档案跨位置 JS 只覆盖当时双 MASK 且由固定偏移或当轮同候选枚举的对。"
      "Top-5 交集点积是全词表碰撞分数下界，候选概率质量一并保留。"
      f"选定隐藏状态另有 {summary['lens_pairs']} 条全词表、分层点积/JS。"
      "整句远距双 MASK 的同置信严格配对尤其稀少。相似性与同 Top-1、位置词类及计划提交共同相关，不能把确定性生成中的点积解释为实际重复概率。"
      " [跨位置明细](pr1_prediction_collision.csv) · [置信匹配](pr1_collision_matched_pairs.csv)","",
      "## PR1-E · 固定 Query 的联合时间线","",
      md(["对象","层","覆盖图","相邻已测区间","曾出现VIS降且REF增的图","曾出现VIS降且LOCAL-C增的图"],joint_blurb()),"",
      "表中的并发变化发生在原生实际采样的时点之间。VIS 降、REF 增在普通对照也出现。"
      "不同区域共享 Softmax 归一化，且 REF 从空区变为可用时，其质量变化含长度与可见性因素。"
      "逐固定 Query 保存质量、密度、熵、Top-1 变化和联合提交，不将跨事件的均值连成一个事件的动力学。"
      "稀疏采样下，不能确定某些跳变的先后，更不能判成视觉信息转移的因果机制。"
      " [联合读数](pr1_joint_dynamics.csv) · [相邻测量区间](pr1_attention_redistribution.csv) · [事件时间线](pr1_event_timelines.jsonl)","",
      "## PR1-F · 提前干预机会","",
      md(["口径","时间定义","类别","图","事件行"],ftab),"",
      f"有 {src['horizon_audit']['retrospective_lead_gt4']} 条历史首触发记录早于四轮预测窗口，只作为回溯。"
      f"仅从现有文字结构得到已提交组件的早期候选涉及 {len(src['horizon_audit']['exact_online_B_images'])} 图。"
      f"同时满足 0–4 窗口、至少提前一轮、原生当轮拟写入相关风险位置、有后续轮次的 B 类只来自 "
      f"{len({r['image_id'] for r in strict})} 图。"
      "K=0、几何可定位但本轮没有风险写入、已经形成其他重复和目标完成时刻均分列。",""]
    if first:
        txt.extend([f"最早严格候选出现在 COCO {first['image_id']} 的 {first['path']}，F{first['first_detected']} 可定位，"
                    f"F{first['formation']} 形成，K={first['number_committed_components']}，候选是正在形成副本的零基位置 "
                    f"{first['actual_legal_positions']}。现有其他重复已存在。该轮配额 {first['native_quota']}，尚余 "
                    f"{first['native_remaining_forward']} 轮。在保持原生实际提交容量的算术模型下仍少 "
                    f"{first['needed_extra_writes_under_native_capacity']} 次写入。"
                    "重新分配配额有数学空间，但模型能否有效填充及维持质量仍未验收。",""])
    txt.extend([
      "## 机制判断与停止条件","",
      md(["Gate","判断","证据"],[
        ("A 文本区机制","INCONCLUSIVE","VIS 下降与 REF 提升可在部分状态同时出现，普通也有。严格匹配独立图不足，不能认定远端或局部更具特异性。"),
        ("B 预测熵机制","SUPPORTED · 相对不确定时提交","同 L 的 F1 预测读出相同。少步的实际提交更高熵，匹配 R1 多为正差。低熵早收敛、R2/R3 特异性仍 INCONCLUSIVE。"),
        ("C Early T2M","INCONCLUSIVE","真正满足早期窗口与当轮拟写入的候选集中单图。维持原生写入量仍有缺口，独立图未复现。"),
        ("D 因果实验","NOT_RUN","缺少跨图、几何和同预算配对。当前证据优先支持解释原生提交配额差异。")]),"",
      "如果后续获得可复查的 B 类机会，应首先在当前可见的正在形成副本中选完整的已提交词组件。"
      "REF 撤销属于另外一个因果问题。PR1 的 Attention 强度无法决定撤销哪一侧更有效。"
      "本轮收尾，不执行干预或扫描阈值。","",
      "## 计算与产物","",
      f"归档接收 {src['native_nfe']} 次历史原生 Forward。CPU 汇总新增 0。Logit Lens 仅投影归档向量，新增语言模型 Forward 为 0。"
      f"Attention 读出新增 {summary['replay_nfe']} 次完整 Forward，包含同一状态的配对原生验收与 R2 完整周期更正。"
      "首轮启动漏填种子，第二次在模型首层 SDPA 之前因预期 Cache 容器形态断言中止。失败现场及后续明确恢复分开计入成本。"
      "共享 GPU 延迟是观测值。 [实际开销](pr1_cost_report.csv) · [执行清单](pr1_manifest.json)","",
      "### 图","",
      "- [三种时间轴的预测熵](pr1_figures/entropy_alignments.svg) · [提交时熵分布](pr1_figures/commit_entropy_distribution.svg) · [MASK比例熵分布](pr1_figures/mask_entropy_distributions.svg)",
      "- [R1/R2/R3 与普通位置的差](pr1_figures/matched_entropy_by_type.svg) · [固定位置轨迹](pr1_figures/fixed_query_prediction_timelines.svg)",
      "- [区域质量与熵的真实时序](pr1_figures/region_and_entropy_by_fixed_query.svg) · [层间 Logit Lens](pr1_figures/layerwise_logit_lens.svg)",""
    ])
    path=HERE/"pr1_report.md"
    path.write_text("\n".join(txt))
    evidence={}
    for f in (HERE/"evidence_attention",HERE/"evidence_lens",HERE/"evidence_attention_abort",HERE/"evidence_r2"):
        if f.exists():
            for j in f.rglob("*.json"):
                evidence[str(j.relative_to(HERE))]=digest(j)
    deliverables=list(COMPLETE_FILES)+[str(f.relative_to(HERE)) for f in sorted((HERE/"pr1_figures").glob("*"))]
    save("pr1_manifest.json",dict(status="COMPLETE" if complete else "INCOMPLETE",
          experiment="PR1 Attention Redistribution and Entropy Dynamics",phase1=src,summary=summary,
          state_plan_sha256=digest(HERE/"frozen_panel.json"),r2_geometry_plan_sha256=digest(HERE/"r2_full_panel.json"),
          no_new_full_native_generation_paths=True,hidden_projection_language_model_forwards=0,no_intervention=True,
          PR0_D="NOT_RUN",E15="NOT_RUN",report_gate={"A":"INCONCLUSIVE","B":"SUPPORTED_HIGH_ENTROPY_COMMIT_DESCRIPTIVE",
                  "C":"INCONCLUSIVE","D":"NOT_RUN"},deliverable_sha256={name:digest(HERE/name) for name in deliverables},
          evidence=evidence))
if __name__=="__main__":
    main()
