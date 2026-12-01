"""Render the measured PR0 diagnostics without extending the experimental branch."""
from collections import Counter
import csv
from statistics import median
from pathlib import Path

HERE=Path(__file__).resolve().parent


def table(titles, rows):
    def fmt(x):
        return f"{x:.4f}" if isinstance(x,float) else "MISSING" if x is None else str(x)
    return "\n".join(["| "+" | ".join(titles)+" |","| "+" | ".join("---" for _ in titles)+" |"]+
                     ["| "+" | ".join(fmt(x) for x in r)+" |" for r in rows])


def report(m,plan,scores,lead,by_config,contexts):
    done=m["full_panel"]
    gate=m["gpu"].get("stage","NOT_RUN")
    cost=list(csv.DictReader((HERE/"pr0_cost_report.csv").open()))
    validation=[x for x in cost if x["status"]=="NATIVE_UNINSTRUMENTED_KERNEL_EQUIVALENCE_COMPARATOR"]
    statuses=Counter(x["status"] for x in cost if x["native_forward"] and int(x["native_forward"])>0)
    raw=sum(int(x["hidden_raw_bytes"]) for x in cost if x.get("hidden_raw_bytes") not in ("","MISSING"))
    result=[
        "# PR0 · 内部状态能否预警重复形成","",
        f"**原生诊断 {m['paths_saved']}/40，合格 {m['paths_qualified']} 条。** 调度状态为 `{gate}`。"
        "E14、L0 与 ST0 保持独立。PR0-D 为 NOT_RUN。","",
        "## 相关工作",
        "",
        "CoTA 和 CoTA++ 已用邻域上下文熵改变提交顺序。Mask Prior Drift 工作已检验少步重复、MASK 隐藏表征与视觉注意力。"
        "VGR 和 CORE 已分别使用去噪波动或扰动敏感性选择修订位置。近期 CD-APC 和 VIGOR 都已研究视觉证据参与提交。"
        "PR0 的问题限定在无 Cache 原生路径的预警价值和合法早期撤销机会。 [文献与指标定义](pr0_related_work.md)","",
        "## PR0-A · 固定面板和原生观测","",
        table(["E8 序号","COCO ID","抽样层","用途"],[(x["panel_index"],x["image_id"],x["stratum"],x["split"]) for x in plan["panel"]]),"",
        "冻结 8 图、5 个配置。普通层按 L128/S32 未见对应重复抽样，其他条件仍可出现重复。每个图的所有步数和位置位于同一图像划分。"
        "模型使用全窗口双向注意力，温度 0。旧归档能为其中 32 条路径提供 ID、NFE 和提交位置对照。E8 曾有固定状态的图像条件探针，覆盖不足以代表 PR0 的原生轨迹。","",
        table(["L=B","S","计划","已保存","通过原生轨迹核查","观察总秒数","最大 reserved MiB"],[
            (x["L"],x["S"],8,by_config[x["L"],x["S"]]["saved"],by_config[x["L"],x["S"]]["valid"],
             sum(float(r["wall_seconds"]) for r in cost if r.get("L")==str(x["L"]) and r.get("S")==str(x["S"])),
             max((float(r["reserved_mib"]) for r in cost if r.get("L")==str(x["L"]) and r.get("S")==str(x["S"])),default=None))
            for x in plan["configs"]]),"",
        f"参考判定为 {dict(statuses)}。历史归档不同的结果仍单列来源。"
        "若当前主机复核通过，要求逐步原生提交、所有 MASK 的 Top-1 与实际选中位置置信度一致。"
        "首轮等价性试验另比较完整生成区 logits 字节。截取选定层原生 SDPA 后的 Q/K，在 GPU 侧重建分析行。原生 SDPA 返回值原样传递。"
        "第 8、16、24、31 层为实际 0 基模块索引。隐藏向量取模块输出，第 31 层读出位于最终 RMSNorm 之前。视觉 Key 使用 Prefill 范围，排除与已知 image_newline embedding 完全相等的行分隔。"
        "保留 base 和 unpad 后网格的行列形状及序列位置。逐 Head 统计有效视觉质量、条件熵、Top-8 质量和跨位置余弦。"
        "原生 logits、全词表预测熵、Margin 和前后轮 JS 分列。Confidence 基线取同一原生 logits 的 FP32 Top-1 概率，保留真实已选位置的 FP64 原生置信作复核。JS 仅在所需轮次、位置都存在 MASK 分布时计算。"
        "候选 counterpart 采用冻结的固定偏移和当前相同预测规则。未覆盖的跨位置对保持缺失。","",
        f"计入 {m['native_forward_saved']} 次原生观测 Forward，另有 {m['extra_equivalence_forward']} 次等价性对照 Forward。"
        f"远端原始隐藏向量档案约 {raw/2**30:.2f} GiB，按步和层保存 MASK 行。完整 Attention 矩阵未持久保存。"
        "同一次 Forward 的观察增加运算与记录延迟，单次对照耗时只用于量级审计。"
        "一次补充复核在生成返回后因配置字段重复无法写出，保留原日志，未保存的实际 Forward 计数为 MISSING。"
        " [原生核查](pr0_state_validation.json) · [逐路径成本](pr0_cost_report.csv)","",
        "## PR0-B · 重复的形成和匹配差值","",
    ]
    if validation:
        cmp=validation[0]
        observed=next(r for r in cost if r["path"]==cmp["path"] and r["status"]=="PROBE_EXACT")
        result[result.index("## PR0-B · 重复的形成和匹配差值"):result.index("## PR0-B · 重复的形成和匹配差值")]=[
            f"等价性试验的同配置原生路径用时 {float(cmp['wall_seconds']):.2f} 秒，开启读出为 {float(observed['wall_seconds']):.2f} 秒。"
            "两者均记录生成区 logits 哈希，并非正式部署的纯推理吞吐比较。",""]
    by_condition=[]
    for cfg in plan["configs"]:
        group=[c for c in contexts if c["base"]["L"]==cfg["L"] and c["base"]["S"]==cfg["S"]]
        evaluated=[c for c in group if not c["bad"]]
        positive=[sum(any(e["kind"]==kind for e in c["events"].values()) for c in evaluated)
                  for kind in ("R1","R2","R3")]
        by_condition.append((cfg["L"],cfg["S"],cfg["L"]//cfg["S"],len(group),len(evaluated),*positive))
    result.extend([table(["L=B","S","名义每轮配额","有效轨迹","可定位词面标签轨迹","R1阳性","R2阳性","正式R3阳性"],
                         by_condition),""])
    by_kind=[]
    for k in ("R1","R2","R3"):
        paths=[c for c in contexts if any(y["kind"]==k for y in c["events"].values())]
        events=[y for c in paths for y in c["events"].values() if y["kind"]==k]
        by_kind.append((k,len(paths),len({c["base"]["image_id"] for c in paths}),len(events),
                        sum(y["onset"]==1 for y in events),median([y["onset"] for y in events]) if events else None))
    result.extend([table(["口径","已定位阳性路径","独立图像","嵌套事件行","F1 已提交","完整提交轮中位"],by_kind),"",
        "提交轮是最后一个重复组件的实际提交时刻。另核首次满足可见词界和句界的轮次，用后者作为预警目标。F1 已形成的事件只有 F1 提交前读出。R1/R2 使用有词界的词面周期，R3 要求有完整句界。"
        "有不可解析最终片段的路径保留已定位阳性与覆盖状态，主检测和普通对照不把未定位部分作阴性。"
        "匹配按同图同轮、序列位置、词类启发式、当前候选词宽、计划提交状态和置信度排序；弱匹配独立列明。"
        "比较在距完成 0、1、2、4 轮以及当前 MASK 比例区间分别汇总。重复、普通差值先按图聚合。"
        "匹配使用的最终事件坐标仅用于离线指定正负样本。"
        " [形成时间线](pr0_repetition_formation_timeline.csv) · [普通对照](pr0_matched_controls.csv) · [按图差值](pr0_matched_effects.csv)","",
        ])
    effects=[r for r in csv.DictReader((HERE/"pr0_matched_effects.csv").open()) if r["matching_quality"]=="MATCHED_HEURISTIC"
             and r["time_axis"]=="forwards_to_completion" and r["time_bin"] in ("1","2","4")]
    if effects:
        probes=["prediction_entropy","entropy_change","confidence_fluctuation","visual_mass",
                "visual_entropy","visual_similarity","hidden_similarity","prediction_similarity"]
        result.extend([
            "下表给出各指标在较严格匹配中的图像平均差（重复减普通）。括号内是独立图像数。提前轮次为 1、2、4。",
            "",
            table(["口径","读出","提前1轮","提前2轮","提前4轮"],[
                (kind,metric,*[
                    next((f"{float(r['image_mean_delta']):+.5f}（{r['images']}）" for r in effects
                          if r["kind"]==kind and r["feature"]==metric and r["time_bin"]==lead),"MISSING")
                    for lead in ("1","2","4")])
                for kind in ("R1","R2","R3") for metric in probes]),"",
            "固定原生 Forward 与固定 MASK 比例区间的对照分列在匹配明细。不同长度、提交配额和已显现上下文可能共同改变这些统计。",
            "",
        ])
    result.extend(["## PR0-C · 提前检测与可撤销组件",""])
    rows=[]
    for z in scores:
        c=next((x for x in lead if (x["kind"],x["signal"])==(z["kind"],z["signal"])),{})
        rows.append((z["kind"],z["signal"],z["status"],z["test_images"],z["positive_images"],
            z.get("AUROC"),z.get("AUPRC"),z.get("precision"),z.get("recall"),z.get("false_trigger_rate"),
            c.get("median_lead_event_rows"),len(c.get("actionable",[])) if done else None))
    result.extend([table(["口径","指标","状态","留出图","留出阳性图","AUROC","AUPRC","精确率","召回率","误触发率","事件行 lead 中位","早期K>0图"],rows),"",
      "观察单位是本轮仍为 MASK 的 Query。在完整形成前 0–4 轮进入目标事件坐标是离线阳性。分数方向和阈值从开发图冻结，留出分数按图等权。"
      "同支持集的词面和 Confidence 基线在明细中另算。形成轮的 lead 为 0，代表提交前同一 Forward。正的 lead 表示至少早一轮。"
      "事后能将高分 Query 对到最终事件仅说明信号命中。合法 K>0 还要求当时可识别已提交完整词组件、存在相关未提交及拟提交位置、并有后续 Forward。"
      "该条件只是可执行机会的保守审计，配额补偿、质量保持和因果收益仍需独立实验验证。"
      " [分数和对照](pr0_early_detection_results.csv) · [逐事件时序](pr0_lead_time_analysis.csv)","",
      "## 研究判断",""])
    if not done:
        result.append("完整图像留出结果尚未产生，提前检测与 PR0-D 启动条件为 INCONCLUSIVE。现有阳性事件仅作阶段记录。")
    else:
        gate_evidence=[]
        for kind in ("R1","R2","R3"):
            g=[x for x in scores if x["kind"]==kind and x["status"]=="MEASURED_HELD_OUT"]
            lexical=next((x for x in lead if x["kind"]==kind and x["signal"]=="lexical"),{})
            ranking=[r for r in g if r["signal"] not in ("confidence","lexical") and
                     all(r.get(f"AUPRC_{k}_common") is not None for k in ("score","confidence","lexical"))]
            better=[r for r in ranking if r["AUPRC_score_common"]>max(r["AUPRC_confidence_common"],r["AUPRC_lexical_common"])]
            actionable=[(x["signal"],x.get("actionable",[])) for x in lead if x["kind"]==kind and x.get("actionable")]
            for row in better:
                actionable_images=set(next((x["actionable"] for x in lead
                    if x["kind"]==kind and x["signal"]==row["signal"] and "actionable" in x),[]))
                improved={d["image_id"] for d in row["common_support_by_image"]
                          if all(d.get(f"AUPRC_{key}") is not None for key in ("score","confidence","lexical"))
                          and d["AUPRC_score"]>max(d["AUPRC_confidence"],d["AUPRC_lexical"])}
                gate_evidence.append((kind,row["signal"],sorted(improved),sorted(improved&actionable_images)))
            desc="、".join(x["signal"] for x in better) or "无"
            result.append(f"- **{kind}**。同支持集 AUPRC 高于两项基线的指标为 {desc}。"
                          f"词面基线的严格早期 K>0 对应 {len(lexical.get('actionable',[]))} 张留出图。"
                          f"当前信号与合法候选共同命中的图像明细为 {actionable or '无'}。")
        if gate_evidence:
            result.extend(["",table(["口径","内部指标","逐图AUPRC同时超过两项基线","其中有严格早期K>0的图"],gate_evidence)])
        if not any(len(x[-1])>=2 for x in gate_evidence):
            result.extend(["","**PR0-D Gate 为 INCONCLUSIVE。** 同一内部指标在多张独立留出图上同时胜过两项基线，且命中严格早期 K>0 机会的条件尚未满足。"])
        result.extend(["","只有 3 张留出图，同图内存在大量相关事件。数值读出提前触发可能仍不知道该撤销哪个词。"
                       "本轮只给当轮词界支持的组件记 K，保留配额与质量待验证状态。"
                       "单指标的排序收益、独立图机会和误触发需要共同判断。这一面板只含 LLaDA-V 视觉任务，无法断言信号仅在 dVLM 中存在。PR0-D 未执行。"])
    (HERE/"pr0_report.md").write_text("\n".join(result)+"\n")
