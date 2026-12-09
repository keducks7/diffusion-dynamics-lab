"""Render the PR2 handoff with sealed evidence and independent-image denominators."""
from collections import defaultdict
from hashlib import sha256
import json
from statistics import mean

from analyze import HERE, KINDS, MAIN, SOURCE, read, setup_paths
from quality import rows


def percent(x):
    return "MISSING" if x is None else f"{100*x:.1f}%"


def number(x):
    return "MISSING" if x is None else f"{x:.2f}"


def condition(r):
    return f"L{r['L']}/S{r['S']}" if r["policy"]=="fixed" else f"L{r['L']}/τ=.90"


def digest(file):
    h=sha256()
    with file.open("rb") as stream:
        for chunk in iter(lambda:stream.read(2**20),b""):
            h.update(chunk)
    return h.hexdigest()


def report():
    s=read(HERE/"pr2_summary.json")
    conditions=s["condition_metrics"]
    final=[r for r in conditions if r["policy"]=="threshold"]
    assert len(final)==2 and sum(r["paths"] for r in final)==16
    assert s["threshold_f1"]==16 and s["fact_review_complete"]==56 and not s["provisional_gpu_status"]
    lines=[
        "# PR2 · 虚拟重复动力学与纯置信度阈值解码","",
        "**结论。** 固定状态的完整虚拟预测能在部分图像上提前暴露重复。转化率随重复类型和确认分母变化。纯阈值解码减少了 p<.90 的写入和若干词面重复，实际 NFE 同时显著增加。仍检出词面重复、语义复述和有明显画面错误的流畅描述。当前 Gate 尚不支持低成本主动 T2M。","",
        "## 实验范围与原生等价性","",
        "| 路径 | 独立图 | 路径数 | 实际 Forward | 新增完整诊断 Forward |",
        "| --- | --- | --- | --- | --- |",
        f"| PR0 固定配额归档 | 8 | 40 | {s['fixed_forward']} | 0 |",
        f"| 纯阈值 τ=.90 | 8 | 16 | {s['threshold_forward']} | 0 |","",
        "LLaDA-V、B=L、全窗口双向 SDPA、温度 0、同一 COCO 图和描述 Prompt。阈值组仅改提交集合，所有达标位置同时写入，空集时选一个。EOT 行为及可见输入沿用原生实现。16/16 F1 通过档案验证，其中 1 个完整 logits 哈希见证，16 个几何、隐藏输出字节与原生 Top-1/Top-5 验证。预测统计共享生成 Forward。未执行 Remasking、模型训练或附加的 Attention 采集。 [实现审计](pr2_threshold_implementation_audit.md) · [F1验收](pr2_f1_equivalence.csv)","",
        "## PR2-A/B · 虚拟候选到真实重复","",
        "Real 保存提交前真实状态，Virtual 补入每个 MASK 的当前原生 Top-1，Planned 只应用当步实际计划。Virtual 内临时 EOT 后的预测仍保留，已提交的真实 EOT 才限制可写范围。严格分词回环，MASK 与特殊符号形成边界，完整句 R3 需要句界和至少四词。R1 的功能词阳性独立列示。R2 使用周期 2–16，四词部分短语保留为诊断类别。相同路径、类型、词面签名和两副本坐标跨轮去重，不合并嵌套的 R2/R3。","",
        "| 策略 | 类型 | 候选图 | 可确认图 | 唯一候选 | 已核实 | 当轮 | 提前 1–4 轮 | >4 轮 | 自然消失 | 重叠的其他重复 | 最终 EOT 外 | 未核实 | 仍保留 | 0–4 轮转化 | 图均转化 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for a in s["event_metrics"]:
        c=a["categories"]
        values=[a["policy"],a["kind"],a["images"],a["verified_images"],a["n"],a["known"],c.get("SAME_ROUND",0),
                a["n_1_4"],c.get("LATER_THAN_4",0),c.get("DISAPPEARED",0),c.get("OTHER_OVERLAPPING_REPEAT",0),
                c.get("OUTSIDE_FINAL_EOT",0),c.get("UNVERIFIED_TOKEN_ALIGNMENT",0),a["retained"],
                percent(a["n_0_4"]/a["known"]) if a["known"] else "MISSING", percent(a["mean_image_0_4"])]
        lines.append("| "+" | ".join(map(str,values))+" |")
    lines += ["","确认阴性含可核实自然消失、另一个局部重叠重复及真实终止截去的候选。发生在过去已形成或早已超出真实 EOT 的候选在明细单列。分词覆盖不够时标记未核实，不进入确认转化分母。当步 Planned 和当步实际提交核对一致，两者首次合法事件轮相同。真实事件有时会因后续词边界改变而从终点词面指标消失，因此终点保留单列。图均按独立图先算比率，避免少数长循环支配汇总。","",
        "| 策略 | 类型 | 提前 1–4 轮可确认图 | 提前事件数 | 实际提前中位轮 |","| --- | --- | ---: | ---: | ---: |"]
    for a in s["event_metrics"]:
        if a["kind"] in MAIN:
            lines.append(f"| {a['policy']} | {a['kind']} | {a['early_images']} | {a['n_1_4']} | {number(a['median_early'])} |")
    lines += ["","Virtual 是边缘 Top-1 的拼接。它提供观察窗口，但事件提前不保证可区分自然消失、替代重复或无法映射的预测，也不代表可联合实现。 [完整时间线](pr2_virtual_sequence_timeline.jsonl) · [去重事件](pr2_virtual_repetition_events.csv) · [逐配置转化](pr2_repetition_conversion.csv)","",
        "## PR2-C/D · 纯阈值与固定配额","",
        "| 配置 | 图 | 平均 NFE | 有效长度 | p<.90 的正文写入 | R1 阳性 | 功能词 R1 阳性 | R2 阳性 | 整句 R3 阳性 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for a in conditions:
        each=[f"{a[k]['positive']}/{a[k]['evaluable']}" for k in ("R1","R1_FUNCTION","R2","R3")]
        lines.append(f"| {condition(a)} | {a['paths']} | {a['mean_nfe']:.2f} | {a['mean_length']:.2f} | {a['p_below_total']}/{a['effective_token_writes_total']} | "+" | ".join(each)+" |")
    lines += ["","词面阳性的分母仅含可确认阳性和可确认阴性。因严格回环而无法确认的整段不视为阴性。每条路径的事件数、覆盖率、停止轮次以及同图与每种固定预算的配对均已保存。","",
        "| 配置 | 独立正确事实均值 | 冻结事实平均覆盖率 | 明确错误均值 | 无法核实均值 | 明显语义复述 | 流畅 / 局部损伤 / 退化 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    for a in conditions:
        lang=a["language_quality"]
        lines.append(f"| {condition(a)} | {a['mean_correct_facts']:.2f} | {percent(a['mean_fact_coverage'])} | {a['mean_error_facts']:.2f} | {a['mean_unverifiable']:.2f} | {a['redundancy'].get('MATERIAL',0)}/{a['paths']} | {lang.get('FLUENT',0)} / {lang.get('MINOR',0)} / {lang.get('DEGRADED',0)} |")
    lines += ["","56 条全文均按同图冻结事实清单核查。23 条复用 L0 的事实与命题审阅，要求最终 ID 和文本均一致，其他记录由助手查看原图和输出后定性标注。语言和事实独立计量。冗余用等级比较，新路径未建立独立人工的逐命题量化审阅。","",
        "| 配置 | 实际 NFE 区间 | fallback 轮数 / 全部轮数 | EOT 首次实际写入轮 |",
        "| --- | --- | ---: | --- |"]
    for a in final:
        r=a["threshold_paths_nfe_span"]
        eot=", ".join(f"F{k} × {v}" for k,v in a["new_eot_first_steps"].items())
        lines.append(f"| {condition(a)} | {r[0]}–{r[1]} | {a['fallback']}/{a['true_model_forwards']} | {eot} |")
    lines += ["",
        "在同一预测状态和无并列决策差异时，取所有过阈值位置等于相应数量的 Top-K。阈值改变的是每轮动态配额与后续上下文。固定组与阈值组实际 NFE 不重叠，当前只能比较协议的整体结果。固定组耗时取自 22986 的 PR0，带 Attention 与隐藏读出，阈值组使用 22938，并测量本次轨迹保存前的端到端生成路径及预处理。不同 host 和观测开销使延迟无法作为同口径速度优势。",
        f"阈值组逐图平均实测路径耗时 {s['threshold_wall_seconds']:.2f} 秒，峰值保留显存 {s['threshold_peak_mib']:.0f} MiB。按卡分片的单次权重加载时间与逐图视觉预处理时间单列。 [同图配对](pr2_fixed_threshold_pairs.csv) · [图文审阅](pr2_quality_review.html) · [逐路径开销](pr2_cost_report.csv)","",
        "## PR2-E · 高置信度重复、同轮写入及 fallback","",
        "| 配置 | 类型 | 终点事件 | 全组件≥.90 事件 / 图 | 全组件≥.90 且同轮 事件 / 图 | 含 fallback 的事件 |",
        "| --- | --- | ---: | --- | --- | ---: |"]
    for a in conditions:
        for k in ("R1","R1_FUNCTION","R2","R3"):
            t=a[k]
            fb=t["events_with_any_fallback"]
            lines.append(f"| {condition(a)} | {k} | {t['events']} | {t['events_ge_tau']} / {t['independent_images_ge_tau']} | {t['ge_tau_same_step']} / {t['independent_images_ge_tau_same_step']} | {fb if fb is not None else 'MISSING'} |")
    lines += ["","事件所有 Token 初次写入均≥.90才计为高置信度事件，包括整句事件位置内的标点。逐词用词内最低概率判定置信分段。[逐配置置信分段](pr2_confidence_bins.csv)按路径、类型和组件坐标去重。各分段、实际写入轮、同轮标记、当时虚拟风险、以及该事件是否保留至终点均在明细。同阶段普通对照按同图、同路径、同实际写入轮、词类启发标签、词宽及距离≤32选择，固定 5 个百分点的概率平衡子集单列。对照覆盖稀疏的类型不作因果推断。",
        "[全部合法事件逐组件统计](pr2_high_confidence_repetition.csv) · [普通匹配](pr2_commitment_matched_summary.csv)","",
        "## PR2-F · 可定位的早期组件","",
        "| 配置 | 类型 | B 候选 / 图 | 提前 1–4 轮 / 图 | 再限当轮计划写入且有后续轮 / 图 | 均高置信的历史写入事件 |",
        "| --- | --- | --- | --- | --- | ---: |"]
    for b in s["opportunity_summary"]:
        if b["legal_rows"]:
            lines.append(f"| {condition(b)} | {b['kind']} | {b['legal_rows']} / {b['legal_images']} | {b['early_rows']} / {b['early_images']} | {b['with_planned_now']} / {b['with_planned_now_images']} | {b['rows_with_all_prior_p_high_at_tau']} |")
    witness=rows(HERE/"pr2_pr1_witness_75051.csv")[0]
    assert witness["reproduced_with_complete_virtual"]=="1"
    lines += ["",
        f"COCO 75051 的 L256/S64、F34、K=1 坐标 [156] 在完整虚拟序列中复现，真实目标 F38 形成。位置 156 在 F{witness['commit_forward']} 写入，置信度 {float(witness['p']):.4f}，熵 {float(witness['entropy']):.4f} nat，写入当轮未被本检测器标为虚拟风险。原 PR1 审计显示原生自然写入差 1 次。该图已有其他重复，完整虚拟序列也显示有多个合法的参考副本。",
        "B 需要当前可见的整段参考、尚未完整形成的目标和经回环验收的已提交词组件。A 类全 MASK 只能延迟计划提交。可定位与可在相同预算续推分列，动态阈值组的固定实际 NFE 可行性仍需干预实验才知道。 [历史提交](pr2_historical_commitment_risk.csv) · [机会表](pr2_actionable_remask_opportunities.csv) · [75051 见证](pr2_pr1_witness_75051.csv)","",
        "## 证据与研究 Gate",""]
    lines += [
        "| Gate | 判断 | 触发证据与边界 |",
        "| --- | --- | --- |",
        "| A 虚拟预警 | **INCONCLUSIVE，提前可见性已观测** | 多图可提前看到真实事件，转化并不稳定。固定组内容 R1 仅有 63/303 条在 0–4 轮兑现，阈值组 61 条全部自然消失。直接拿全部虚拟事件当干预触发会产生大量无效动作。 |",
        "| B 阈值改变重复 | **SUPPORTED，限配对协议表现** | 16 条阈值路径终点内容 R1/R2 均为 0。整句 R3 仍有单图残留，且实际 NFE 与固定配额完全不重叠。 |",
        "| C 高置信度错误提交 | **阈值正式重复证据不足** | 固定组出现在一张披萨图上同轮写入的高置信内容 R1。阈值组没有全组件都≥.90的正式 R1/R2/R3，唯一整句是混合置信度且大部分组件来自 fallback。 |",
        "| D 低成本 Early T2M | **INCONCLUSIVE，未通过** | 四词部分重复有跨图几何机会。正式整句在阈值组没有同时满足提前、当轮风险写入及有后续轮的 B 机会。固定组正式 R2/R3 各只有一图，且核实的原生预算仍缺至少一次自然写入。 |",
        "",
        "## Q1–Q8 与典型案例","",
        "- **Q1** 可以提前看到部分风险。固定组的合法内容 R1、R2、整句 R3 先于真实提交 1–4 轮的图像数分别为 4、3、2。只按事件汇总会高估部分类型在独立图像上的转化。",
        "- **Q2** 逐类型差别很大。固定组内容 R1 自然消失 190/303，功能词 R1 为 2048/2465。阈值组内容 R1 的 61 条和 R2 的 10 条合法候选全部自然消失。重叠的其他重复、提前终止和未核实各自计数。",
        "- **Q3** 固定组在同状态的 F1 预测一致证据与少步写入较低置信度的观测相符。只看重复 Token 时，同图同轮的普通对照覆盖有限且方向不总一致。固定组也有高置信度并行写入的重复，因此不能把所有重复归因于低置信度。",
        "- **Q4** 阈值组 16/16 没有终点内容 R1 或 R2。整句 R3 在 L128 为 1/8，在 L256 为 0/8。对照中有因回环失败而无法确认阴性的路径，因此表中保留各自分母。L128 平均 118.25 NFE，约为 S64 的 1.85 倍。L256 平均 234.00 NFE，约为同长度 S64 实际值的 3.71 倍。",
        "- **Q5** 固定 L128/S16 的 COCO 22861 有 61 个全组件≥.90且同轮写入的内容 R1 事件，这些事件都来自同一张图。阈值组唯一终点整句重复发生在 COCO 102478。句子“A baseball glove is located towards the left side of the image.”在 F120 形成重复，26 个重复位置中 22 个由 fallback 写入，4 个达到阈值。该描述遗漏主要人物，还把画面描述为分布着多只手套和球棒。",
        "- **Q6** 机制证据支持阈值改变局部候选的保留和提交形态，但当前未将动态配额与更多 NFE 分开。两长度约八成 Forward 仍走 fallback。L256 虽未检出正式 R1/R2/R3，8 张图仍有明显语义复述。例如 COCO 22861 在两个段落重写同一份披萨、托盘和盘中披萨。COCO 75051 的 L128 正确保留闭合马桶盖，L256 却将其写成打开。语言流畅度与事实正确性不能互代。",
        "- **Q7** 当前状态加历史记录能定位一部分已提交组件。COCO 75051 的既定见证在 F33 写入时 p=.5324，F34 才被当前完整虚拟结构定位。历史低置信既不是必要条件，也未验证为有效的撤销选择规则。",
        "- **Q8** 目前不支持低成本主动 Remasking。候选定位、原生预算内可执行性与修订质量是三个独立条件。没有进行因果干预、阈值敏感性或后续方法分支。若讨论后续研究，应先解决实际 NFE 对照和多图可执行性。",
        "",
        "[全部明细和运行指纹](pr2_manifest.json)",
    ]
    (HERE/"pr2_report.md").write_text("\n".join(lines)+"\n")


def manifest():
    _, paths, failures=setup_paths()
    source_files=[SOURCE/f for f in ("PR0/plan.json","PR0/seal.json","PR0/pr0_prediction_entropy.csv",
        "PR0/pr0_cost_report.csv","PR1/states.json.gz","PR1/hidden_receipt.json","PR1/pr1_state_validation.json",
        "PR1/pr1_actionable_remask_opportunities.csv","L0/l0_visual_fact_inventory.jsonl","L0/l0_semantic_capacity.csv",
        "E8/e8_length_generation.jsonl")]
    delivery_files=sorted(p for p in HERE.glob("pr2_*") if p.is_file() and p.name!="pr2_manifest.json")
    frozen=[HERE/f for f in ("threshold_plan.json","threshold_plan.sha256","frozen_visual_facts.json","frozen_visual_facts.sha256",
        "threshold_worker.py","dispatch.py","prepare.py","virtual.py","analyze.py","quality.py","matched.py","summarize.py","report.py",
        "quality_notes.tsv","reused_language.tsv")]
    evidence_files=sorted(p for p in (HERE/"gpu_evidence").rglob("*") if p.is_file())
    files=lambda ls: {str(p.relative_to(SOURCE)):digest(p) for p in ls}
    full=read(HERE/"pr2_summary.json")
    record=dict(status="COMPLETE",treatment="no-cache pure threshold tau=0.90",images=8,
        completed_fixed_paths=sum(p["policy"]=="fixed" for p in paths.values()),
        completed_threshold_paths=sum(p["policy"]=="threshold" for p in paths.values()),
        total_threshold_forward=full["threshold_forward"], new_diagnostic_forward=0, cpu_forward=0,
        weight_profile=read(HERE/"gpu_evidence/weight_verification.json")["revisions"],
        gpu_admissions=[read(HERE/f"gpu_evidence/admission_L{L}.json")["state"]["index"] for L in (128,256)],
        planned_gpu_host="server22938",prior_archive_host="server22986",new_thresholds=[0.90],
        PR0_D="NOT_RUN",PR1_causal="NOT_RUN",E15="NOT_RUN",new_remasking="NOT_RUN",sensitivity_080_095="NOT_RUN",
        failures=failures, source_sha256=files(source_files), frozen_sha256=files(frozen),
        evidence_sha256=files(evidence_files), deliverable_sha256=files(delivery_files))
    (HERE/"pr2_manifest.json").write_text(json.dumps(record,ensure_ascii=False,indent=2)+"\n")


if __name__=="__main__":
    report()
