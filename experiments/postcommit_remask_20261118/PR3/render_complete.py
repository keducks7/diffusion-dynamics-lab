"""Render final PR3 results and seal their evidence."""
import json
from statistics import mean
from freeze import ROOT, read, rows, digest

REQUIRED=("commitment_granularity.csv","nfe_matched_comparison.csv","frozen_revision_states.jsonl",
          "budget_validation.csv","remasking_results.csv","revision_token_trajectory.csv",
          "semantic_quality_review.html","cost_report.csv","report.md","validation.json")


def yn(x):
    return "是" if x else "否"


def positive(group,k):
    yes=sum(r[k+"_positive"]=="True" for r in group)
    denom=sum(r[k+"_positive"] in ("True","False") for r in group)
    return f"{yes}/{denom}"


def line(*cells):
    return "| "+" | ".join(map(str,cells))+" |"


def main():
    plan=read(ROOT/"plan.json")
    summary=read(ROOT/"summary.json")
    proof=read(ROOT/"pr3_validation.json")
    state=read(ROOT/"gpu_evidence/dispatch_state.json")
    assert (summary["A_complete"],summary["B_complete"],summary["new_quality_rows"])==(16,28,44)
    assert proof["status"]=="PASS" and state["status"]=="COMPLETE"
    ac=list(rows(ROOT/"pr3_commitment_granularity.csv"))
    aa=list(rows(ROOT/"pr3_nfe_matched_comparison.csv"))
    bc={(r["case_id"],r["arm"]):r for r in rows(ROOT/"pr3_remasking_results.csv")}
    lines=[
        "# PR3 · 提交粒度与选择性早期 Remasking","",
        "**实测完成。** A1 Top1 在 8/8 个图像×长度配对中复现纯阈值的最终 Token IDs。A2 在 8/8 配对达到相同实际 NFE，只有 1/8 最终 IDs 相同。B2/B3 撤销的 12 个目标 Token 均在下一轮恢复旧 ID。B3 的 5/6 个状态与 Veto-only 终点完全相同，余下一例出现更多整句重复。当前方案未通过保质 Gate。","",
        "## A · 保守提交与预算对照","",
        "四图为 COCO 22861（局部重复）、102478（周期和短语风险）、75051（整句见证）、36051（普通描述）。原生 LLaDA-V，B=L、温度 0、双向全窗、无历史 KV 复用，沿用 EOT 与停止规则。A1 用 S=L 实现每轮一次提交。A2 的原生固定 Steps 取同图同长度的历史阈值实际 NFE，依赖离线已知成本。16/16 的 F1 完整 logits 哈希与各自 PR2 阈值归档一致，正文无残留 MASK。两条新路径的实际逐轮提交计划没有重合。","",
        "| L | 路径 | 图 | 平均 NFE | R1 | R2 | R3 | 平均正确事实 | 平均错误 | 平均无法核实 | 明显语义复述 | 语言流畅 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for L in (128,256):
        for arm in ("PR2_T90","A1","A2"):
            group=[r for r in ac if r["L"]==str(L) and r["arm"]==arm and r["quality_status"]]
            assert len(group)==4
            nfe=mean(int(r["actual_nfe"] if arm=="PR2_T90" else r["nfe"]) for r in group)
            stats=[mean(float(r[k]) for r in group) for k in
                   ("independent_correct_facts","false_unique_facts","unverifiable_unique_facts")]
            lines.append(line(L,arm,4,f"{nfe:.2f}",*(positive(group,k) for k in ("R1","R2","R3")),
                  *(f"{x:.2f}" for x in stats),sum(r["semantic_redundancy"]=="MATERIAL" for r in group),
                  sum(r["language_quality"]=="FLUENT" for r in group)))
    lines+=["",
        "| COCO | L | 阈值实际 NFE | A1 实际 NFE | A2 实际 NFE | A1 最终 IDs 等于阈值 | A2 最终 IDs 等于阈值 |",
        "| --- | ---: | ---: | ---: | ---: | --- | --- |"]
    for r,t in zip(aa[::2],aa[1::2]):
        assert (r["image_id"],r["L"],r["arm"],t["arm"])==(t["image_id"],t["L"],"A1","A2")
        lines.append(line(r["image_id"],r["L"],r["reference_nfe"],r["nfe"],t["nfe"],
                yn(r["same_returned_ids_as_threshold"]=="True"),yn(t["same_returned_ids_as_threshold"]=="True")))
    lines+=["",
        "阈值归档的单次提交轮在本面板 L128 为 452/477，L256 为 873/933。A1 的词面、语义和图像事实与阈值输出一致。阈值门槛对这些终点并非必要。A1 比阈值多用 2–35 轮，阈值在本面板减少部分 Forward，并保持同一输出。","",
        "A2 的实际 NFE 与阈值完全匹配。固定配额把每轮两次写入集中在前段，其余轮次一次。L256 的 COCO 75051 和 36051 在 A2 出现“bathroom bathroom”和“white white”，阈值和 A1 无此现象。这支持写入时点和批量分布会影响结果。A2 也有个别事实优势，例如 75051 在 A2 正确说马桶盖闭合，A1/阈值的 L256 输出却说打开。四图不足以估计普遍优势。L256 的 A1 和阈值四图均仍有明显语义复述。","",
        "[全部复用基线与新路径](pr3_commitment_granularity.csv) · [同图同预算对照](pr3_nfe_matched_comparison.csv) · [归档单写入轮](pr3_archived_granularity_audit.csv)","",
        "## B · 选择性 Early T2M","",
        "六个冻结状态来自五图。四个状态有合法同 K B4，两个预先标记 NOT_RUN。共享触发 Forward 的完整 Virtual 预测均与归档一致。六个 B0 的原生续推、提交位置和最终 IDs 均精确复现。B1 对原有合法 MASK 做 Veto，B2 在当轮提交之后撤销目标组件，B3 加入 Veto，B4 使用相同 Veto 和普通组件。所有撤销臂均为 K=1，仅在下一轮多安排一次自然写入。28/28 实测分支保持原生实际 NFE 和 EOT 位置，正文无残留 MASK。新增 MASK 的预测来自下一次真实 Forward。","",
        "| 状态 | COCO | 触发 F | 原生 NFE | 首写 p | 首写熵 nat | B2 首个旧 ID 概率 | B3 首个旧 ID 概率 | B3 等于 B1 最终 IDs | B3 等于 B4 最终 IDs |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |"]
    for c in plan["B"]:
        i=c["case_id"]
        h=c["history"][0]
        p2=next(iter(json.loads(bc[i,"B2"]["restoration"]).values()))["old_p"]
        p3=next(iter(json.loads(bc[i,"B3"]["restoration"]).values()))["old_p"]
        v=proof["B_detail"][i]
        lines.append(line(i,c["image_id"],c["F"],c["actual_nfe"],f"{h['p']:.4f}",f"{h['entropy']:.4f}",f"{p2:.4f}",f"{p3:.4f}",
                   yn(v["B3_equals_B1"]),"NOT_RUN" if v["B3_equals_B4"] is None else yn(v["B3_equals_B4"])))
    lines+=["",
        "| 状态 | B0 目标终点 | B3 目标终点 | B0 / B1 / B3 / B4 整句事件数 | 质审 |",
        "| --- | --- | --- | --- | --- |"]
    notes={
        "B01":"F38 的整句和原生全文逐 Token 相同，错误的水槽描述仍在。",
        "B02":"周期事件减少，后文仍是 outcome 循环，B3 与 Veto 同终点。",
        "B03":"整句配对减少，Veto 已达到相同结果，全文仍有大量无主语定位模板。",
        "B04":"所有实测臂的最终 IDs 相同，短语和语义复述均保留。",
        "B05":"仅改披萨描述结尾评价，原事实错误和语义复述保留。",
        "B06":"B3 比 Veto 多两对整句重复，未保住闭盖事实。B2 严格回环失败。"}
    for c in plan["B"]:
        i=c["case_id"]
        b0,b1,b3,b4=(bc[i,arm] for arm in ("B0","B1","B3","B4"))
        r3=" / ".join(x["R3_events"] if x["status"]=="COMPLETE" else "NOT_RUN" for x in (b0,b1,b3,b4))
        lines.append(line(i,"有" if b0["original_target_appears"]=="True" else "未形成",
                          "仍在" if b3["target_remains"]=="True" else "未检出",r3,notes[i]))
    lines+=["",
        "B2/B3 中 12/12 目标位置在 F+1 以旧 ID 为 Top-1，并在该轮实际写回。首次旧 ID 概率为 .7125–.9999。COCO 75051 的位置 156 在 F33 首写 p=.5324，F34 撤销后，两个撤销臂在 F35 重预测旧 ID 的概率分别为 .9994 和 .9971。首写 p=.1701–.9210、熵 .5112–5.1565 nat 的不同状态均发生恢复。B4 的四个普通撤销位置中有三个恢复。普通匹配有明示误差，单个未恢复位置只提供个案证据。","",
        "B03 的整句配对由 5 降到 1，B1、B3、B4 最终 IDs 一致，整体仍为严重语言退化。B02 的 R2 对数在 B1/B2/B3 同为 268，低于原生 526，仍未恢复正文质量。B06 的 B3 把 B1 的整句数从 1 增至 3，重复迁移伴随视觉事实损失。三个虚拟目标在 B0 终点未成为同一目标，因此不计为可修复阳性。回环失效的 B06/B2 单列为无法核实。","",
        "[冻结状态](pr3_frozen_revision_states.jsonl) · [预算与普通匹配](pr3_budget_validation.csv) · [分支实测](pr3_remasking_results.csv) · [逐 Token 轨迹](pr3_revision_token_trajectory.csv)","",
        "## C · 质量、开销与 Gate","",
        "44 条新实测输出已完成图文核查。仅在同图、Token IDs 和正文均相同的情况下复用核查。其他输出由助手对照真图和冻结事实定性审阅。语言、独立正确事实、事实错误和无法核实描述分列。词面事件、功能词复现和语义复述保留各自口径。","",
        "| 阶段 | 新增完整 Forward | 范围 |","| --- | ---: | --- |",
        line("A1/A2",proof["A_new_forwards"],"16 条完整路径，F1 验收复用同一次真实 Forward"),
        line("B0–B4",proof["B_new_forwards"],"28 条后缀，已包含六次共享触发 Forward"),
        line("合计",proof["all_new_forwards"],"server22938 卡 3 跑 L128，卡 0 跑 L256"),"",
        "领取时两卡均有 40,471 MiB 可用且无计算进程，未触发保护。峰值保留显存为 24,954 MiB。耗时包含采集开销，B 分支耗时与共享触发时间分列。","",
        "| 研究问题 | 结论 |","| --- | --- |",
        "| 保守粒度能解释多少改善 | A1 复现 8/8 阈值终点，以更多 Forward 和更细粒度达到同一输出。A2 同 NFE 仅 1/8 复现，且 L256 两图出现额外 R1。安排时序值得区分。 |",
        "| Virtual 能否定位值得撤销的历史提交 | 六个状态通过当前 Virtual 几何复演，支持定位。尚无证据说明撤销有保质收益。 |",
        "| Early T2M 能否超越 Veto | 本面板未观察到。五个 B3 与 B1 同终点，余下一例出现额外整句重复。 |",
        "| 能否按历史置信度或熵选位 | 未观察到可区分的成功组。低置信度、高熵首写的 Token 在后续也可高概率回填。 |",
        "| 无效的原因 | 主要实测现象为旧 ID 下一轮恢复，同时存在原生终点未形成的虚拟目标，以及文本变化后重复迁移或事实丢失。相同预算均可实际完成，预算耗尽未出现。 |","",
        "**Gate 未通过。** 当前冻结的 K=1 方案没有展示相对 Veto-only 和同 K 普通撤销的保质收益。按停止条件结束这条选择性回退方案，保留 PR2 原 Gate。PR3-D 未启动。","",
        "[图文与全文](pr3_semantic_quality_review.html) · [实际开销](pr3_cost_report.csv) · [独立验收](pr3_validation.json) · [文件清单](pr3_manifest.json)",""]
    (ROOT/"pr3_report.md").write_text("\n".join(lines))
    assets=[p for p in (ROOT/"gpu_evidence").rglob("*") if p.is_file()]
    artifacts=[ROOT/f"pr3_{name}" for name in REQUIRED]
    auxiliary=[ROOT/"pr3_archived_granularity_audit.csv",ROOT/"quality_notes.tsv"]
    hashes=lambda files:{str(p.relative_to(ROOT)):digest(p) for p in sorted(files)}
    record=dict(status="COMPLETE",experiment="PR3",PR2_gate_changed=False,PR3_D="NOT_RUN",
        intervention_gate="NOT_SUPPORTED_IN_FROZEN_PANEL",gpu_host="server22938",shard_assignments={"L128":3,"L256":0},
        retained_B4_not_run=["B01","B05"],full_model_forwards=proof["all_new_forwards"],
        quality_review="assistant_image_grounded_nonblind_with_exact_reuse",frozen_panel_sha256=digest(ROOT/"plan.json"),
        frozen_inputs=plan["SHA"],measures=summary,delivery_sha256=hashes(artifacts+auxiliary),evidence_sha256=hashes(assets))
    (ROOT/"pr3_manifest.json").write_text(json.dumps(record,ensure_ascii=False,indent=2)+"\n")


if __name__=="__main__":
    main()
