"""Update the public readout from the currently synchronized, accepted shard files."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import mean

HERE=Path(__file__).resolve().parent

def table(name):
    p=HERE/name
    if not p.exists():
        return []
    with p.open(newline="") as f:
        return list(csv.DictReader(f))

def atomic_text(path, text):
    tmp=path.with_name("."+path.name)
    tmp.write_text(text)
    tmp.replace(path)

def main():
    state=json.loads((HERE/"observed_coverage.json").read_text())
    complete=state["accepted_states"]==state["planned_states"]
    pairs=table("paired_support.csv")
    events={r["event"]:r for r in table("event_stage_audit.csv")}
    pairs_by_image=defaultdict(list)
    for r in pairs:
        pairs_by_image[r["image"]].append(float(r["p_delta"]))
    p_ref=mean(mean(x) for x in pairs_by_image.values()) if pairs_by_image else None
    markers={
        "early_virtual_to_first_write":"首次在线 Virtual → 首次写入",
        "writable_virtual_to_first_write":"首次在线可写 → 首次写入",
        "same_frame_repeat_minus_control_at_virtual":"首次 Virtual，目标减同轮普通位置",
        "same_frame_repeat_minus_control_at_first_write":"首写轮，目标减同轮普通位置"}
    signal=("visual_mass","text_mass","reference_mass","local_overlap_ref","hidden_cos_ref")
    pack=defaultdict(list)
    ns=defaultdict(set)
    for r in table("paired_stage_heads.csv"):
        if r["mean"]=="MISSING":
            continue
        key=r["comparison"],r["signal"]
        pack[key].append(float(r["mean"]))
        ns[r["comparison"]].add(int(r["images"]))
    if complete:
        banner="**已完成冻结状态的全量原生读出。**"
    elif (HERE/"evidence/observed/finished.json").exists():
        banner="**执行已结束，存在未通过验收或缺测的状态。**"
    else:
        banner="**全量读出尚在执行。当前数字只涵盖已完成并同步的图。**"
    rate=state["accepted_states"]/state["planned_states"]
    out=["# EXP34-B · 实测更新",banner,
         "| 计量 | 最新同步 |","|---|---:|",
         f"| 旁路原生状态 | {state['accepted_states']:,}/{state['planned_states']:,}（{rate:.1%}） |",
         f"| 已验收图（含词面消失专用图） | {state['accepted_images']}/{state['planned_images']} |",
         f"| R3 阳性图 | {state['accepted_r3_images']}/80 |",
         f"| R3 终态副本 | {state['accepted_r3_events']}/408 |",
         f"| 严格首写前可见事件 | {state['accepted_previsible_events']}/234 |",
         f"| 严格首写前可写事件 | {state['accepted_prewritable_events']}/152 |",
         f"| 同步通过的探针所在图最高实际保留显存 MiB | {state['peak_reserved_mib'] if state['peak_reserved_mib'] else '待测'} |",
         f"| 同步通过的整图旁路读取及记录耗时，秒 | {state['cumulative_measured_readout_s']:.1f} |",
         f"| 已登记局部阻塞图 | {len(state['blocked'])} |",""]
    smoke=HERE/"evidence/smoke"
    smoke_records=[json.loads(p.read_text()) for p in smoke.glob("[0-9]*.json")]
    if smoke_records:
        out.append(f"烟测独立核算 {sum(x['physical_nfe'] for x in smoke_records)} 次语言模型 Forward。主表只计已验收整图，未计正在执行的图。")
    if pairs:
        out.extend(["",f"首次在线出现到首次写入之间，{len(pairs)} 个同坐标事件来自 {len(pairs_by_image)} 图。图级等权的目标平均置信度变化为 **{p_ref:+.3f}**。",
            "", "| 配对 | 图数范围 | Δ 视觉 Mass | Δ 文本 Mass | Δ 参考句 Mass | Δ 视觉空间重合 | Δ Hidden cosine |",
            "|---|---:|---:|---:|---:|---:|---:|"])
        for compare,label in markers.items():
            if not ns[compare]:
                continue
            support=f"{min(ns[compare])}–{max(ns[compare])}" if len(ns[compare])>1 else str(next(iter(ns[compare])))
            vals=[f"{mean(pack[compare,k]):+.4f}" if pack[compare,k] else "缺测" for k in signal]
            out.append("| "+" | ".join([label,support,*vals])+" |")
        out+=["","首写前配对要求两个时间点的目标 MASK 坐标完全相同。统计采用图级等权，同图内多个事件只贡献同一图的权重。层与 Head 平均会掩盖方向差异，保留全矩阵。普通位置在同一帧匹配 MASK、写入权限和置信度，语义资格以历史审阅状态标注。"]
        interval=[r for r in table("paired_stage_intervals.csv")
                  if r["comparison"]=="writable_virtual_to_first_write"
                  and r["metric"] in ("visual_mass","text_mass","reference_mass")]
        if interval:
            out.extend(["", "首写前可写配对的跨图方向及图级 bootstrap 描述区间。",
                        "", "| 指标 | 图 | 正向图 | 负向图 | 平均差 | 95% 区间 |",
                        "|---|---:|---:|---:|---:|---:|"])
            for r in interval:
                bounds=tuple(r[k] for k in ("lo","hi"))
                ci=f"[{float(bounds[0]):+.4f}, {float(bounds[1]):+.4f}]" if "MISSING" not in bounds else "缺测"
                out.append(f"| {r['metric']} | {r['images']} | {r['positive']} | {r['negative']} | {float(r['mean']):+.4f} | {ci} |")
            out.extend(["","同时检视参考句和整体文本 Mass。两者的变化方向可以不同。区间为描述性图级不确定性，未校正多层多 Head 比较。"])
    probes=table("counterfactual_summary.csv")
    prefill_count=0
    probe_raw=HERE/"evidence/probe_results/probes.jsonl"
    if probe_raw.exists():
        prefill_count=sum(json.loads(l)["kind"]=="prefill" for l in probe_raw.read_text().splitlines())
    if probes:
        out.extend(["",f"已同步 **{len(probes)}/22** 个真实语言模型探针及 **{prefill_count}/7** 次预填充。",
                    "", "| 图 | 轮 | 对照 | Δ 旧 ID 概率，目标减匹配对照 | Δ JS |",
                    "|---|---:|---|---:|---:|"])
        grouped=defaultdict(dict)
        for r in probes:
            grouped[r["image"],r["step"]][r["arm"]]=r
        for (i,t),arms in sorted(grouped.items()):
            for a,b,lab in (("reference_mask","ordinary_mask","参考文本"),
                            ("target_region_mask","other_region_mask","目标视觉区域")):
                if a in arms and b in arms:
                    out.append(f"| {i} | {t} | {lab} | {float(arms[a]['p_old'])-float(arms[b]['p_old']):+.4f} | {float(arms[a]['js'])-float(arms[b]['js']):+.4f} |")
        out.append("[逐臂成本和预测结果](counterfactual_summary.csv)")
    else:
        out.append("\n新冻结遮蔽探针尚未同步到已验收结果。旧 EXP26 的配对诊断可以离线复核，两个原有靶区遮蔽均比同面积非目标遮蔽降低旧候选概率。")
    links=[]
    for file,label in (("attention_stage_curves.png","阶段曲线"),("layer_head_deltas.png","层与 Head"),("visual_regions.html","区域图"),
                       ("head_confidence_association.png","置信度与 Head 关联热图"),
                       ("observed_trajectory.csv","逐轮汇总"),("observed_cost.csv","开销"),("within_image_confidence_association.csv","图内置信度关联"),
                       ("within_image_head_association.csv.gz","逐 Head 图内关联"),("paired_stage_intervals.csv","图级配对区间")):
        if (HERE/file).exists():
            links.append(f"[{label}]({file})")
    if links:
        out.append("\n"+" · ".join(links))
    atomic_text(HERE/"LATEST.md","\n\n".join([*out[:2],"\n".join(out[2:])])+"\n")

if __name__=="__main__":
    main()
