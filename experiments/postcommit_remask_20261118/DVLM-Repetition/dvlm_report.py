"""Observed subgroup summaries, paired image-level intervals and report skeleton."""
from collections import Counter, defaultdict
import random
from statistics import mean,median

from records import MATRIX, rows, read, table


def mean_value(items):
    v=[x for x in items if x is not None]
    return mean(v) if v else None


def interval(deltas, seed=20261209):
    if not deltas:return None,None
    rng=random.Random(seed)
    samples=sorted(mean(rng.choices(deltas,k=len(deltas))) for _ in range(2000))
    return samples[50],samples[1949]


def paired(records):
    by={(r["image_id"],r["config"]):r for r in records}
    result=[]
    for left,right in (("full_top1","block32_top1"),
                       ("block32_top1","block32_threshold_090"),("full_top1","full_fixed_s128")):
        for key in ("R1","R2","R3","semantic_positive","pure_semantic","unique_supported","false_facts","semantic_ratio",
                    "effective_tokens","actual_nfe","latency"):
            shared=sorted({i for i,c in by if c==left}&{i for i,c in by if c==right})
            clean=[(by[i,left],by[i,right]) for i in shared if by[i,left].get(key) is not None and by[i,right].get(key) is not None]
            if key in ("semantic_positive","pure_semantic","unique_supported","false_facts","semantic_ratio"):
                clean=[(a,b) for a,b in clean if a.get("reviewer_type")==b.get("reviewer_type")]
            deltas=[b[key]-a[key] for a,b in clean]
            lo,hi=interval(deltas)
            states=Counter(f"{a[key]}->{b[key]}" for a,b in clean if isinstance(a[key],bool))
            result.append(dict(order=f"{left}->{right}",metric=key,observed_pairs=len(clean),missing=len(shared)-len(clean),
                 mean_right_minus_left=mean_value(deltas),ci95_lo=lo,ci95_hi=hi,transitions=dict(states),
                 same_host_pairs=sum(bool(a.get("runtime") and b.get("runtime") and
                                  a["runtime"].get("host")==b["runtime"].get("host")) for a,b in clean)))
        for i in sorted({i for i,c in by if c==left}&{i for i,c in by if c==right}):
            a,b=by[i,left],by[i,right]
            ah,bh=a.get("shared_fact_inventory_sha256"),b.get("shared_fact_inventory_sha256")
            canonical=bool(ah and ah==bh and a["reviewer_type"]==b["reviewer_type"])
            result.append(dict(order=f"{left}->{right}",metric="SHARED_FACT_RETENTION",image_id=i,
                  alignment="MATCHING_REVIEWED_INVENTORY" if canonical else "MISSING",
                  kept=sorted(set(a["supported_fact_ids"])&set(b["supported_fact_ids"])) if canonical else None,
                  lost=sorted(set(a["supported_fact_ids"])-set(b["supported_fact_ids"])) if canonical else None,
                  gained=sorted(set(b["supported_fact_ids"])-set(a["supported_fact_ids"])) if canonical else None))
    return result


def summarize_mechanisms(out):
    events=defaultdict(set)
    for r in rows(out/"event_details.jsonl"):
        events[r["group"]].add((r["image_id"],r["event_id"]))
    accum=defaultdict(list)
    for r in rows(out/"uncertainty_rows.jsonl"):
        accum[r["group"], r["query_state"], r["delta"], r["anchor"]].append(r)
    prediction=[]
    for (grp,state,delta,anchor),obs in sorted(accum.items()):
        measured=[x for x in obs if x["entropy"] is not None]
        positions={(x["image_id"],x["forward"],x["query"]):x for x in measured}
        by=defaultdict(list)
        for x in positions.values():by[x["image_id"]].append(x)
        pred=dict(group=grp,state=state,delta=delta,anchor=anchor,images=len(by),total_rows=len(obs),
                  tokens=len(positions),events=len(events[grp]),missing_observations=len(obs)-len(measured))
        for k in ("entropy","p_max","margin_probability","margin_logit","stable_2","stable_4","stable_8","temporal_js"):
            pred[k]=mean_value(mean_value(v[k] for v in xs) for xs in by.values())
            vals=[x[k] for x in positions.values() if x[k] is not None]
            pred[k+"_median"]=median(vals) if vals else None
        prediction.append(pred)
    table(out/"exp3_group_summary.csv",prediction)
    visual=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    visual_meta=defaultdict(set)
    for r in rows(out/"attention_rows.jsonl"):
        a=r["features"]
        key=(r["group"],r["query_state"],r["delta"],r["anchor"],a["layer"])
        visual_meta[key].add((r["image_id"],r["event_id"],r["forward"],r["query"]))
        group=visual[key][r["image_id"]]
        for k in ("mass","visual_entropy","top01","top05","top10","effective_visual_tokens","drift"):
            val=mean_value(a[k])
            if val is not None:group[k].append(val)
        if a["reference_annotation"] and a["region_count"]["reference"]:
            group["reference_mass"].append(mean_value(a["region_mass"]["reference"]))
    vals=[]
    for (grp,state,delta,anchor,layer), per_image in sorted(visual.items()):
        vals.append(dict(group=grp,state=state,delta=delta,anchor=anchor,layer=layer,images=len(per_image),
          events=len(events[grp]),observations=len(visual_meta[grp,state,delta,anchor,layer]),
          **{k:mean_value(mean_value(t[k]) for t in per_image.values()) for k in
             ("mass","visual_entropy","top01","top05","top10","effective_visual_tokens","drift","reference_mass")}))
    table(out/"exp2_group_summary.csv",vals)
    c=defaultdict(list)
    for r in rows(out/"confidence_at_commit.jsonl"):
        c[r["commit_mode"],r["bin"],r["word_role"]].append(r)
    table(out/"exp3_confidence_bins.csv",[dict(commit_mode=mode,bin=b,role=role,tokens=len(rs),
         images=len({x["image_id"] for x in rs}),mean_confidence=mean_value(x["confidence"] for x in rs),
         **{kind:sum(x[kind] for x in rs) for kind in ("R1","R1_FUNCTION","R2","R3","SEMANTIC")})
           for (mode,b,role),rs in c.items()])
    effects=defaultdict(lambda:defaultdict(list))
    for row in rows(out/"matched_rows.jsonl"):
        for k in row["risk_features"]:
            a,b=row["risk_features"][k],row["control_features"][k]
            if a is not None and b is not None:
                effects[row["group"],row["query_state"],row["delta"],k][row["image_id"]].append(a-b)
        a,b=row["risk_entropy"],row["control_entropy"]
        if a is not None and b is not None:
            effects[row["group"],row["query_state"],row["delta"],"entropy"][row["image_id"]].append(a-b)
    results=[]
    for (grp,state,d,key),by_img in effects.items():
        values=[mean(v) for v in by_img.values()]
        lo,hi=interval(values)
        results.append(dict(group=grp,state=state,delta=d,metric=key,independent_images=len(values),
                     matched_rows=sum(map(len,by_img.values())),risk_minus_control=mean(values),ci95_lo=lo,ci95_hi=hi))
    table(out/"matched_effects.csv",results)


def final_report(root,status):
    p=root/"final_report.md"
    lines=["# dVLM 重复机制 · 数据汇报","","## 1. 进度","",
           "| 组 | 正式完成 | 语义已审阅 |","| --- | ---: | ---: |"]
    for cfg,s in status.items():
        lines.append(f'| {cfg} | {s["complete_paths"]}/{s["expected"]} | {s["review"]} |')
    lines+=["","## 2. EXP1 阈值与提交对照","",
           "| 独立配置 | 内容 R1 | 内容 R2 | 正式 R3 | 语义 SRR | 纯语义 | 独立事实均值 | 错误事实均值 | 有效长度 | 实际 NFE | TPF | Fallback Token | 延迟秒 |",
           "| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    show=lambda x: "MISSING" if x is None else f"{x:.4g}"
    for cfg in status:
        m=read(root/cfg/"group_summary.json")
        counts=" | ".join(f'{a["positive"]}/{a["denominator"]}' if a["denominator"] else "MISSING"
                           for a in m["metrics"].values())
        remainder=" | ".join(show(m[k]) for k in ("unique_supported","false_facts","effective_tokens","actual_nfe",
                             "content_tokens_per_forward","fallback_token_ratio","latency"))
        lines.append(f"| {cfg} | {counts} | {remainder} |")
    lines+=["","[同图配对与图像级 bootstrap](paired_config_differences.csv)。各组分别保存原始分母，时长包含观察器，硬件来源见逐路径成本。"]
    for no,label,file in [(3,"EXP2 视觉分布","exp2_group_summary.csv"),(4,"EXP3 预测不确定性","exp3_group_summary.csv")]:
        lines.extend(["",f"## {no}. {label}",""])
        for cfg in status:
            lines.append(f"- [{cfg}]({cfg}/{file})")
        lines.append("同图控制、逐 Head 观察、匹配误差及缺测见各组完整表。候选首现、写入前及提交后使用不同状态口径。")
    lines+=["","## 5. 联合检测","",
            "由 detect.py 对每组分别做图像划分；正式报告取组内指标、匹配覆盖和已审阅样本。",
            "","## 6. Research Questions 与 Gate","",
            "| Gate | 状态 |","| --- | --- |",
            *[f"| {label} | BLOCKED · 待实际运行、完成审阅与人工判定 |" for label in "ABCDEF"],
            "","## 7. 后续计划","","使用实测证据填写 Gate。边界控制、修复方法和新增 GPU 反事实需独立确认。"]
    p.write_text("\n".join(lines)+"\n",encoding="utf-8")
