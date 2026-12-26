"""Evaluate actual C/D/E trace endpoints and compare them with sealed A/B."""
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
from html import escape
import json
import math
from pathlib import Path
import random
from statistics import mean, median
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"EXP35"))
import summarize as prior


def read_table(path):
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def jsonlines(path):
    with gzip.open(path,"rt") as f:
        return list(map(json.loads,f))


def write_csv(name,rows,fields=None):
    path=HERE/name
    tmp=path.with_name("."+path.name)
    opener=gzip.open if path.suffix==".gz" else open
    fields=fields or list(dict.fromkeys(k for r in rows for k in r))
    with opener(tmp,"wt",newline="") as f:
        w=csv.DictWriter(f,fields)
        w.writeheader()
        for r in rows:
            w.writerow({k:("MISSING" if v is None else json.dumps(v,ensure_ascii=False,separators=(",",":"))
                            if isinstance(v,(list,dict,tuple)) else v) for k,v in r.items()})
    tmp.replace(path)


def avg(xs):
    a=[v for v in xs if v is not None]
    return mean(a) if a else None


def image_macro(rows,k):
    samples=defaultdict(list)
    for r in rows:
        if r[k] is not None:
            samples[r["image_id"]].append(r[k])
    return avg(mean(v) for v in samples.values()),len(samples)


def map_p(row):
    d={}
    for x in row["predictions"]:
        if "top1" in x:
            d[x["position"]]=x
        else:
            d[x["position"]]=dict(position=x["position"],old_id=x["old_id"],old_p=x["old_p"],
                                  top1=x["top5"][0],top1_p=x["top5_p"][0],old_rank=x["old_rank"])
    return d


def state_pair(a,b,scope):
    la,lb=map_p(a),map_p(b)
    both=[j for j in scope if j in la and j in lb]
    good=[j for j in both if la[j]["old_p"] is not None and lb[j]["old_p"] is not None]
    baseline_writes=dict(b["writes"])
    actual=dict(a["writes"])
    return dict(same_input=(a["state_sha"],a["block"])==(b["state_sha"],b["block"]),
                paired_positions=len(good),top1_positions=len(both),
                compare_old_p_delta=avg(la[j]["old_p"]-lb[j]["old_p"] for j in good),
                compare_top1_flips=sum(la[j]["top1"]!=lb[j]["top1"] for j in both),
                compare_alt_writes=sum(j in actual and actual[j]!=lb[j]["top1"] for j in both),
                compare_whole_writes_changed=actual!=baseline_writes)


def trajectory(c,r,a,b,d,e):
    trace=r["trace"]
    arms={"A":a,"B":b,"D":d,"E":e}
    index={k:{q["step"]:q for q in v["trace"]} for k,v in arms.items()}
    aligned,pairs=[],[]
    before=[]
    b_first_diff=None
    for j,q in enumerate(trace,1):
        watch=q["guided_queries"]
        data=map_p(q)
        own=[data[k] for k in watch]
        aligned.append(dict(case=r["case"],image_id=r["image_id"],arm=r["arm"],phase=q["phase"],
                            offset=j,forward=q["step"],block=q["block"],state_sha=q["state_sha"],
                            guided_positions=len(watch),masked_positions=len(q["target_masks_before"]),
                            scope_old_p=avg(x["old_p"] for x in own),scope_p_measured=sum(x["old_p"] is not None for x in own),
                            scope_top1_p=avg(x["top1_p"] for x in own),
                            scope_old_top1=sum(x["top1"]==x["old_id"] for x in own),
                            guided_writes=sum(x in watch for x,_ in q["writes"]),
                            target_writes=len(q["target_writes"]),all_writes=len(q["writes"]),
                            guided_alternatives=len(q["guided_alternative_writes"]),
                            fallback=q["fallback"],source=q["source"],attention=q.get("attention")))
        peer=index["B"].get(q["step"])
        if b_first_diff is None and (not peer or (q["state_sha"],q["block"])!=(peer["state_sha"],peer["block"])):
            b_first_diff=j
        if watch:
            comparators=("A","B") if r["arm"]=="C" else ("E",) if r["arm"]=="D" else ()
            for k in comparators:
                z=index[k].get(q["step"])
                if z:
                    pair=state_pair(q,z,watch)
                    pairs.append(dict(case=c["case_id"],image_id=c["image_id"],arm=r["arm"],against=k,
                                     offset=j,forward=q["step"],guided_positions=len(watch),**pair))
                    if k=="B":
                        before.append(pair)
    assert len(aligned)==r["logical_total_nfe"]-r["trigger"]
    return aligned,pairs,b_first_diff,any(x["same_input"] and x["compare_alt_writes"] for x in before)


def paired_summary(pairs):
    groups=defaultdict(list)
    for r in pairs:
        groups[r["arm"],r["against"],r["offset"],r["same_input"]].append(r)
    out=[]
    for (arm,against,t,same),rows in sorted(groups.items()):
        d,n=image_macro(rows,"compare_old_p_delta")
        out.append(dict(arm=arm,against=against,offset=t,identical_input=same,states=len(rows),
                        images=len({r["image_id"] for r in rows}),p_images=n,
                        p_delta_image_macro=d,matched_positions=sum(r["paired_positions"] for r in rows),
                        states_with_top1_flip=sum(r["compare_top1_flips"]>0 for r in rows),
                        states_with_alt_write=sum(r["compare_alt_writes"]>0 for r in rows)))
    return out


def archived_first_step(baselines):
    """First-step observations collected by EXP35 for the same three score biases."""
    detail=[]
    for witness in jsonlines(HERE/"first_forward_witness.jsonl.gz"):
        case,arm=witness["case"],witness["arm"]
        native=baselines[case]["A"]
        b=native["trace"][0]
        a=dict(b,writes=witness["writes"],predictions=witness["candidates"])
        scope=[x["position"] for x in witness["candidates"]]
        detail.append(dict(case=case,image_id=native["image_id"],arm=arm,forward=b["step"],
                           archive="EXP35_SINGLE_FORWARD",
                           **state_pair(a,b,scope)))
    summary=[]
    for arm in "CDE":
        rows=[x for x in detail if x["arm"]==arm]
        delta,images=image_macro(rows,"compare_old_p_delta")
        summary.append(dict(first_step_of=arm,cases=len(rows),images=images,
                            old_p_delta_image_macro=delta,
                            target_top1_flips=sum(x["compare_top1_flips"] for x in rows),
                            states_with_changed_write_set=sum(x["compare_whole_writes_changed"] for x in rows),
                            target_alt_writes=sum(x["compare_alt_writes"] for x in rows)))
    write_csv("archive_first_step.csv",detail)
    write_csv("archive_first_step_summary.csv",summary)


def endpoint_pairs(by_case):
    rows=[]
    groups=defaultdict(list)
    for case,arms in sorted(by_case.items()):
        for left,right in (("C","B"),("C","A"),("D","E")):
            if not {left,right}<=arms.keys():
                continue
            x,y=arms[left],arms[right]
            complete=x["state"]==y["state"]=="COMPLETE"
            row=dict(case=case,image_id=x["image_id"],left=left,right=right,outcome=x["outcome"],
                     complete_pair=complete,complete_delta=int(x["state"]=="COMPLETE")-int(y["state"]=="COMPLETE"),
                     R3_pair_delta=x["R3_pairs"]-y["R3_pairs"] if complete else None,
                     logical_delta_nfe=x["logical_total_nfe"]-y["logical_total_nfe"],
                     selected_guided_alt_delta=x["guided_alt_writes"]-y["guided_alt_writes"],
                     exact_native_delta=int(x["exact_native_ids"])-int(y["exact_native_ids"]))
            rows.append(row)
            groups[left,right,"all"].append(row)
            groups[left,right,x["outcome"]].append(row)
    out=[]
    rng=random.Random(3602)
    for (a,b,p),g in sorted(groups.items()):
        images=defaultdict(list)
        for r in g:
            if r["R3_pair_delta"] is not None:
                images[r["image_id"]].append(r["R3_pair_delta"])
        mean_per_image=[mean(x) for x in images.values()]
        draws=sorted(mean(rng.choices(mean_per_image,k=len(mean_per_image))) for _ in range(1000)) if len(mean_per_image)>1 else []
        mean_nfe,_=image_macro(g,"logical_delta_nfe")
        out.append(dict(left=a,right=b,population=p,pairs=len(g),complete_pairs=sum(r["complete_pair"] for r in g),
                        images=len({r["image_id"] for r in g}),R3_images=len(images),
                        left_fewer_R3=sum(r["R3_pair_delta"] is not None and r["R3_pair_delta"]<0 for r in g),
                        left_more_R3=sum(r["R3_pair_delta"] is not None and r["R3_pair_delta"]>0 for r in g),
                        left_complete_gain=sum(r["complete_delta"]>0 for r in g),
                        left_complete_loss=sum(r["complete_delta"]<0 for r in g),
                        R3_delta_image_macro=avg(mean_per_image),
                        R3_ci_low=draws[25] if draws else None,R3_ci_high=draws[974] if draws else None,
                        logical_nfe_delta_image_macro=mean_nfe))
    return rows,out


def metrics(branch,native,c,quality,outcome):
    a=prior.lexical(branch["text"],branch["ids"])
    b=prior.lexical(native["text"],native["ids"])
    same=branch["ids"]==native["ids"] and branch["status"]=="COMPLETE"
    valid=branch["status"]=="COMPLETE"
    digest=hashlib.sha256(json.dumps(branch["ids"],separators=(",",":")).encode()).hexdigest()
    alt_id=f'{branch["image_id"]}-{digest}'
    assessment=quality.get(alt_id,{})
    if same:
        q="IDENTICAL_NATIVE"
    elif not valid:
        q="INVALID_"+branch["status"]
    else:
        q=assessment.get("quality","PENDING_FACT_REVIEW")
    o=branch["arm"]
    old_count=prior.sentence_reps(native["text"],c["target_text"])
    new_count=prior.sentence_reps(branch["text"],c["target_text"])
    return dict(case=branch["case"],image_id=branch["image_id"],arm=o,outcome=outcome,
                state=branch["status"],exact_native_ids=same,quality=q,
                review_id=alt_id if valid and not same else None,target_text=branch["target_text"],
                target_signature_delta=new_count-old_count if valid else None,
                target_ids_retained=sum(x==y for x,y in zip(branch["target_ids"],branch["original_candidate_ids"],strict=True)),
                R1=a["R1"],R2=a["R2"],R3=a["R3"],R3_evaluable=a["R3_evaluable"],R3_pairs=a["R3_pairs"],
                R3_pair_delta=a["R3_pairs"]-b["R3_pairs"] if valid else None,
                R3_pair_delta_diagnostic=a["R3_pairs"]-b["R3_pairs"],
                facts_retained="ALL_NATIVE_FACTS_PRESERVED" if same else assessment.get("fact_retention"),
                new_supported_facts=0 if same else assessment.get("new_facts"),
                language="UNCHANGED" if same else assessment.get("language"),
                semantic_redundancy="UNCHANGED" if same else assessment.get("semantic_redundancy"),
                quality_evidence=assessment.get("evidence"),cap=native["native_nfe"],
                logical_total_nfe=branch.get("logical_total_nfe",branch.get("total_nfe")),masks=branch["masks"],
                effective_tokens=len(branch["ids"]))


def ordered_summary(branches):
    g=defaultdict(list)
    for r in branches:
        g[r["arm"],"all"].append(r)
        g[r["arm"],r["outcome"]].append(r)
    out=[]
    for (arm,population),rows in sorted(g.items()):
        complete=[r for r in rows if r["state"]=="COMPLETE"]
        guides=[r["guided_forwards"] for r in rows]
        mean_dn,ng=image_macro(rows,"delta_nfe")
        out.append(dict(arm=arm,population=population,cases=len(rows),images=ng,complete=len(complete),
                        exact=sum(r["exact_native_ids"] for r in complete),
                        incomplete_masks=sum(r["state"]=="INCOMPLETE_MASK" for r in rows),
                        early_eot=sum(r["state"]=="EARLY_EOT" for r in rows),
                        R3_pair_reduced=sum(r["R3_pair_delta"]<0 for r in complete),
                        target_signature_reduced=sum(r["target_signature_delta"]<0 for r in complete),
                        R1_positive=sum(r["R1"] for r in complete),R2_positive=sum(r["R2"] for r in complete),
                        R3_positive=sum(r["R3"] for r in complete),
                        guided_forwards=sum(guides),guide_median=median(guides),guide_max=max(guides),
                        more_than_one=sum(n>1 for n in guides),
                        branches_with_guided_old_id_alternative=sum(r["guided_alt_writes"]>0 for r in rows),
                        guided_old_id_alternatives=sum(r["guided_alt_writes"] for r in rows),
                        same_input_alt_write_vs_B=sum(r["same_input_alt_write_vs_B"] for r in rows),
                        confirmed_valid=sum(r["quality"] in ("VALID_REMOVAL","VALID_REPLACEMENT") for r in complete),
                        pending=sum(r["quality"]=="PENDING_FACT_REVIEW" for r in complete),
                        mean_delta_nfe=mean_dn,physical=sum(r["new_physical_forward"] for r in rows),
                        seconds=sum(r["new_physical_seconds"] for r in rows)))
    return out


def build_html(review):
    text=["<!doctype html><meta charset='utf-8'><title>EXP36 质量核查</title>",
          "<style>body{font:16px/1.5 system-ui;max-width:1120px;margin:3rem auto}"
          "img{max-width:550px;max-height:390px}article{border-top:1px solid #eee;margin:2rem 0}"
          ".pair{display:grid;grid-template-columns:1fr 1fr;gap:25px}section{white-space:pre-wrap}mark{background:#f5e299}</style>",
          "<h1>EXP36 图文配对审核</h1><p>按图像及正文 IDs 去重。只有完整变化输出进入保质审核。</p>"]
    import difflib
    for r in review:
        i=r["image_id"]
        text.append(f'<article id="{r["review_id"]}"><h2>{i}</h2><img alt="COCO {i}" '
                    f'src="../EXP24/EXP-B-Frozen-COCO500/images/COCO_val2014_{i:012d}.jpg">')
        a,b=[],[]
        for op,k,l,m,n in difflib.SequenceMatcher(None,r["native"],r["generated"],autojunk=False).get_opcodes():
            x,y=escape(r["native"][k:l]),escape(r["generated"][m:n])
            a.append(x if op=="equal" else f"<del>{x}</del>")
            b.append(y if op=="equal" else f"<mark>{y}</mark>")
        text.append(f'<p>{escape(r["quality"])}</p><div class="pair"><section>{"".join(a)}</section><section>{"".join(b)}</section></div></article>')
    (HERE/"quality_review.html").write_text("".join(text),encoding="utf-8")


def representative_cases(records):
    """Show measured examples with ID changes, budget failures, and a long stable path."""
    selectors=(
        ("完整输出出现替代",lambda grades:any(g["state"]=="COMPLETE" and not g["exact_native_ids"] for g in grades)),
        ("原生预算耗尽后仍有 MASK",lambda grades:any(g["state"]=="INCOMPLETE_MASK" for g in grades)),
        ("持续引导后仍恢复原文",lambda grades:all(g["exact_native_ids"] for g in grades)),
    )
    text=["<!doctype html><meta charset='utf-8'><title>EXP36 代表案例</title>",
          "<style>body{font:15px/1.5 system-ui;max-width:1100px;margin:3rem auto;padding:0 1rem}"
          "table{border-collapse:collapse}td,th{padding:.4rem .6rem;border:1px solid #cbd5e1;text-align:left}"
          "img{max-width:480px;max-height:350px}article{margin:3rem 0}summary{cursor:pointer}</style>",
          "<h1>EXP36 代表案例</h1><p>同一类选引导窗口最长的实测案例。靶段概率仅汇总当轮可引导的 MASK，"
          "随位置提交，分母会改变。不同输入状态间的概率差属于路径差异。</p>"]
    if not records:
        text.append("<p>暂无通过验收的 C/D/E 续推。</p>")
    for title,matches in selectors:
        candidates=[r for r in records if matches(r["metrics"])]
        if not candidates:
            continue
        example=max(candidates,key=lambda r:(max(v["guided_forwards"] for v in r["metrics"]),r["case"]))
        i=example["image_id"]
        text.append(f'<article><h2>{title} · {example["case"]}</h2><img alt="COCO {i}" '
                    f'src="../EXP24/EXP-B-Frozen-COCO500/images/COCO_val2014_{i:012d}.jpg">'
                    f'<p>原目标句　{escape(example["target"])}</p>')
        for arm in "AB":
            text.append(f'<details><summary>{arm} 的完整正文</summary><p>{escape(example["baseline"][arm]["text"])}</p></details>')
        for grade in sorted(example["metrics"],key=lambda v:v["arm"]):
            k=grade["arm"]
            raw=example["new"][k]
            text.append(f'<h3>{k} · {grade["state"]} · {grade["quality"]}</h3><p>实际 NFE '
                        f'{grade["logical_total_nfe"]}，引导 {grade["guided_forwards"]} 轮，'
                        f'靶段替代写入 {grade["guided_alt_writes"]} 个，残留 MASK {grade["masks"]} 个。</p>'
                        f'<details><summary>{k} 的完整正文</summary><p>{escape(raw["text"])}</p></details>'
                        '<table><thead><tr><th>Forward</th><th>目标 MASK</th><th>引导 Query</th>'
                        '<th>旧 ID 平均概率</th><th>全轮写入</th><th>目标写入</th><th>目标替代写入</th></tr></thead><tbody>')
            for step in raw["trace"]:
                watch=step["guided_queries"]
                probs=map_p(step)
                p=avg(probs[j]["old_p"] for j in watch)
                display=f"{p:.4f}" if p is not None else "MISSING"
                text.append(f'<tr><td>{step["step"]}</td><td>{len(step["target_masks_before"])}</td>'
                            f'<td>{len(watch)}</td><td>{display}</td><td>{len(step["writes"])}</td>'
                            f'<td>{len(step["target_writes"])}</td><td>{len(step["alternative_writes"])}</td></tr>')
            text.append("</tbody></table>")
        text.append("</article>")
    (HERE/"representative_cases.html").write_text("".join(text),encoding="utf-8")


def summarize_live(summary,branches,prefills,endpoint_summary,frame_summary):
    total=[r for r in branches if r["arm"] in "CDE"]
    paired_cases={r["case"] for r in total}
    finished=(HERE/"evidence/run/finished.json").exists()
    smoke=(HERE/"evidence/run/smoke_passed.json").exists()
    total_prefill=len(prefills)
    p=dict(complete=finished,smoke=smoke,planned_cases=115,planned_branches=345,
           completed_cases=len(paired_cases),new_branches=len(total),images=len({r["image_id"] for r in total}),
           actual_forward=sum(r["new_physical_forward"] for r in total),
           actual_seconds=sum(r["new_physical_seconds"] for r in total),prefills=total_prefill,
           distinct_visual_images=len({r["image"] for r in prefills}),pending_review=len({r["review_id"] for r in total if r["quality"]=="PENDING_FACT_REVIEW"}))
    if finished:
        assert len(paired_cases)==115 and len(total)==345
    (HERE/"progress.json").write_text(json.dumps(p,indent=2)+"\n")
    lines=["# EXP36 · 实测更新","",
        f"新增已验收 {len(total)}/345 条，覆盖 {len(paired_cases)}/115 个状态、{p['images']}/36 张图。"
        f"实际语言模型 Forward {p['actual_forward']} 次，执行时间 {p['actual_seconds']:.1f} 秒。"
        f"视觉预填充 {total_prefill} 次。独立待审输出 {p['pending_review']} 个。","",
        "| 臂 | 分支 | 完整 | 残留 MASK | 引导轮数中位 / 最大 | 引导中写入替代的分支 | 完整且 R3 降低 | 严格保质 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    arm_totals={r["arm"]:r for r in summary if r["population"]=="all"}
    for arm in "ABCDE":
        r=arm_totals.get(arm)
        if r is None:
            lines.append(f"| {arm} | 0 | 待实测 | 待实测 | 待实测 | 待实测 | 待实测 | 待实测 |")
        else:
            lines.append(f"| {arm} | {r['cases']} | {r['complete']} | {r['incomplete_masks']} | {r['guide_median']} / {r['guide_max']} | "
                         f"{r['branches_with_guided_old_id_alternative']} | {r['R3_pair_reduced']} | {r['confirmed_valid']} |")
    lines+=["","A/B 来自 EXP35 全量归档，未计入本轮新 GPU 开销。R3 降低只计完整输出。替代写入按触发帧同位置旧 ID 计算，真实同状态因果差另列。",
            "", "[逐分支](per_branch.csv) · [同状态及分叉时序](frame_pair_summary.csv) · [图文审核](quality_review.html) · [代表案例](representative_cases.html)"]
    if finished:
        lines+=["","## 全面板配对观察","",
                "| 配对 | 完整配对 | R3 减少 | R3 增加 | 左组新增残缺 | 图级等权 R3 对数变化 |",
                "|---|---:|---:|---:|---:|---:|"]
        for r in endpoint_summary:
            if r["population"]=="all":
                delta=r["R3_delta_image_macro"]
                lines.append(f"| {r['left']} 对 {r['right']} | {r['complete_pairs']}/{r['pairs']} | "
                             f"{r['left_fewer_R3']} | {r['left_more_R3']} | {r['left_complete_loss']} | "
                             + (f"{delta:+.3f} |" if delta is not None else "缺测 |"))
        later=[r for r in frame_summary if (r["arm"],r["against"])==("C","B")
               and r["identical_input"] and r["offset"]>1]
        lines+=["",f"从第二轮起，C 与 B 仍有完全相同输入的时间点共 {len(later)} 个。"
                "其中旧 ID 概率可比较的图数和实际替代写入按时间点列在轨迹表。"]
        if p["pending_review"]:
            lines+=["",f"新臂仍有 {p['pending_review']} 个变化全文等待图文审核，质量判断为阶段结果。"]
        elif sum(arm_totals[a]["confirmed_valid"] for a in "CDE")==0:
            lines+=["","C/D/E 均未观察到严格保质修复。这个结果覆盖整个冻结面板，"
                    "持续作用在当前配置下未达到质量目标。"]
    (HERE/"LATEST.md").write_text("\n".join(lines)+"\n")


def main():
    cases={c["case_id"]:c for i in json.loads((HERE/"panel.json").read_text())["images"] for c in i["cases"]}
    labels={r["case"]:r["outcome"] for r in read_table(HERE/"case_labels.csv")}
    notes={r["review_id"]:r for r in read_table(HERE/"review_labels.csv")}
    old=defaultdict(dict)
    for r in jsonlines(HERE/"exp35_AB_archive.jsonl.gz"):
        old[r["case"]]["A" if r["arm"]=="NATIVE" else "B"]=r
    baselines=defaultdict(dict)
    for r in jsonlines(HERE/"AB_timeline.jsonl.gz"):
        baselines[r["case"]][r["arm"]]=r
    archived_first_step(baselines)
    all_rows,rounds,pairs,examples=[],[],[],[]
    review={}
    for case,b in old.items():
        for role,r in sorted(b.items()):
            r=dict(r,arm=role)
            m=metrics(r,b["A"],cases[case],notes,labels[case])
            m.update(guided_forwards=int(role=="B"),guide_stop="EXP35_ARCHIVE",
                     guided_alt_writes=0,same_input_alt_write_vs_B=False,first_state_divergence_vs_B=None,
                     delta_nfe=m["logical_total_nfe"]-b["A"]["native_nfe"],new_physical_forward=0,new_physical_seconds=0.,
                     archival_physical_forward=r["physical_forward"])
            all_rows.append(m)
    for f in sorted((HERE/"evidence/run").glob("*.json.gz")):
        if f.name.startswith("."):
            continue
        with gzip.open(f,"rt") as stream:
            records={r["arm"]:r for r in json.load(stream)}
        assert set(records)==set("CDE")
        grades=[]
        for k,r in records.items():
            case=r["case"]
            t=cases[case]
            assert r["initial_state_sha"]==t["next_sha"]
            assert r["logical_total_nfe"]<=old[case]["A"]["native_nfe"]==r["capped_native_nfe"]
            m=metrics(r,old[case]["A"],t,notes,labels[case])
            a,b=baselines[case]["A"],baselines[case]["B"]
            trace,cmp,diverge,alts=trajectory(t,r,a,b,records["D"],records["E"])
            rounds.extend(trace)
            pairs.extend(cmp)
            m.update(guided_forwards=r["guided_forwards"],guide_stop=r["guide_stop"],
                     guided_alt_writes=r["guided_alt_writes"],same_input_alt_write_vs_B=alts,
                     first_state_divergence_vs_B=diverge,delta_nfe=r["logical_total_nfe"]-r["capped_native_nfe"],
                     new_physical_forward=r["physical_forward"],new_physical_seconds=r["physical_seconds"],archival_physical_forward=0)
            all_rows.append(m)
            grades.append(m)
            if m["review_id"] is not None:
                e=review.setdefault(m["review_id"],dict(review_id=m["review_id"],image_id=r["image_id"],
                       native=old[case]["A"]["text"],generated=r["text"],quality=m["quality"],samples=[],targets=[]))
                e["samples"].append([case,k,r["status"]])
                if t["target_text"] not in e["targets"]:
                    e["targets"].append(t["target_text"])
        examples.append(dict(case=case,image_id=t["image_id"],target=t["target_text"],metrics=grades,
                             baseline=old[case],new=records))
    assert len({(r["case"],r["arm"]) for r in all_rows})==len(all_rows)
    write_csv("per_branch.csv",all_rows)
    # A/B matched fields are kept on the C/D/E rows; terminal matrix is easy to review by case.
    pair_out=defaultdict(dict)
    for r in all_rows:
        pair_out[r["case"]][r["arm"]]=r
    complete_pair=[]
    for case,arms in sorted(pair_out.items()):
        rec=dict(case=case,image_id=cases[case]["image_id"],outcome=labels[case])
        for a in "ABCDE":
            b=arms.get(a,{})
            for k in ("state","exact_native_ids","R3_pairs","R3_pair_delta","target_signature_delta","guided_forwards","guided_alt_writes","logical_total_nfe","quality"):
                rec[f"{a}_{k}"]=b.get(k)
        complete_pair.append(rec)
    write_csv("paired_all_cases.csv",complete_pair)
    endpoints,ep_summary=endpoint_pairs(pair_out)
    write_csv("endpoint_pairs.csv",endpoints,["case","image_id","left","right","complete_pair"] if not endpoints else None)
    write_csv("paired_endpoint_summary.csv",ep_summary,["left","right","population","pairs","complete_pairs"] if not ep_summary else None)
    write_csv("trajectory_frames.csv.gz",rounds,["case","image_id","arm","phase","offset","forward","guided_positions"] if not rounds else None)
    write_csv("frame_pairs.csv.gz",pairs,["case","image_id","arm","against","offset","same_input"] if not pairs else None)
    p_summary=paired_summary(pairs)
    write_csv("frame_pair_summary.csv",p_summary,["arm","against","offset","identical_input","states"] if not p_summary else None)
    queue=list(review.values())
    write_csv("review_queue.csv",queue,["review_id","image_id","native","generated","quality","samples","targets"])
    build_html(queue)
    representative_cases(examples)
    summary=ordered_summary(all_rows)
    write_csv("arm_summary.csv",summary)
    prefill=[json.loads(l) for f in (HERE/"evidence/run/images").glob("*.jsonl")
             for l in f.read_text().splitlines() if l]
    write_csv("prefill_cost.csv",prefill,["phase","image","seconds","prefill_sha"])
    summarize_live(summary,all_rows,prefill,ep_summary,p_summary)
    print("cases",len(pair_out),"received",len(all_rows)-230,"quality",len(queue),flush=True)


if __name__=="__main__":
    main()
