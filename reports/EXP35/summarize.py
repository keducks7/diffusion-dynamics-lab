"""Audit observed outputs and report image-level proxies until facts are reviewed."""
from collections import Counter,defaultdict
import csv
import difflib
import gzip
import hashlib
from html import escape
import json
from pathlib import Path
import random
from statistics import mean
import sys

HERE=Path(__file__).resolve().parent
REPORTS=HERE.parent
sys.path.insert(0,str(REPORTS/"EXP24"))
from threshold500 import lexical,WORD,FRAGMENT,END

SURFACES=set()
IMAGE_ROOT=REPORTS/"EXP24/EXP-B-Frozen-COCO500/images"
# This is an evaluation join. Labels here never travel to the GPU worker.
FIELDS=["kind","image_id","case","group","arm","source_forward","position","old_id","old_p",
        "old_rank","entropy","margin","top5","top5_p","actual_id","js"]
HEAD_FIELDS=("visual_mass_before","reference_mass_before","raw_bias_visual_mass",
             "raw_bias_reference_mass","executed_visual_weight","executed_reference_weight",
             "native_head_output_norm","delta_head_norm","rounded_delta_head_norm","new_head_output_norm")
CONTRASTS=(("VISUAL","RAW_RANDOM_VISUAL"),("VISUAL","RANDOM_VISUAL"),
           ("REFERENCE","RANDOM_REFERENCE"),("JOINT","RAW_RANDOM_JOINT"),
           ("JOINT","RANDOM_JOINT"),("OUT_JOINT","OUT_RANDOM_JOINT"),
           ("OUT_VISUAL","VISUAL"),("OUT_REFERENCE","REFERENCE"),("OUT_JOINT","JOINT"),
           ("GLOBAL","VISUAL"),("JOINT","REFERENCE"),("REMASK_NATIVE","NATIVE"),
           ("JOINT","JOINT_NO_REMASK"),("JOINT","REMASK_NATIVE"))


def read_csv(path):
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(name,rows,fields=None):
    p=HERE/name
    tmp=p.with_name("."+p.name)
    fs=fields or list(dict.fromkeys(k for r in rows for k in r))
    op=gzip.open if name.endswith(".gz") else open
    with op(tmp,"wt",newline="") as f:
        w=csv.DictWriter(f,fs)
        w.writeheader()
        for r in rows:
            w.writerow({k:(json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else
                           "MISSING" if v is None else v) for k,v in r.items()})
    tmp.replace(p)


def normalize(text):
    return tuple(mat.group().casefold() for mat in WORD.finditer(text))


def sentence_reps(text,candidate):
    key=normalize(candidate)
    return sum(END.match(text,m.end()) is not None and normalize(m.group())==key
               for m in FRAGMENT.finditer(text))


def load_evidence():
    for stage in ("smoke","all"):
        for path in sorted((HERE/"evidence"/stage).glob("[0-9]*.jsonl.gz")):
            with gzip.open(path,"rt") as f:
                for r in map(json.loads,f):
                    yield stage,r


def probes(data,case_rows):
    base={r["case"]:r for r in data if r["arm"]=="NATIVE"}
    for item in data:
        c=case_rows[item["case"]]
        source=base[item["case"]]
        ref={x["position"]:x for x in source["candidates"]}
        focus=item["candidates"]
        p=[x["old_p"]-ref[x["position"]]["old_p"] for x in focus]
        w=dict(item["writes"])
        alternative=sum(w.get(x["position"],x["old_id"])!=x["old_id"] for x in focus)
        yield dict(case=item["case"],image_id=c["image_id"],arm=item["arm"],phase="DEVELOPMENT_PROBE",
                   step=item["source_forward"],positions=len(p),mean_p_change=mean(p) if p else None,
                   top1_flips=sum(x["top5"][0]!=ref[x["position"]]["top5"][0] for x in focus),
                   first_alternative_writes=alternative,
                   plan_changed=w!=dict(source["writes"]),seconds=item.get("seconds"),
                   physical_forward=item["physical_forward"])

def paired_contrasts(rows):
    by_case=defaultdict(dict)
    for r in rows:
        by_case[r["stage"],r["group"],r["case"]][r["arm"]]=r
    metrics=("p_old_difference","first_top1_flips","first_alt_commit",
             "target_signature_delta","R3_pair_delta","logical_total_nfe")
    observed=[]
    grouped=defaultdict(lambda:defaultdict(list))
    for (stage,group,case),arms in by_case.items():
        for left,right in CONTRASTS:
            if left not in arms or right not in arms:
                continue
            a,b=arms[left],arms[right]
            out=dict(stage=stage,group=group,case=case,image_id=a["image_id"],left=left,right=right,
                     complete_pair=(a["status"]==b["status"]=="COMPLETE"))
            for k in metrics:
                v=a[k]-b[k] if a[k] is not None and b[k] is not None else None
                # These probability contrasts use the same native/remasked baseline
                # only when both runs rewound the same positions.
                if k in metrics[:3] and a["remask_writes"]!=b["remask_writes"]:
                    v=None
                if k in ("target_signature_delta","R3_pair_delta") and not out["complete_pair"]:
                    v=None
                out[k]=v
                if v is not None:
                    grouped[stage,group,left,right,k][a["image_id"]].append(v)
            observed.append(out)
    rng=random.Random(3503)
    agg=[]
    for (stage,group,left,right,k),images in sorted(grouped.items()):
        v=[mean(values) for values in images.values()]
        draws=sorted(mean(rng.choices(v,k=len(v))) for _ in range(1000)) if len(v)>=2 else []
        agg.append(dict(stage=stage,group=group,left=left,right=right,metric=k,images=len(v),
                        events=sum(len(x) for x in images.values()),mean=mean(v),
                        ci_low=draws[25] if draws else None,ci_high=draws[974] if draws else None))
    return observed,agg

def head_rows(run_type,image,case,arm,step,amplitude):
    for block in amplitude:
        for head,stats in zip(block["heads"],block["stats"],strict=True):
            yield dict(run_type=run_type,image_id=image,case=case,arm=arm,step=step,layer=block["layer"],
                       head=head,desired_layer_delta_norm=block["matched_to"],
                       calculated_layer_delta_norm=block["delta_before_rounding"],
                       rounded_layer_delta_norm=block["actual_delta"],
                       **dict(zip(HEAD_FIELDS,stats,strict=True)))


def main():
    panel=json.loads((HERE/"panel.json").read_text())
    owners={k["image_id"]:k for k in panel["images"]}
    cases={k["case_id"]:k for r in panel["images"] for k in r["cases"]}
    labels={r["case_id"]:r for r in read_csv(HERE/"eligibility_audit.csv")}
    state=Counter()
    branches,probed,diagnostics,errors={},[],[],[]
    for stage,r in load_evidence():
        state[(stage,r["kind"])]+=1
        if r["kind"]=="probe":
            probed.append(r)
        elif r["kind"]=="branch":
            key=stage,r["case"],r["arm"]
            assert key not in branches
            branches[key]=r
        elif r["kind"].startswith("invalid"):
            errors.append(dict(stage=stage,**r))
        else:
            diagnostics.append(dict(stage=stage,**r))
    write_csv("runtime_diagnostics.csv",diagnostics)
    write_csv("invalid.csv",errors,["stage","kind","image_id","case","arm","error"])
    write_csv("fixed_state_probes.csv",list(probes(probed,cases)) if probed else [])
    reviews={r["review_id"]:r for r in read_csv(HERE/"review_labels.csv")}
    result,candidates,review_queue=[],[],{}
    attention=[]
    lexical_cache={}
    for (stage,case,arm),r in branches.items():
        c=cases[case]
        n=branches.get((stage,case,"NATIVE"))
        if n is None:
            errors.append(dict(stage=stage,kind="missing_native_pair",image_id=c["image_id"],
                               case=case,arm=arm,error="Native branch failed or is absent."))
            continue
        is_remasked=bool(r["remasked"])
        baseline=branches.get((stage,case,"REMASK_NATIVE" if is_remasked else "NATIVE"))
        assert baseline is not None or is_remasked    # An invalid baseline is tracked, not imputed.
        digest=hashlib.sha256(json.dumps(r["ids"],separators=(",",":")).encode()).hexdigest()
        ndigest=hashlib.sha256(json.dumps(n["ids"],separators=(",",":")).encode()).hexdigest()
        if digest not in lexical_cache:
            lexical_cache[digest]=lexical(r["text"],r["ids"])
        if ndigest not in lexical_cache:
            lexical_cache[ndigest]=lexical(n["text"],n["ids"])
        score,nscore=lexical_cache[digest],lexical_cache[ndigest]
        hit=sentence_reps(r["text"],c["target_text"])
        orig_hit=sentence_reps(n["text"],c["target_text"])
        quality_id=f'{c["image_id"]}-{digest}'
        qnote=None
        if r["exact_native_ids"]:
            q="IDENTICAL_NATIVE"
            fact_retention="ALL_NATIVE_FACTS_PRESERVED"
            visual_new=0
            language="UNCHANGED"
            sem="UNCHANGED"
        elif r["status"]!="COMPLETE":
            q="INVALID_"+r["status"]
            fact_retention=visual_new=None
            language="INCOMPLETE"
            sem=None
        else:
            rr=reviews.get(quality_id)
            q=rr["quality"] if rr else "PENDING_FACT_REVIEW"
            fact_retention=rr["fact_retention"] if rr else None
            visual_new=rr["new_facts"] if rr else None
            language=rr["language"] if rr else None
            sem=rr["semantic_redundancy"] if rr else None
            qnote=rr.get("evidence") if rr else None
            e=review_queue.setdefault(quality_id,dict(review_id=quality_id,image_id=c["image_id"],stage=stage,
                samples=[],native=n["text"],generated=r["text"],target_examples=[],quality=q))
            e["samples"].append([case,arm,r["status"]])
            if c["target_text"] not in e["target_examples"]:
                e["target_examples"].append(c["target_text"])
        first=(r["trace"][0] if r["trace"] else {})
        bz=(baseline["trace"][0] if baseline and baseline["trace"] else {})
        v=first.get("candidates") or []
        bv={a["position"]:a for a in bz.get("candidates") or []}
        w=dict(first.get("writes",[]))
        paired=[x for x in v if x["position"] in bv]
        pchange=mean(x["old_p"]-bv[x["position"]]["old_p"] for x in paired) if paired else None
        fchange=sum(x["top5"][0]!=bv[x["position"]]["top5"][0] for x in paired) if paired else None
        changes=sum(x["position"] in w and w[x["position"]]!=bv[x["position"]]["top5"][0] for x in paired) if paired else None
        treat=[r for r in first.get("attention",[]) if r["heads"]]
        attention.extend(head_rows(stage,c["image_id"],case,arm,c["next_step"],treat))
        average_amp=[a["actual_delta"] for a in treat]
        amp_error=[abs(a["matched_to"]-a["delta_before_rounding"]) for a in treat
                   if arm.startswith(("OUT_","RANDOM_"))]
        for obs in v:
            candidates.append(dict(kind="scheduled_forward",image_id=c["image_id"],case=case,
              group=c["group"],arm=arm,source_forward=c["next_step"],**obs,actual_id=w.get(obs["position"])))
        result.append(dict(stage=stage,image_id=c["image_id"],case=case,group=c["group"],arm=arm,
            outcome=labels[case]["outcome"],focus_event=labels[case]["focus_event"],
            status=r["status"],quality=q,trigger=r["trigger"],intervention_step=r["intervention_step"],
            applied_attention=r["applied_attention"],remask_writes=r["extra_rewrites"],
            actual_remasked_position_writes=sum(j in r["remasked"] for f in r["trace"] for j,_ in f["writes"]),
            natural_writes_suffix=sum(len(f["writes"]) for f in r["trace"]),
            paired_mask_positions=len(paired),p_old_difference=pchange,
            first_top1_flips=fchange,first_alt_commit=changes,first_plan_changed=(first["writes"]!=bz["writes"] if bz else None),
            readout_norm_mean=mean(average_amp) if average_amp else None,
            norm_match_error_max=max(amp_error) if amp_error else None,
            exact_native_ids=r["exact_native_ids"],rank_cutoff_reference="ACTUAL_NATIVE_OR_MATCHED_REMASK_NATIVE",
            target_old_ids_retained=sum(a==b for a,b in zip(r["target_ids"],r["original_candidate_ids"],strict=True)),
            original_candidate_ids=len(r["original_candidate_ids"]),target_signature_count=hit,native_target_count=orig_hit,
            target_signature_delta=hit-orig_hit,complete_body_tokens=len(r["ids"]),masks=r["masks"],
            R1=score["R1"],R2=score["R2"],R3=score["R3"],R3_evaluable=score["R3_evaluable"],
            R3_pairs=score["R3_pairs"],R3_pair_delta=score["R3_pairs"]-nscore["R3_pairs"],
            correct_fact_retention=fact_retention,novel_supported_facts=visual_new,language=language,
            semantic_redundancy=sem,quality_evidence=qnote,review_id=quality_id if quality_id in review_queue else None,
            logical_total_nfe=r["total_nfe"],paired_native_nfe=r["native_nfe"],
            delta_nfe=r["total_nfe"]-r["native_nfe"],physical_forward=r["physical_forward"],
            reused_nfe=r["reused_forwards"],physical_seconds=r["physical_seconds"],peak_reserved_mib=r["peak_reserved_mib"]))
    write_csv("per_branch.csv",result)
    queue=list(review_queue.values())
    write_csv("review_queue.csv",queue or [],["review_id","image_id","stage","samples","native","generated","target_examples","quality"])
    for a in probed:
        attention.extend(head_rows("fixed_probe",a["image_id"],a["case"],a["arm"],
                                   a["source_forward"],a.get("amplitude",[])))
        w=dict(a.get("writes",[]))
        for x,div in zip(a["candidates"],a.get("js",[None]*len(a["candidates"])),strict=True):
            candidates.append(dict(kind="fixed_probe",image_id=a["image_id"],case=a["case"],arm=a["arm"],
                                   group="dev_probe",source_forward=a["source_forward"],**x,actual_id=w.get(x["position"]),js=div))
    write_csv("first_forward_predictions.csv",candidates,FIELDS)
    write_csv("per_head_attention_and_norm.csv.gz",attention)
    write_csv("invalid.csv",errors,["stage","kind","image_id","case","arm","error"])
    groups=defaultdict(list)
    for r in result:
        groups[r["stage"],r["group"],r["arm"]].append(r)
    summary=[]
    for (stage,group,arm),rs in sorted(groups.items()):
        images=defaultdict(list)
        for r in rs:
            images[r["image_id"]].append(r)
        ok=[r for r in rs if r["status"]=="COMPLETE"]
        by_p=defaultdict(list)
        for r in ok:
            if r["p_old_difference"] is not None:
                by_p[r["image_id"]].append(r["p_old_difference"])
        summary.append(dict(stage=stage,group=group,arm=arm,images=len(images),cases=len(rs),complete=len(ok),
                exact=sum(r["exact_native_ids"] for r in ok),r3_pairs_reduced=sum(r["R3_pair_delta"]<0 for r in ok),
                r3_reduced_images=len({r["image_id"] for r in ok if r["R3_pair_delta"]<0}),
                p_old_delta_image_macro=mean(mean(x) for x in by_p.values()) if by_p else None,
                p_old_images=len(by_p),true_top1_flip_cases=sum((r["first_top1_flips"] or 0)>0 for r in rs),
                true_alt_commit_cases=sum((r["first_alt_commit"] or 0)>0 for r in rs),
                mean_nfe_delta_image_macro=mean(mean(r["delta_nfe"] for r in x) for x in images.values()),
                quality_positive=sum(r["quality"] in ("VALID_REMOVAL","VALID_REPLACEMENT") for r in ok),
                pending_review=sum(r["quality"]=="PENDING_FACT_REVIEW" for r in ok),
                physical_forwards=sum(r["physical_forward"] for r in rs),
                physical_seconds=sum(r["physical_seconds"] for r in rs)))
    write_csv("arm_summary.csv",summary)
    pairs,contrasts=paired_contrasts(result)
    write_csv("paired_contrasts.csv",pairs)
    write_csv("paired_image_contrasts.csv",contrasts)
    build_review(queue)
    update_status(state,result,summary,diagnostics,probed,errors,cases)


def build_review(queue):
    html=["<!doctype html><meta charset='utf-8'><title>EXP35 quality review</title>",
          "<style>body{font-family:system-ui;color:#19202a;max-width:1120px;margin:36px auto;padding:0 18px}"
          "article{margin:36px 0;border-top:1px solid #ddd;padding-top:16px}img{max-width:440px;max-height:320px}"
          ".pair{display:grid;grid-template-columns:1fr 1fr;gap:20px}pre{white-space:pre-wrap;font:14px/1.5 system-ui}"
          "mark{background:#f3e197}del{background:#f8dede}small{color:#58677a}</style>",
          "<h1>EXP35 配对事实复核</h1><p>相同图像与正文 IDs 合并。方法标识留在外部结果表。</p>"]
    for r in queue:
        i=r["image_id"]
        d=difflib.SequenceMatcher(a=r["native"],b=r["generated"],autojunk=False)
        highlight_a,highlight_b=[],[]
        for op,a,b,c,e in d.get_opcodes():
            u,v=escape(r["native"][a:b]),escape(r["generated"][c:e])
            highlight_a.append(u if op=="equal" else f"<del>{u}</del>")
            highlight_b.append(v if op=="equal" else f"<mark>{v}</mark>")
        img=f"../EXP24/EXP-B-Frozen-COCO500/images/COCO_val2014_{i:012d}.jpg"
        html.append(f'<article id="{r["review_id"]}"><h2>{i}</h2><img src="{img}" alt="COCO {i}">'
                    f'<p>{escape(" · ".join(r["target_examples"]))}</p><div class="pair">'
                    f'<section><h3>原生</h3><pre>{"".join(highlight_a)}</pre></section>'
                    f'<section><h3>变化输出</h3><pre>{"".join(highlight_b)}</pre></section></div></article>')
    (HERE/"quality_review.html").write_text("".join(html),encoding="utf-8")


def update_status(state,rows,summary,diagnostics,probed,errors,cases):
    measured={}
    for stage in ("smoke","all"):
        seen={r["image_id"] for r in rows if r["stage"]==stage}
        rs=[r for r in rows if r["stage"]==stage]
        measured[stage]=dict(images=len(seen),branches=len(rs),cases=len({r["case"] for r in rs}),
          physical_generation_forwards=sum(r["physical_forward"] for r in rs),
          seconds=sum(r["physical_seconds"] for r in rs),
          prefill=sum(r["kind"]=="prefill" and r["stage"]==stage for r in diagnostics),
          parity=sum(r["kind"]=="validation" and r["stage"]==stage for r in diagnostics))
    full=measured["all"]
    expected=len({c["image_id"] for c in cases.values() if c["split"]=="holdout"})
    legal=Counter(c["group"] for c in cases.values() if c["split"]=="holdout")
    report=dict(expected_holdout_images=expected,expected_cases=legal,measured=measured,
      diagnostics_forwards=sum(r["physical_forward"] for r in probed)+full["parity"],
      invalid_records=len(errors),smoke_complete=(HERE/"evidence/smoke/finished_0.json").exists(),
      holdout_runner_complete=(HERE/"evidence/all/finished_0.json").exists())
    (HERE/"progress.json").write_text(json.dumps(report,indent=2)+"\n")
    text=["# EXP35 · 实测更新","",
      f"留出已同步 {full['images']}/{expected} 图、{full['cases']}/{sum(legal.values())} 个合法状态，{full['branches']} 条分支。小规模固定探针 {len(probed)} 次真实 Forward。留出真实分支 Forward {full['physical_generation_forwards']} 次。另有 {full['parity']} 次留出等价性 Forward 和 {full['prefill']} 次留出视觉预填充。","",
      "状态由完成分片提供。未写入完成标记的任务按运行中或缺测保留。变更输出必须经过图文审核，词面变化不计作严格成功。","",
      "| 阶段 | 状态 | 实验臂 | 图 | 状态数 | 首轮 Top-1 变动状态 | 首轮替代实际写入状态 | 词面 R3 句对下降 | 完整且 IDs 一致 | 变更输出待审 |",
      "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in summary:
        cols=["stage","group","arm","images","cases","true_top1_flip_cases","true_alt_commit_cases","r3_pairs_reduced",
              "exact","pending_review"]
        text.append("| "+" | ".join(str(r[k]) for k in cols)+" |")
    primary=[r for r in summary if r["stage"]=="all" and r["group"]=="precommit"]
    if primary:
        d={r["arm"]:r for r in primary}
        control_cases=d["NATIVE"]["cases"]
        text += ["", "## 机制判断的当前分母", "",
                 f"已写入原生对照的首写前状态为 {control_cases}/{legal['precommit']}。概率差按图等权。Top-1 翻转、实际提交及全篇 R3 结局分别统计。"]
        for method in ("GLOBAL","VISUAL","JOINT","OUT_JOINT","RANDOM_JOINT","OUT_RANDOM_JOINT"):
            if method not in d:
                continue
            r=d[method]
            dp=r["p_old_delta_image_macro"]
            dp=f"{100*dp:+.2f} 个百分点" if dp is not None else "缺测"
            text.append(f"- {method} 的旧候选平均概率差为 {dp}，首轮改变预测 {r['true_top1_flip_cases']}/{r['cases']}，实际写入替代 {r['true_alt_commit_cases']}/{r['cases']}，完整正文词面 R3 下降 {r['r3_pairs_reduced']}/{r['complete']}。")
        text.append("")
        h=[r for r in rows if r["stage"]=="all" and r["status"]=="COMPLETE"]
        q={r["review_id"] for r in h if r["quality"]=="PENDING_FACT_REVIEW"}
        p={r["image_id"] for r in h if r["quality"] in ("VALID_REMOVAL","VALID_REPLACEMENT")}
        if q:
            text.append(f"仍有 {len(q)} 个图像与输出 ID 组合等待事实核验。当前已确认保质处理涉及 {len(p)} 张图。")
        else:
            text.append(f"已同步的完整变化输出均已审核，当前已确认保质处理涉及 {len(p)} 张图。")
    text.extend(["","[逐臂与成本](arm_summary.csv) · [逐状态及质量](per_branch.csv) · [按图配对对照](paired_image_contrasts.csv) · [逐 Head 质量与范数](per_head_attention_and_norm.csv.gz) · [固定状态探针](fixed_state_probes.csv) · [图文审核](quality_review.html)"])
    (HERE/"LATEST.md").write_text("\n".join(text)+"\n")

if __name__=="__main__":
    main()
