"""Join frozen references, actual PR3 evidence, and explicitly missing measurements."""
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
from html import escape
import json
import os
from pathlib import Path
from statistics import mean

from freeze import ROOT, BASE, ARMS, csvout, digest, read, rows
from virtual import Detector, MASK, EOT

PR2=BASE/"PR2"
EVIDENCE=ROOT/"gpu_evidence"
MAIN=("R1","R2","R3")


def read_gz(p):
    with gzip.open(p,"rt") as f:
        return json.load(f)


def metrics(detector,ids):
    events,miss,_,words=detector.run(tuple(ids))
    result=dict(valid_word_count=words,invalid_roundtrip_runs=len(miss))
    for kind in MAIN+("R1_FUNCTION","PARTIAL_PHRASE"):
        k=[key for key in events if key[0]==kind]
        units={word for key in k for group in events[key] for word in group}
        result[kind+"_positive"]=True if k else "MISSING" if miss else False
        result[kind+"_events"]=len(k)
        result[kind+"_coverage"]=len(units)/words if words and (k or not miss) else None
    return result,events


def new_a_paths(meta,cost_out,Areal,quality_inputs,detector):
    p2_reference={(int(x["image_id"]),int(x["L"])):x for x in rows(PR2/"pr2_threshold_generation_results.csv")}
    result=[]
    for a in meta["A"]:
        im,L=a["image"]["image_id"],a["L"]
        reference=p2_reference[im,L]
        actual_by={}
        for arm,steps in a["arms"].items():
            tag=f"A_{im}_{L}_{arm}"
            p=EVIDENCE/f"L{L}/{im}_{arm}.json.gz"
            if not p.is_file():
                failure=EVIDENCE/f"L{L}/{im}_{arm}.failed.json"
                err=read(failure) if failure.is_file() else {}
                r=dict(phase="A",arm=arm,tag=tag,image_id=im,L=L,planned_steps=steps,
                      status="ATTEMPT_FAILED" if err else "NOT_RUN_WAITING_GPU",nfe=err.get("nfe"),
                      fail_reason=err.get("error"),threshold_ref=a["threshold_path"],reference_nfe=a["threshold_nfe"])
                result.append(r)
                cost_out.append(dict(phase="A",tag=tag,status=r["status"],actual_new_forwards=err.get("nfe",0)))
                continue
            t=read_gz(p)
            assert t["image_id"]==im and t["L"]==L and t["arm"]==arm and t["S"]==steps
            assert t["nfe"]==len(t["trace"]) and t["f1"]["pass"]
            pvals=[]; ent=[]
            for f in t["trace"]:
                assert len(f["actual_writes"]) == len(f["committed_p"]) == len(f["committed_entropy"])
                for j,p0,h in zip(f["actual_writes"],f["committed_p"],f["committed_entropy"]):
                    if j<len(t["ids"]):
                        pvals.append(p0)
                        ent.append(h)
            distribution=Counter(f["natural_write_count"] for f in t["trace"])
            q,_=metrics(detector,t["ids"])
            r=dict(phase="A",arm=arm,tag=tag,image_id=im,L=L,planned_steps=steps,status=t["status"],
                   threshold_ref=a["threshold_path"],reference_nfe=a["threshold_nfe"],nfe=t["nfe"],
                   nfe_delta=t["nfe"]-a["threshold_nfe"],effective_length=len(t["ids"]),
                   natural_writes=len(pvals),writes_scope="EFFECTIVE_TEXT_EXCLUDES_EOT",mean_p=mean(pvals) if pvals else None,
                   mean_write_entropy=mean(ent) if ent else None,
                   writes_below_090=sum(v<.9 for v in pvals),write_quota_distribution=distribution,
                   first_eot_forward=t["first_eot"][0],first_eot_position=t["first_eot"][1],
                   same_returned_ids_as_threshold=t["ids"]==json.loads(reference["ids"]),
                   **q)
            for k in MAIN:
                r["threshold_"+k+"_positive"]=reference[k+"_positive"]
            result.append(r)
            actual_by[arm]=t
            Areal[tag]=t
            quality_inputs[tag]=dict(**r,path_text=t["text"],ids=t["ids"])
            cost_out.append(dict(phase="A",tag=tag,status=t["status"],image_id=im,L=L,actual_new_forwards=t["nfe"],
               logical_nfe=t["nfe"],seconds=t["seconds"],observer_seconds=t["trace_seconds"],
               vision_seconds_once_counted_this_row=t["vision_seconds_once_for_pair"] if arm=="A1" else None,
               peak_reserved_mib=t["peak_reserved_mib"]))
        p=EVIDENCE/f"L{L}/{im}_equivalence.json"
        if p.is_file():
            eq=read(p)
            assert set(actual_by)=={"A1","A2"}
            for r in result[-2:]:
                r["A1_A2_identical_full_schedule"]=eq["A1_A2_full_schedule_and_state_equal"]
                r["A1_A2_same_returned_ids"]=eq["output_ids_equal"]
    return result


def archived_a(targets,quality_inputs,pr2_quality):
    by=defaultdict(list)
    for r in rows(PR2/"pr2_historical_commitment_risk.csv"):
        if r["within_final_output"]=="True":
            by[r["path"]].append(r)
    records=[]
    for r in rows(PR2/"pr2_fixed_threshold_comparison.csv"):
        txt=r["text"]
        im,L=int(r["image_id"]),int(r["L"])
        values=by[r["path"]]
        tag=r["path"]
        c=dict(phase="A",arm="PR2_T90" if r["policy"]=="threshold" else "PR0_FIXED",tag=tag,image_id=im,L=L,
            status="REUSED",matched_development_panel=im in targets,actual_nfe=int(r["nfe"]),
            declared_steps=r["S"],effective_length=int(r["length"]),writes_scope="EFFECTIVE_TEXT_EXCLUDES_EOT",
            natural_writes=len(values),mean_p=mean(float(v["p"]) for v in values),
            mean_write_entropy=mean(float(v["entropy"]) for v in values),
            writes_below_090=sum(float(v["p"])<.9 for v in values),write_quota_distribution=json.loads(r["submit_distribution"]),
            first_eot=r["eot_first_commit"],**{k:r[k] for k in r if k.startswith(("R1_","R2_","R3_"))})
        records.append(c)
        if im in targets:
            quality_inputs[tag]=dict(**c,path_text=txt,historical_review=pr2_quality[tag])
    return records


def revision_records(plan,detector,cost_out,trajectories,quality_inputs,archive_quality):
    records=[]
    for c in plan["B"]:
        c_id,L=c["case_id"],c["L"]
        measured=EVIDENCE/f"L{L}/{c_id}_arms.json.gz"
        cost_file=EVIDENCE/f"L{L}/{c_id}_cost.json"
        native_metrics,native=metrics(detector,c["native_ids"])
        native_key=(c["kind"],tuple(c["words"]),tuple(c["left"]),tuple(c["right"]))
        source_quality=archive_quality[c["path"]]
        arms={r["arm"]:r for r in read_gz(measured)["arms"]} if measured.is_file() else {}
        costs=read(cost_file) if cost_file.is_file() else {}
        if costs:
            cost_out.append(dict(phase="B",tag=c_id+"_shared_trigger",image_id=c["image_id"],L=L,
                        status="MEASURED_TRIGGER",actual_new_forwards=costs["shared_trigger_forwards"],
                        seconds=costs["trigger_seconds"],vision_seconds_once_counted_this_row=costs["vision_seconds"]))
        for arm in ARMS:
            status="NOT_RUN_NO_LEGAL_MATCH" if arm=="B4" and c["ordinary"] is None else "NOT_RUN_WAITING_GPU"
            r=dict(phase="B",case_id=c_id,arm=arm,tag=c_id+"_"+arm,image_id=c["image_id"],L=L,S=c["S"],trigger_forward=c["F"],kind=c["kind"],
                native_source=c["path"],reference_nfe=c["actual_nfe"],status=status,K=len(c["remask"]) if arm in ("B2","B3","B4") and status!="NOT_RUN_NO_LEGAL_MATCH" else 0,
                original_target_appears=bool(native_key in native),native_target_formation=c["offline_formation"],
                trigger_age=[c["F"]-h["forward"] for h in c["history"]],
                historical_p=[h["p"] for h in c["history"]],historical_entropy=[h["entropy"] for h in c["history"]],
                first_virtual_forward=c["first_virtual"],offline_lead=c["offline_lead"])
            tag=r["tag"]
            if arm=="B0":
                quality_inputs[tag]=dict(**r,path_text=source_quality["text"],historical_review=source_quality,
                                         reference_only=arm not in arms)
            if arm in arms:
                z=arms[arm]
                r["status"]=z["status"]
                if "trace" in z:
                    m,events=metrics(detector,z["ids"])
                    actual_new=costs.get("actual_forwards_by_arm",{}).get(arm)
                    if actual_new is None:
                        actual_new=max(0,z["nfe"]-c["F"])
                    restored={}
                    positions=set(z["real_remask"])
                    for f in z["trace"]:
                        for u in f["target_predictions"]:
                            if f["forward"]>c["F"] and u["position"] in positions and u["is_mask"]:
                                restored.setdefault(str(u["position"]),dict(first_reforecast=f["forward"],old_p=u["old_p"],
                                                                           old_id=u["old_id"],first_top1=u["top1"]))
                            trajectories.append(dict(case_id=c_id,arm=arm,image_id=c["image_id"],forward=f["forward"],
                                accepted_branch=z["status"]=="COMPLETE",positions=f["positions"],
                                ids=f["ids"],new_extra_write_count=f["extra_natural_writes"],remasked=f["remasked"],
                                target_written=u["position"] in f["positions"],
                                target_written_id=f["after"][u["position"]] if u["position"] in f["positions"] else None,
                                **u))
                    ends=z["raw_ids"]
                    for j,u in restored.items():
                        u["final_id"]=ends[int(j)]
                        u["restored_original"]=ends[int(j)]==u["old_id"]
                    d={k for k in events.keys()-native.keys() if k[0] in MAIN}
                    related={k for k in d if k[0]==c["kind"] and k[1]==native_key[1]}
                    target_form=next((f["forward"] for f in z["trace"]
                        if native_key in detector.run(tuple(f["after"][:f["after"].index(EOT)] if EOT in f["after"] else f["after"]))[0]),None)
                    r.update(nfe=z["nfe"],nfe_matches_native=z["nfe"]==c["actual_nfe"],actual_new_forward=actual_new,
                             natural_writes_suffix=z["natural_writes"],extra_natural_writes=z["extra_natural_writes"],
                             revoked_count=z["revoked_count"],remaining_masks=z["final_mask"],eot_position=z["eot"],restoration=restored,
                             final_tokens_changed=z["changed_full_ids"],target_remains=native_key in events,target_first_formation=target_form,
                             same_signature_new_other_positions=len(related),
                             introduced_lexical_events=len(d),
                             observed_target_effect="ORIGINAL_NOT_POSITIVE" if native_key not in native else
                                 "TARGET_REMAINS" if native_key in events else
                                 "TARGET_ALIGNMENT_MISSING" if m["invalid_roundtrip_runs"] else "TARGET_EXACT_ABSENT",
                             **m)
                    cost_out.append(dict(phase="B",tag=tag,status=z["status"],image_id=c["image_id"],L=L,
                        actual_new_forwards=actual_new,logical_nfe=z["nfe"],seconds=z["seconds_excluding_shared_trigger"],
                        peak_reserved_mib=z["peak_reserved_mib"]))
                    quality_inputs[tag]=dict(**r,path_text=z["text"],ids=z["ids"],
                             historical_review=source_quality if z["ids"]==c["native_ids"] else None)
            if "actual_new_forward" not in r:
                cost_out.append(dict(phase="B",tag=tag,status=r["status"],actual_new_forwards=0))
            records.append(r)
    return records


def quality_html(plan, inputs):
    notes_file=ROOT/"quality_notes.tsv"
    notes={}
    if notes_file.is_file():
        with notes_file.open(newline="") as f:
            notes={z["tag"]:z for z in csv.DictReader(f,delimiter="|")}
    exact_review={}
    for tag,row in inputs.items():
        if tag in notes:
            exact_review[(row["image_id"],tuple(row["ids"]),row["path_text"])]=tag
    facts={r["image_id"]:r for r in plan["facts"]}
    audit={}
    head=['<!doctype html><meta charset="utf-8"><title>PR3 图文质审</title>',
          '<style>body{font:16px/1.6 system-ui;max-width:1040px;margin:24px auto;padding:16px}img{max-width:min(96%,540px);max-height:390px}article{background:#f3f5f8;padding:4px 12px;margin:10px 0}pre{white-space:pre-wrap;font:inherit}</style>',
          '<h1>PR3 · 原图与全文质审</h1><p>沿用 PR2 同图事实清单。语言、语义复述与视觉事实分列。新输出只在已有同一文本和 IDs 时复用历史事实核查，其他输出等待逐图审阅。</p>']
    for im,fact in facts.items():
        image=fact["image"].rsplit("/",1)[-1]
        head.append(f'<h2>COCO {im}</h2><img src="images/{escape(image)}" alt="COCO {im}">')
        head.append("<ul>"+"".join(f'<li>{escape(x["fact_id"])} {escape(x["proposition"])}</li>'
                    for x in fact["frozen_reference"])+"</ul>")
        for tag,r in inputs.items():
            if r["image_id"]!=im:
                continue
            existing=r.get("historical_review")
            if existing:
                review=dict(quality_status="REUSED_EXACT_ARCHIVE_OR_ARCHIVED_NATIVE",
                    independent_correct_facts=existing.get("independent_correct_facts"),
                    coverage=existing.get("coverage"),language_quality=existing.get("language_quality"),
                    semantic_redundancy=existing.get("semantic_redundancy"),false_unique_facts=existing.get("false_unique_facts"),
                    unverifiable_unique_facts=existing.get("unverifiable_unique_facts"),quality_note=existing.get("quality_evidence"),
                    supported_frozen_ids=json.loads(existing["supported_frozen_ids"]),
                    additional_verified_correct=json.loads(existing["additional_verified_correct"]),
                    false_facts=json.loads(existing["false_facts"]),unverifiable=json.loads(existing["unverifiable"]))
            elif (r["image_id"],tuple(r.get("ids",[])),r["path_text"]) in exact_review:
                reference_tag=exact_review[r["image_id"],tuple(r["ids"]),r["path_text"]]
                row=notes[reference_tag]
                split=lambda value:[s.strip() for s in value.split(";") if s.strip()]
                have=[f"F{int(i):02}" for i in row["facts"].split(",") if i]
                assert set(have)<=set(x["fact_id"] for x in fact["frozen_reference"])
                extra,wrong,unclear=map(split,(row["extra"],row["wrong"],row["unclear"]))
                review=dict(quality_status="IMAGE_REVIEW" if tag==reference_tag else "REUSED_EXACT_SAME_RUN_REVIEW",
                    supported_frozen_ids=have,independent_correct_facts=len(have)+len(extra),
                    coverage=len(have)/len(fact["frozen_reference"]),additional_verified_correct=extra,
                    false_facts=wrong,false_unique_facts=len(wrong),unverifiable=unclear,unverifiable_unique_facts=len(unclear),
                    language_quality=row["language"],semantic_redundancy=row["redundancy"],quality_note=row["note"])
            else:
                review=dict(quality_status="PENDING_IMAGE_PAIRED_REVIEW")
            audit[tag]=review
            head.append(f'<article><h3>{escape(tag)} · {escape(r["status"])}</h3><pre>{escape(r["path_text"])}</pre>')
            labels=(("视觉事实", "supported_frozen_ids"),("额外可核实事实","additional_verified_correct"),
                    ("错误事实","false_facts"),("无法核实","unverifiable"),("语言状态","language_quality"),
                    ("语义复述","semantic_redundancy"),("审阅说明","quality_note"))
            for title,key in labels:
                if key in review:
                    value=review[key]
                    if isinstance(value,list):
                        value="、".join(value) or "无"
                    head.append(f"<p><b>{title}</b> {escape(str(value))}</p>")
            head.append("</article>")
    (ROOT/"pr3_semantic_quality_review.html").write_text("\n".join(head))
    return audit


def main():
    plan=read(ROOT/"plan.json")
    assert digest(ROOT/"plan.json")== (ROOT/"plan.sha256").read_text().strip()
    tok=BASE.parents[1]/"server22938_backup_20261107/payload/models/LLaDA-V/tokenizer.json"
    detector=Detector(Path(os.environ.get("PR3_TOKENIZER",str(tok))),plan["tokenizer_sha256"])
    archive_txt={r["path"]:r["text"] for r in rows(PR2/"pr2_fixed_threshold_comparison.csv")}
    archive_quality={r["path"]:dict(r,text=archive_txt[r["path"]]) for r in rows(PR2/"pr2_quality_review.csv")}
    selected={a["image"]["image_id"] for a in plan["A"]}
    cost=[]; trajectory=[]; quality_inputs={}; Areal={}
    baseline=archived_a(selected,quality_inputs,archive_quality)
    paired=new_a_paths(plan,cost,Areal,quality_inputs,detector)
    for r in paired:
        tag=r["tag"]
        if r.get("same_returned_ids_as_threshold"):
            old_review=archive_quality[r["threshold_ref"]]
            assert old_review["text"]==quality_inputs[tag]["path_text"]
            quality_inputs[tag]["historical_review"]=old_review
    revisions=revision_records(plan,detector,cost,trajectory,quality_inputs,archive_quality)
    audit=quality_html(plan,quality_inputs)
    csvout(ROOT/"pr3_commitment_granularity.csv",[{**r,**audit.get(r["tag"],{})} for r in baseline+paired])
    csvout(ROOT/"pr3_nfe_matched_comparison.csv",[{**r,**audit.get(r["tag"],{})} for r in paired])
    csvout(ROOT/"pr3_remasking_results.csv",[{**r,**audit.get(r["tag"],{})} for r in revisions])
    csvout(ROOT/"pr3_revision_token_trajectory.csv",trajectory,
           ("case_id","arm","image_id","forward","position","old_id","old_p","top1","target_written","status"))
    if not trajectory:
        csvout(ROOT/"pr3_revision_token_trajectory.csv",[
            dict(case_id=r["case_id"],arm=r["arm"],image_id=r["image_id"],forward=None,position=None,
                 old_id=None,old_p=None,top1=None,target_written=None,status=r["status"]) for r in revisions])
    known_cost={r["path"]:r for r in rows(PR2/"pr2_cost_report.csv") if r["path"]!="MISSING"}
    cost.extend(dict(phase="A_REUSED",tag=r["tag"],status="REUSED",image_id=r["image_id"],L=r["L"],actual_new_forwards=0,
                      logical_nfe=r["actual_nfe"],seconds=known_cost[r["tag"]]["wall_seconds"],
                      peak_reserved_mib=known_cost[r["tag"]]["peak_reserved_mib"]) for r in baseline)
    csvout(ROOT/"pr3_cost_report.csv",cost)
    measure=dict(archived_paths=len(baseline),frozen_A_paths=len(paired),frozen_B_states=len(plan["B"]),
                frozen_independent_B_images=len({r["image_id"] for r in plan["B"]}),
                A_complete=sum(r["status"]=="COMPLETE" for r in paired),
                B_complete=sum(r["status"]=="COMPLETE" for r in revisions),
                B_requested=len(revisions),B4_unsupported=sum(r["status"]=="NOT_RUN_NO_LEGAL_MATCH" for r in revisions),
                GPU_forwards_in_local_archive=sum(int(r["actual_new_forwards"] or 0) for r in cost),
                new_trace_rows=len(trajectory),
                new_quality_rows=sum(audit.get(r["tag"],{}).get("quality_status") not in (None,"PENDING_IMAGE_PAIRED_REVIEW")
                                       for r in paired+revisions if r["status"]=="COMPLETE"))
    (ROOT/"summary.json").write_text(json.dumps(measure,ensure_ascii=False,indent=2)+"\n")
    print(measure)


if __name__=="__main__":
    main()
