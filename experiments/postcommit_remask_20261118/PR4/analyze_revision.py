"""Verify PR4-B outputs, preserve all arms, and attach source-image review."""
from collections import Counter
import csv
from html import escape
import json
from pathlib import Path
import sys

from prepare import HERE, PR3, load, digest, write
from audit import csvout, MAIN
from virtual import Detector, MASK, EOT

EVIDENCE=HERE/"gpu_evidence"


def read_csv(path, delimiter=","):
    with path.open(newline="") as f:
        return list(csv.DictReader(f,delimiter=delimiter))


def get_lexical(det,ids,target):
    ev,bad,_,words=det.run(tuple(ids))
    counts={}
    for k in ("R1","R1_FUNCTION","R2","R3","PARTIAL_PHRASE"):
        events=[x for x in ev if x[0]==k]
        counts[k+"_events"]=len(events)
        counts[k+"_positive"]=bool(events) if events or not bad else "MISSING"
        covered={unit for key in events for copy in ev[key] for unit in copy}
        counts[k+"_coverage"]=len(covered)/words if words and not bad else None
    possible={i for x in target[2:] for i in x}
    unverified=any(any(lo<=j<hi for j in possible) for lo,hi in bad)
    state="PRESENT_EXACT" if target in ev else "MISSING_ALIGNMENT" if unverified else "ABSENT_EXACT"
    return ev, dict(**counts,strict_invalid_runs=bad,valid_word_count=words,target_status=state,
                    same_signature_other_sites=sum(k!=target and k[:2]==target[:2] for k in ev))


def verify(c,r):
    arm=r["arm"]
    status=r["status"]
    if arm=="C5" and c["ordinary"] is None:
        assert status=="NOT_RUN_NO_LEGAL_MATCH" and r["actual_new_branch_forward"]==0
        return
    frames=r["trace"]
    restrict=r["restriction"]
    F=c["F"]
    positions=c["ordinary"]["positions"] if arm=="C5" else c["remask"]
    j,=positions
    x=c["state"].copy()
    assert r["slot_position"]==j
    for i,f in enumerate(frames):
        assert f["forward"]==F+i and f["before"]==x
        pos=f["positions"]
        assert len(pos)==len(set(pos))==len(f["ids"])==c["budget"]["remask"][i]==f["actual_natural_writes"]
        assert f["extra_natural_writes"]==c["budget"]["compensation"][i]
        if not i:
            assert f["remasked"]==[[j,x[j]]] and f["veto"]==c["veto"] and not set(c["veto"])&set(pos)
        else:
            assert not f["remasked"] and not f["veto"]
        if i==1:
            assert restrict and f["restriction"] is not None and restrict["forward"]==F+1 and x[j]==MASK
            assert f["restriction"]["restricted_position"]==j and f["restriction"]["original_probabilities_used_for_ranking"]
            assert arm!="C4" or j in pos
            if j in pos:
                assert f["ids"][pos.index(j)]==restrict["alternative_id"]!=restrict["old_id"]
                assert f["committed_p"][pos.index(j)]==restrict["alternative_original_p"]
        else:
            assert f["restriction"] is None
        bound=x.index(EOT) if EOT in x else len(x)
        for k,z in zip(pos,f["ids"]):
            assert k<bound and x[k]==MASK and z!=MASK
            x[k]=z
        assert x==f["after_natural_commit"]
        for k,old in f["remasked"]:
            assert x[k]==old
            x[k]=MASK
        assert x==f["after"]
    assert r["raw_ids"]==x
    assert r["restriction_count"]==int(restrict is not None)
    if status=="COMPLETE":
        assert len(frames)==len(c["budget"]["remask"])
        assert r["logical_nfe"]==c["actual_nfe"] and r["actual_new_branch_forward"]==len(frames)-1
        assert r["extra_natural_writes"]==1 and restrict is not None
        assert r["final_mask_count"]==0 and r["ids"]==x[:r["eot_position"]]
        assert r["first_reforecast_parity"]["state_equal"] and r["first_reforecast_parity"]["top5_equal"]
        assert r["first_reforecast_parity"]["native_next_commit_equal"] and r["first_reforecast_parity"]["old_p_abs_diff"]<=1e-5


def compile_data():
    plan=load(HERE/"probe_plan.json")
    revised=load(HERE/"revision_plan.json")
    assert digest(HERE/"revision_plan.json")== (HERE/"revision_plan.sha256").read_text().strip()
    assert digest(HERE/"gate.json")==revised["gate_sha256"]
    detector=Detector(HERE.parents[2]/"server22938_backup_20261107/payload/models/LLaDA-V/tokenizer.json",plan["tokenizer_sha256"])
    archive={(x["case_id"],x["arm"]):x for x in read_csv(PR3/"pr3_remasking_results.csv")}
    facts={r["image_id"]:r for r in plan["facts"]}
    notes_path=HERE/"revision_quality_notes.tsv"
    notes={x["tag"]:x for x in read_csv(notes_path,"|")} if notes_path.is_file() else {}
    old_quality={}
    old_cases={}
    new={}
    trajectories=[]
    costs=[]
    probe=EVIDENCE/"probe_results"
    for x in plan["probes"]:
        t=x["case_id"]+"_"+x["arm"]
        p=load(probe/f"{t}.json")
        assert p["valid"]
        costs.append(dict(phase="PR4_A_FPLUS1_PROBE",tag=t,image_id=p["image_id"],new_forward=p["actual_forward"],
            seconds=p["seconds"],vision_seconds=p["vision_seconds"],peak_reserved_mib=p["peak_reserved_mib"]))
    for stage,directory in (("PR4_A_MODEL_LOAD","probe_results"),("PR4_B_MODEL_LOAD","revision_results")):
        path=EVIDENCE/directory/"load.json"
        if path.is_file():
            costs.append(dict(phase=stage,tag="model_load",new_forward=0,seconds=load(path)["seconds"]))
    for tag,packet in revised["cases"].items():
        c=packet["case"]
        source=PR3/f"gpu_evidence/L{c['L']}/{tag}_arms.json.gz"
        assert digest(source)==plan["pr3_branch_hashes"][str(source.relative_to(PR3))]
        old_arms={b["arm"]:b for b in load(source)["arms"]}
        target=(c["kind"],tuple(c["words"]),tuple(c["left"]),tuple(c["right"]))
        original,original_metrics=get_lexical(detector,old_arms["B0"]["ids"],target)
        assert (original_metrics["target_status"]=="PRESENT_EXACT")== (tag in ("B01","B04","B06"))
        old_cases[tag]=(c,target,original,old_arms)
        for arm,b in old_arms.items():
            if b["status"]=="COMPLETE":
                ident=(c["image_id"],tuple(b["ids"]),b["text"])
                row=archive[tag,arm]
                assert row["quality_status"] not in ("","MISSING","PENDING_IMAGE_PAIRED_REVIEW")
                old_quality[ident]=row
        cost_file=EVIDENCE/"revision_results"/f"{tag}_cost.json"
        if not cost_file.is_file():
            continue
        trigger=load(EVIDENCE/"revision_results"/f"{tag}_gate.json")
        assert trigger["native_trigger_pass"]
        cst=load(cost_file)
        these=load(EVIDENCE/"revision_results"/f"{tag}_arms.json")["arms"]
        assert [r["arm"] for r in these]==["C3","C4","C5"]
        assert cst["new_forwards"]==1+sum(v["actual_new_branch_forward"] for v in these)
        costs.append(dict(phase="PR4_B_SHARED_TRIGGER",tag=tag,image_id=c["image_id"],new_forward=1,
                          seconds=cst["trigger_seconds"],vision_seconds=cst["vision_seconds"]))
        for r in these:
            verify(c,r)
            new[tag,r["arm"]]=r
            costs.append(dict(phase="PR4_B_ARM",tag=tag+"_"+r["arm"],image_id=c["image_id"],
                new_forward=r["actual_new_branch_forward"],seconds=r.get("seconds"),peak_reserved_mib=r.get("peak_reserved_mib"),
                logical_nfe=r.get("logical_nfe"),status=r["status"]))
    manual_by_id={}
    for (tag,arm),r in new.items():
        key=tag+"_"+arm
        if key in notes:
            manual_by_id[r["image_id"],tuple(r["ids"]),r["text"]]=notes[key]
    results=[];review=[]
    for tag,(c,target,original,old_arms) in old_cases.items():
        source=old_arms["B0"]["raw_ids"]
        forming=set(c["forming"])
        waiting = "PENDING_NO_GPU_RESULT"
        snapshot = EVIDENCE / "revise_dispatch_snapshot.json"
        if snapshot.is_file():
            waiting = {
                "WAITING_FOR_ELIGIBLE_GPU": "PENDING_ELIGIBLE_GPU",
                "RUNNING": "PENDING_WORKER_RESULT",
                "WAIT_WINDOW_EXPIRED": "NOT_RUN_GPU_WAIT_WINDOW_EXPIRED",
                "FAILED": "MISSING_AFTER_WORKER_FAILURE",
                "COMPLETE": "MISSING_FROM_COMPLETE_ARCHIVE",
            }.get(load(snapshot)["status"], waiting)
        planned = {}
        for arm in ("C3", "C4", "C5"):
            status = "NOT_RUN_NO_LEGAL_MATCH" if arm == "C5" and c["ordinary"] is None else waiting
            planned[arm] = new.get((tag, arm), {"status": status})
        for arm,r in {**old_arms,**planned}.items():
            is_new=arm.startswith("C")
            row=dict(case_id=tag,arm=arm,image_id=c["image_id"],L=c["L"],S=c["S"],
                     native_target_positive=target in original,phase="PR4_B" if is_new else "PR3_REUSED",
                     status=r["status"],target_kind=target[0],trigger_F=c["F"],native_nfe=c["actual_nfe"])
            if r["status"]!="COMPLETE":
                row.update(actual_new_forward=r.get("actual_new_branch_forward") if is_new else 0)
                results.append(row)
                continue
            text=r["text"]
            ids=r["ids"]
            key=c["image_id"],tuple(ids),text
            if key in old_quality:
                z=old_quality[key]
                reviewrow={k:z[k] for k in ("independent_correct_facts","false_unique_facts","unverifiable_unique_facts",
                    "supported_frozen_ids","quality_note","language_quality","semantic_redundancy","coverage")}
                reviewrow.update(quality_status="REUSED_EXACT_PR3")
            elif key in manual_by_id:
                z=manual_by_id[key]
                evidence=facts[c["image_id"]]["frozen_reference"]
                have=[f"F{int(i):02}" for i in z["facts"].split(",") if i]
                assert len(have)==len(set(have)) and set(have)<={a["fact_id"] for a in evidence}
                split=lambda field:[i.strip() for i in z[field].split(";") if i.strip()]
                other,incorrect,unclear=map(split,("extra","wrong","unclear"))
                reviewrow=dict(quality_status="IMAGE_PAIRED_ASSISTANT_REVIEW",supported_frozen_ids=have,
                    independent_correct_facts=len(have)+len(other),false_unique_facts=len(incorrect),
                    unverifiable_unique_facts=len(unclear),correct_extra=other,false_facts=incorrect,unverifiable=unclear,
                    quality_note=z["note"],language_quality=z["language"],semantic_redundancy=z["redundancy"],
                    coverage=len(have)/len(evidence))
            else:
                reviewrow=dict(quality_status="PENDING_IMAGE_PAIRED_REVIEW")
            results_events,m=get_lexical(detector,ids,target)
            new_events=results_events.keys()-original.keys()
            raw=r["raw_ids"]
            assert len(raw)==len(source)
            newly={k for k in new_events if k[0] in ("R1","R1_FUNCTION","R2","R3")}
            row.update(**m,**reviewrow,raw_changed_positions=sum(a!=b for a,b in zip(raw,source)),
                changed_outside_forming=sum(a!=b and i not in forming for i,(a,b) in enumerate(zip(raw,source))),
                introduced_lexical_events=len(newly),introduced_kinds=Counter(x[0] for x in newly),
                same_ids_as_Veto="B1" in old_arms and r["ids"]==old_arms["B1"]["ids"],
                same_ids_as_B3=r["ids"]==old_arms["B3"]["ids"],
                same_ids_as_B4=old_arms["B4"]["status"]=="COMPLETE" and r["ids"]==old_arms["B4"]["ids"],
                logical_nfe=r["logical_nfe"] if is_new else r["nfe"],extra_natural_writes=r["extra_natural_writes"],
                actual_new_forward=r["actual_new_branch_forward"] if is_new else 0,full_content_len=len(ids))
            if is_new:
                row.update({k:r[k] for k in ("restored_old","old_commit_forward","alternative_commit_forward","alternative_persisted",
                    "slot_position","slot_final_id","restriction","restriction_count","seconds","peak_reserved_mib")})
                for f in r["trace"]:
                    for diag in f["watch"]:
                        j=diag["position"]
                        trajectories.append(dict(case_id=tag,arm=arm,forward=f["forward"],position=j,
                             token_before=f["before"][j],token_after=f["after"][j],wrote=j in f["positions"],
                             accepted_budget=r["status"]=="COMPLETE",writes_this_forward=f["actual_natural_writes"],
                             extra_writes_this_forward=f["extra_natural_writes"],restriction=f["restriction"],
                             **{k:v for k,v in diag.items() if k!="position"}))
            results.append(row);review.append((row,text))
    csvout("pr4_revision_results.csv",results)
    csvout("pr4_revision_trajectory.csv",trajectories,fields=None if trajectories else ("case_id","arm","forward","position","status"))
    csvout("pr4_cost_report.csv",costs)
    render_review(plan,review)
    summary=dict(candidate_forward=sum(r["new_forward"] for r in costs if r["phase"]=="PR4_A_FPLUS1_PROBE"),
        revision_forward=sum(r["new_forward"] for r in costs if r["phase"].startswith("PR4_B")),
        measured={arm:sum(x["arm"]==arm and x["status"]=="COMPLETE" for x in results) for arm in ("C3","C4","C5")},
        quality_completed=sum(r["phase"]=="PR4_B" and r["status"]=="COMPLETE" and r["quality_status"]!="PENDING_IMAGE_PAIRED_REVIEW" for r in results))
    write(HERE/"pr4_summary.json",summary)
    return summary


def render_review(plan,review):
    output=['<!doctype html><meta charset="utf-8"><title>PR4 原图与候选审阅</title>',
            '<style>body{font:16px/1.6 system-ui;max-width:1200px;margin:2rem auto;padding:0 1rem}img{max-width:min(420px,94vw);max-height:370px}article{background:#f1f5f9;padding:.7rem;margin:1rem 0}td,th{border:1px solid #b6c0cb;padding:.35rem;vertical-align:top}table{border-collapse:collapse}pre{white-space:pre-wrap;font:inherit}.small{color:#455260}</style>',
            '<h1>PR4 真实原图、首次预测与最终输出</h1><p>候选概率为屏蔽前原始概率。局部虚拟文本是逐位置 Top-1 拼接。图像质审为助手定性判断，词面回环缺失单列。</p>']
    candidates=read_csv(HERE/"pr4_alternative_candidate_audit.csv")
    for fact in plan["facts"]:
        image=fact["image"].rsplit("/",1)[-1]
        if not (HERE/"images"/image).is_file():
            continue
        im=fact["image_id"]
        output+=[f'<h2>COCO {im}</h2><img src="images/{escape(image)}" alt="原图 {im}">',
            '<p class="small">冻结事实 '+escape('，'.join(f"{x['fact_id']} {x['proposition']}" for x in fact["frozen_reference"]))+'</p>',
            '<details open><summary>首次重预测 Top-10 与替代审阅</summary><table><tr><th>状态与排名</th><th>候选与原始概率</th><th>替换后的局部 Virtual</th><th>审阅</th></tr>']
        for r in candidates:
            if int(r["image_id"])!=im:
                continue
            cells=(r["case_id"]+"/"+r["arm"]+" · "+r["rank"],repr(r["candidate_str"])+f" · {float(r['original_p']):.8g}",
                   r["context_substituted"],f"{r['local_plausibility']} · {r['lexical_boundary']} · {r['semantic_note']}")
            output.append("<tr>"+"".join(f"<td>{escape(c)}</td>" for c in cells)+"</tr>")
        output.append("</table></details>")
        for row,text in review:
            if row["image_id"]!=im:
                continue
            h=row["case_id"]+"/"+row["arm"]
            attrs=("phase","target_status","quality_status","supported_frozen_ids","false_unique_facts","unverifiable_unique_facts",
                   "language_quality","semantic_redundancy","quality_note")
            notes=" · ".join(f"{k}={row.get(k,'MISSING')}" for k in attrs)
            output.append(f'<article><h3>{escape(h)}</h3><p>{escape(notes)}</p><pre>{escape(text)}</pre></article>')
    (HERE/"pr4_candidate_quality_review.html").write_text("\n".join(output))


if __name__=="__main__":
    print(compile_data())
