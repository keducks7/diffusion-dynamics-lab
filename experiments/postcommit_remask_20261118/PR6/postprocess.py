"""Finalize CPU evidence immediately after the launched PR6 worker stops."""
from collections import defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import time

HERE=Path(__file__).resolve().parent
KINDS=("R1","R1_FUNCTION","R2","R3","PARTIAL_PHRASE")
MASK=126336


def dump(path, data):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n")
    tmp.replace(path)


def csvout(path, rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fields)
        w.writeheader()
        w.writerows(rows)


def read(path):
    with gzip.open(path,"rt") as f:
        return json.load(f)


def known(r,k):
    e=r["events"].get(k,0)
    return e or (None if r["unaligned_ranges"] else 0)


def same_writes(left,right):
    return [len(f["actual_writes"]) for f in left["trace"]]==[len(f["actual_writes"]) for f in right["trace"]]


def verify(r,c):
    if r["arm"]=="B0":
        assert r["parity"] and r["ids"]==c["ids"] and r["nfe"]==c["NFE"]
    x=[MASK]*c["L"]
    assert len(r["trace"])==r["nfe"]
    for f,t in enumerate(r["trace"],1):
        assert t["forward"]==f and t["real"]==x
        selected=t["planned_positions"]
        assert len(selected)==len(set(selected))==len(t["original_planned_positions"])
        nx=x.copy()
        for j in selected:
            nx[j]=t["virtual"][j]
        assert nx==t["after"]
        x=nx


def main():
    statefile=HERE/"dispatch.json"
    deadline=time.monotonic()+8*3600
    while True:
        state=json.loads(statefile.read_text())
        if state["status"] in ("COMPLETE","FAILED_PRESERVED","WAIT_WINDOW_EXPIRED"):break
        if time.monotonic()>deadline or not (Path("/proc")/str(state["pid"])/"cmdline").exists():
            state=dict(state,status="NO_LIVE_DISPATCH_OR_TIMEOUT")
            break
        time.sleep(15)
    plan=json.loads((HERE/"run_plan.json").read_text())
    raw=HERE/"worker_results"
    out=HERE/"cpu_final"
    out.mkdir(exist_ok=False)
    arm_rows=[]; pairs=[]; run_review={}
    for c in plan["cells"]:
        perf={}
        path=c["path"]
        for arm in plan["arms"]:
            file=raw/f"{path}_{arm}.json.gz"
            if file.exists():
                r=read(file)
                verify(r,c)
                perf[arm]=r
                arm_rows.append(dict(path=path,L=c["L"],S=c["S"],image_id=r["image_id"],arm=arm,status=r["status"],nfe=r["nfe"],
                    output_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                    peak_reserved_mib=r["peak_reserved_mib"],seconds=r["seconds"],selector_seconds=r["selection_seconds"],
                    **{k:known(r,k) for k in KINDS}))
            else:
                arm_rows.append(dict(path=path,L=c["L"],S=c["S"],image_id=c["image"]["image_id"],arm=arm,status="NO_SAVED_RESULT"))
        if "B0" not in perf:
            continue
        native=perf["B0"]
        for name,trial in perf.items():
            if name=="B0":continue
            r=dict(path=path,L=c["L"],S=c["S"],image_id=trial["image_id"],arm=name,
                comparable_with_native=trial["status"]=="COMPLETE" and same_writes(native,trial),
                native_ids_equal=native["ids"]==trial["ids"],actual_writes_equal=same_writes(native,trial))
            for k in KINDS:
                a,b=known(native,k),known(trial,k)
                r[f"{k}_native"]=a;r[f"{k}_arm"]=b
                r[f"{k}_delta"]=b-a if a is not None and b is not None else None
            if name.startswith("B3") and name[3:] in perf:
                target=perf[name[3:]]
                sc=[f["adjusted_candidates"] for f in trial["trace"]]
                r.update(reference=name[3:],budget_reference_writes_equal=same_writes(target,trial),
                         unmatched_adjustment_frames=sum(s["match_count_exact"] is False for s in sc),
                         aggregate_abs_rank_loss_gap=sum(abs(s["confidence_rank_loss"]-s["matched_reference_rank_loss"]) for s in sc))
            pairs.append(r)
            if not r["native_ids_equal"]:
                k=trial["image_id"],tuple(trial["ids"])
                run_review.setdefault(k,dict(image_id=trial["image_id"],image=c["image"]["image"],text=trial["text"],examples=[]))
                run_review[k]["examples"].append(dict(path=path,arm=name,native_text=native["text"]))
    if state["status"]=="COMPLETE":
        assert len(arm_rows)==120 and sum(r["status"]!="NO_SAVED_RESULT" for r in arm_rows)==120
    csvout(out/"generation_verified.csv",arm_rows)
    if pairs:csvout(out/"paired_lexical_comparisons.csv",pairs)
    with (out/"quality_changed_outputs.jsonl").open("w") as f:
        for r in run_review.values():f.write(json.dumps(r,ensure_ascii=False)+"\n")
    dump(out/"final.json",dict(dispatch=state,paths=len(plan["cells"]),verified_arms=sum("nfe" in r for r in arm_rows),
        measured_forward=sum(r.get("nfe",0) for r in arm_rows),review_changed_unique_outputs=len(run_review),
        quality_status="PENDING_IMAGE_TEXT_REVIEW" if run_review else "NO_CHANGED_OUTPUT_REVIEW_NEEDED",
        PR6_D="NOT_RUN"))


if __name__=="__main__":
    main()
