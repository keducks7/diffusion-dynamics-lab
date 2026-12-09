"""Replay the archived pre-commitment views and seal the fixed PR6 inputs."""
import collections
import csv
import gzip
import hashlib
import json
from pathlib import Path
import shutil
from statistics import mean
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"PR2"))
from virtual import Detector, MASK, EOT

CONFIG={(128,32),(256,32),(256,64)}
KINDS=("R1","R1_FUNCTION","R2","R3","PARTIAL_PHRASE")

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def csvrows(path):
    with path.open() as f:yield from csv.DictReader(f)

def writecsv(name,rows):
    rows=list(rows)
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with (HERE/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fields)
        w.writeheader();w.writerows(rows)

def keyid(k):
    return hashlib.sha256(json.dumps(k,ensure_ascii=False).encode()).hexdigest()[:24]

def renderid(e):
    return (e["kind"],tuple(json.loads(e["words"])),tuple(json.loads(e["first"])),tuple(json.loads(e["second"])))

def applies(row):
    return int(row["L"]) and row["policy"]=="fixed" and (int(row["L"]),int(row["S"])) in CONFIG

def aggregate(rows,keys):
    groups=collections.defaultdict(list)
    for r in rows:groups[tuple(r[k] for k in keys)].append(r)
    return groups

def main():
    data=ROOT/"PR2"
    seed=json.loads((data/"threshold_plan.json").read_text())
    tokenizer=ROOT.parents[1]/"server22938_backup_20261107/payload/models/LLaDA-V/tokenizer.json"
    detector=Detector(tokenizer,seed["tokenizer_sha256"])
    ev_lookup={(r["path"],renderid(r)):r for r in csvrows(data/"pr2_virtual_repetition_events.csv") if applies(r)}
    hist={(r["path"],int(r["position"])):r for r in csvrows(data/"pr2_historical_commitment_risk.csv") if applies(r)}
    by_path=collections.defaultdict(list)
    planned_rows=[]; virtual_rows=[]; requested=collections.defaultdict(list)
    with (data/"pr2_virtual_sequence_timeline.jsonl").open() as f:
        for line in f:
            r=json.loads(line)
            if not applies(r):continue
            by_path[r["path"]].append(r)
            fwd=r["forward"]
            observed={}
            checks={}
            for view in ("real","virtual","planned"):
                values=r[view]
                if view!="virtual" and EOT in values:
                    values=values[:values.index(EOT)]
                obs,bad,_,_=detector.run(tuple(values))
                observed[view]=obs;checks[view]=bad
                assert bad==r["invalid_"+view+"_runs"]
            real,virt,planned=(observed[k] for k in ("real","virtual","planned"))
            after=r["actual_after"]
            after_end=after.index(EOT) if EOT in after else len(after)
            next_state=detector.run(tuple(after[:after_end]))[0]
            meta={k:r[k] for k in ("path","image_id","L","S","forward")}
            for k in planned.keys()-real.keys():
                coords=set(k[2]+k[3])
                writes=coords.intersection(r["planned_positions"])
                assert all(r["real"][i]==MASK for i in writes)
                row=dict(**meta,kind=k[0],words=json.dumps(k[1],ensure_ascii=False),event=keyid(k),
                    target_coordinates=json.dumps([k[2],k[3]]),status="NEW_PLANNED" if writes else "BOUNDARY_ONLY",also_virtual=k in virt,
                    actual_formed=k in next_state,proposed_positions=json.dumps(sorted(writes)),
                    all_components_same_round=coords<=set(r["actual_writes"]),
                    inserted_entropy=mean(float(hist[r["path"],i]["entropy"]) for i in writes
                                     if (r["path"],i) in hist and int(hist[r["path"],i]["forward"])==fwd)
                       if writes and all((r["path"],i) in hist and int(hist[r["path"],i]["forward"])==fwd for i in writes) else None)
                planned_rows.append(row)
            for k,units in virt.items():
                coords=set(k[2]+k[3]);visible_eot=r["preexisting_eot"]
                if visible_eot is not None and max(coords)>=visible_eot:continue
                complete_words=[positions for side in units for _,positions in side]
                before=sum(all(r["real"][i]!=MASK for i in word) for word in complete_words)
                after=sum(all(r["planned"][i]!=MASK for i in word) for word in complete_words)
                key=keyid(k)
                category=("REAL_ALREADY" if k in real else "PLANNED_FULL" if k in planned else
                          "PLANNED_ADVANCES_COMPLETE_WORD" if after>before else "VIRTUAL_ONLY")
                ev=ev_lookup.get((r["path"],k),{})
                first=ev.get("first_active")
                row=dict(**meta,kind=k[0],event=key,category=category,formed_this_round=k in next_state and k not in real,
                         visible_words_before=before,visible_words_after=after,total_words=len(complete_words),
                         outcome=ev.get("category","UNKNOWN"),persistence=ev.get("active_virtual_occurrences"),
                         final=ev.get("T_final"),virtual_invalid_runs=len(checks["virtual"]))
                virtual_rows.append(row)
                if str(fwd)==first and ev.get("category") in ("SAME_ROUND","NEXT_1_4","LATER_THAN_4","DISAPPEARED"):
                    for i in coords:
                        if r["real"][i]==MASK:
                            requested[r["path"],fwd,i].append(row)
    entropy=[]
    for v in csvrows(ROOT/"PR0/pr0_prediction_entropy.csv"):
        ident=v["path"],int(v["forward"]),int(v["pos"])
        if ident not in requested or v["before"]!=str(MASK) or v["active_before_eot"]!="True":continue
        p=json.loads(v["top_probs"])[0]
        for slot in requested[ident]:
            entropy.append(dict(**{k:slot[k] for k in ("path","image_id","L","S","forward","kind","event","category","outcome","persistence")},
                position=ident[2],entropy=float(v["entropy"]),top1_p=p,margin_logit=float(v["margin_logit"]),
                confidence_bucket=min(19,int(p*20)),match_kind="FIRST_ACTIVE_MASK",
                entropy_band="LT_2_NAT" if float(v["entropy"])<2 else "GE_2_NAT"))
    pairs=[]
    for _,obs in aggregate(entropy,("image_id","path","forward","kind","confidence_bucket")).items():
        # Greedy unique position matching, no pairing a position with itself across overlapping events.
        unique={r["position"]:r for r in obs if r["outcome"]=="DISAPPEARED"}
        exposed={r["position"]:r for r in obs if r["outcome"]!="DISAPPEARED"}
        for pos,a in sorted(exposed.items()):
            ix=min((j for j in unique if j!=pos),key=lambda j:(abs(unique[j]["top1_p"]-a["top1_p"]),abs(j-pos),j),default=None)
            if ix is None:continue
            b=unique.pop(ix)
            if abs(a["top1_p"]-b["top1_p"])<=.05:
                pairs.append(dict(**{**a,"match_kind":"SAME_FORWARD_CONFIDENCE_MATCH"},
                    matched_disappeared_position=ix,matched_disappeared_entropy=b["entropy"],
                    entropy_delta=a["entropy"]-b["entropy"]))
    writecsv("pr6_planned_conflict_audit.csv",planned_rows)
    writecsv("pr6_virtual_risk_audit.csv",virtual_rows)
    writecsv("pr6_entropy_persistence.csv",entropy+pairs)
    summaries={}
    for k in KINDS:
        pl={ (r["path"],r["event"]):r for r in reversed(planned_rows) if r["kind"]==k}
        vv=[r for r in virtual_rows if r["kind"]==k and r["category"]!="REAL_ALREADY"]
        firstv={}
        for r in vv:firstv.setdefault((r["path"],r["event"]),r)
        stats=collections.Counter(r["outcome"] for r in firstv.values())
        change=[r for r in pairs if r["kind"]==k]
        imgs=aggregate(change,("image_id",))
        summaries[k]=dict(planned_events=len(pl),planned_images=len({r["image_id"] for r in pl.values()}),
           formed_same_round=sum(r["actual_formed"] for r in pl.values()),all_components_same_round=sum(r["all_components_same_round"] for r in pl.values()),
           virtual_events=len(firstv),virtual_images=len({r["image_id"] for r in firstv.values()}),
           virtual_formed=sum(stats[x] for x in ("SAME_ROUND","NEXT_1_4","LATER_THAN_4")),
           virtual_disappeared=stats["DISAPPEARED"],virtual_outcomes=dict(stats),
           advancing_positions=sum(r["category"]=="PLANNED_ADVANCES_COMPLETE_WORD" for r in vv),
           entropy_pairs=len(change),entropy_pairs_images=len(imgs),paired_entropy_delta=mean(mean(x["entropy_delta"] for x in y) for y in imgs.values()) if imgs else None)
    panel={r["image_id"]:r for r in seed["panel"]}
    cells=[]
    source=ROOT/"PR1/states.json.gz"
    with gzip.open(source,"rt") as f: archived=json.load(f)
    for path, frames in sorted(by_path.items()):
        a=frames[0]; e=archived[path]
        assert a["forward"]==1 and len(frames)==a["nfe"]
        end=frames[-1]["actual_after"].index(EOT) if EOT in frames[-1]["actual_after"] else a["L"]
        assert frames[-1]["actual_after"][:end]==e["ids"]
        image=panel[a["image_id"]]
        src=data/"images"/image["image"]
        assert sha(src)==image["image_sha256"]
        (HERE/"images").mkdir(exist_ok=True)
        shutil.copyfile(src,HERE/"images"/src.name)
        cells.append(dict(path=path,image=image,L=a["L"],S=a["S"],NFE=a["nfe"],source_sha256=sha(source),ids=e["ids"],
           trace=[{k:f[k] for k in ("real","virtual","planned_positions","actual_writes","actual_after")} for f in frames],
           prefill_sha=seed["f1"][str(a["L"])][str(a["image_id"])]["prefill_sha"]))
    assert len(cells)==24 and len(panel)==8
    plan={k:seed[k] for k in ("environment","source_lock","tokenizer_sha256","seed")}
    plan.update(cells=cells,arms=["B0","B1","B2","B3_B1","B3_B2"],temperature=0,bidirectional=True,
      ordinary_match="Per-path per-round adjustment count and rank loss logged from completed B1 or B2 before starting paired B3; no future tokens used to classify risk",
      fallback="Restore the lowest-rank available original candidates needed to fill a shortfall; if whole-word restoration cannot fill exact quota, restore original full plan")
    (HERE/"run_plan.json").write_text(json.dumps(plan,ensure_ascii=False,separators=(",",":"))+"\n")
    (HERE/"run_plan.sha256").write_text(sha(HERE/"run_plan.json")+"\n")
    (HERE/"archive_summary.json").write_text(json.dumps(dict(paths=len(by_path),frames=sum(map(len,by_path.values())),by_kind=summaries),indent=2)+"\n")


if __name__=="__main__":
    main()
