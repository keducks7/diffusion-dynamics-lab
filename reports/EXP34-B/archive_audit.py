"""Index compatible historical attention rows without upsampling sparse archives."""
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
from statistics import mean

HERE=Path(__file__).resolve().parent
REPORTS=HERE.parent

def records(p):
    op=gzip.open if p.suffix==".gz" else open
    with op(p,"rt") as f:
        yield from map(json.loads,f)

def csv_out(p, rows):
    if not rows:
        return
    with p.open("w",newline="") as f:
        writer=csv.DictWriter(f,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def mean_valid(values):
    data=[v for v in values if v is not None]
    return mean(data) if data else None

def main():
    panel=json.loads((HERE/"panel.json").read_text())
    history={x["image_id"]:x for x in next(records(REPORTS/"EXP25-B/evidence/native_archive/C6_history.json.gz"))}
    old=REPORTS/"EXP4_EXP6_COCO100/events"
    first26=REPORTS/"EXP26/evidence/attempt1_26/raw.jsonl"
    probe26=defaultdict(dict)
    for r in records(first26):
        if r.get("phase")=="attention" and r["state"]=="MASK":
            probe26[r["image_id"]][r["forward"],r["query"],r["layer"]]=r
    probe29=defaultdict(dict)
    for r in records(REPORTS/"EXP29/evidence/attempt1_a/results.jsonl.gz"):
        if r["kind"]=="A_QUERY" and r["arm"] in ("A","REFERENCE"):
            for m in r["measures"]:
                if m["mask"]:
                    probe29[r["image_id"]][r["step"],r["query"],m["layer"]]=dict(m,state_sha=r["state_sha"])
    rows, pair_values, source_states = [],[],set()
    stages=defaultdict(list)
    for r in panel:
        image=r["image_id"]
        archive=old/f"{image}.gz"
        legacy={}
        if r["historic"] and archive.exists():
            doc=next(records(archive))
            n=history[image]
            assert n["original_sha256"]==r["archive_sha"]
            for a in doc["attention"]:
                if a["state"]!="MASK":
                    continue
                t,q=a["t"],a["q"]
                fr=n["frames"][t-1]
                # Match the historical state by its real pre-Forward MASK and, if
                # archived, its observer probability before using attention.
                if fr["before"][q]!=126336:
                    continue
                w=next((x for x in doc["uncertainty"] if x["t"]==t and x["q"]==q),None)
                cp=dict(fr["p"]).get(q)
                if not w or w["p_max"] is None or cp is None or abs(cp-w["p_max"])>1e-5:
                    continue
                legacy[t,q,a["layer"]]=(a,cp)
        for s in r["states"]:
            t=s["step"]
            qs={q for task in s["tasks"] for q in task["q"]}
            available=defaultdict(set)
            for k,task in enumerate(s["tasks"]):
                for q in task["q"]:
                    for layer in (8,16,24,31):
                        src, visual, entropy, body, prompt, masks, ref, drift, p_top1 = (
                            None,None,None,None,None,None,None,None,None)
                        if (t,q,layer) in legacy:
                            head,p_top1=legacy[t,q,layer]
                            src="EXP4_EXP6_SAME_LEGACY_MASK"
                            visual=head["mass"]
                            entropy=head["visual_entropy"]
                            drift=head["drift"]
                        elif (t,q,layer) in probe26[image]:
                            head=probe26[image][t,q,layer]
                            src="EXP26_VALIDATED_NATIVE_MASK"
                            visual=head["mass"]
                            entropy=head["visual_entropy"]
                            drift=head["drift"]
                            body,prompt,masks=(head["region_mass"][key] for key in ("committed","prompt","mask"))
                            # The EXP26 reference was case-specific. Keep it apart
                            # from the exact reference chosen for this event.
                        elif (t,q,layer) in probe29[image] and probe29[image][t,q,layer]["state_sha"]==s["sha"]:
                            head=probe29[image][t,q,layer]
                            src="EXP29_NATIVE_HEAD_MEAN"
                            for stage in task["stages"]:
                                stages[image,task["id"],task["role"],stage,layer,src].append((head["visual_before"],head["text_after"]))
                            available[src].add(q)
                            continue
                        if src is None:
                            continue
                        available[src].add(q)
                        for stage in task["stages"]:
                            stages[image,task["id"],task["role"],stage,layer,src].append((mean_valid(visual),None))
                        for h,v in enumerate(visual):
                            pair_values.append(dict(image=image,step=t,query=q,event=task["id"],role=task["role"],
                                stages="|".join(task["stages"]),layer=layer,head=h,source=src,
                                visual_mass=v,entropy=entropy[h],top1_p=p_top1,
                                visual_js_previous=(drift[h] if len(drift)>h else None),
                                exp26_committed=(body[h] if body else None),
                                exp26_prompt=(prompt[h] if prompt else None),
                                exp26_other_mask=(masks[h] if masks else None)))
            for src, count in available.items():
                source_states.add((image,t,src))
            rows.append(dict(image=image,step=t,state_sha=s["sha"],planned_queries=len(qs),
                legacy_compatible=len(available["EXP4_EXP6_SAME_LEGACY_MASK"]),
                exp26_compatible=len(available["EXP26_VALIDATED_NATIVE_MASK"]),
                exp29_headmean_compatible=len(available["EXP29_NATIVE_HEAD_MEAN"])))
    csv_out(HERE/"historical_coverage.csv",rows)
    csv_out(HERE/"historical_stage_queries.csv",[
        dict(image=i,event=e,role=r,stage=s,layer=l,source=source,queries=len(z),
             visual_mass=mean_valid([v[0] for v in z]),text_mass=mean_valid([v[1] for v in z]))
        for (i,e,r,s,l,source),z in sorted(stages.items())])
    with gzip.open(HERE/"historical_per_head.jsonl.gz","wt") as f:
        for r in pair_values:
            f.write(json.dumps(r,separators=(",",":"))+"\n")
    totals={}
    for label,key in [("EXP4_EXP6","legacy_compatible"),("EXP26","exp26_compatible"),("EXP29","exp29_headmean_compatible")]:
        found=[r for r in rows if r[key]]
        totals[label]=dict(images=len({r["image"] for r in found}),states=len(found),
                           observed_unique_queries=sum(r[key] for r in found))
    (HERE/"historical_coverage.json").write_text(json.dumps(totals,indent=2)+"\n")
    print(totals)

if __name__=="__main__":
    main()
