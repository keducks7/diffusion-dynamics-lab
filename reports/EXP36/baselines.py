"""Rebuild exact A/B input states by applying only their recorded writes."""
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"EXP34-B"))
from freeze import native,read_archive,sha_state


def parts(raw,scope,old):
    return {j:dict(position=j,old_id=old[j],
                  old_p=raw.probability.get(j) if raw.virtual[j]==old[j] else None,
                  top1=raw.virtual[j],top1_p=raw.probability.get(j),
                  old_rank=1 if raw.virtual[j]==old[j] else None,
                  cross_frame_source="NATIVE_ARCHIVE_TOP1") for j in scope}


def main():
    panel=json.loads((HERE/"panel.json").read_text())
    archived=defaultdict(list)
    for r in native.read_jsonl(HERE/"exp35_AB_archive.jsonl.gz"):
        archived[r["image_id"]].append(r)
    with gzip.open(native.ARCHIVE/"C6_history.json.gz","rt") as f:
        legacy={str(x["image_id"]):x for x in json.load(f)}
    audit={r["image_id"]:r for r in csv.DictReader((HERE.parent/"EXP34-A/archive_validation.csv").open()) if r["panel"]=="COCO500"}
    out=[]
    capped=[]
    for im in panel["images"]:
        i=im["image_id"]
        n=read_archive(audit[str(i)],legacy)
        fs=list(native.read_frames(n))
        index={(f.block,tuple(f.before)):f for f in fs}
        cases={r["case_id"]:r for r in im["cases"]}
        for arch in archived[i]:
            c=cases[arch["case"]]
            trigger=fs[c["trigger"]-1]
            x=trigger.before.copy()
            for j,v in trigger.written.items():
                x[j]=v
            assert sha_state(x)==c["next_sha"]
            rows=[]
            at_cap=None
            old=dict(zip(c["span"],c["predicted_ids"],strict=True))
            for orig in arch["trace"]:
                u,lo=orig["step"],orig["block"]
                target=[j for j in old if x[j]==native.MASK]
                frame=index.get((lo,tuple(x)))
                write=orig["writes"]
                data=parts(frame,target,old) if frame else {}
                for d in orig.get("candidates") or []:
                    j=d["position"]
                    data[j]=dict(position=j,old_id=d["old_id"],old_p=d["old_p"],top1=d["top5"][0],
                                 top1_p=d["top5_p"][0],old_rank=d["old_rank"],cross_frame_source="MEASURED_EXP35")
                rows.append(dict(step=u,block=lo,state_sha=sha_state(x),target_masks_before=target,
                                 writes=write,target_writes=[[j,v] for j,v in write if j in old],
                                 predictions=list(data.values())))
                for j,v in write:
                    assert x[j]==native.MASK
                    x[j]=v
                if u==n["nfe"]:
                    at_cap=x.copy()
            assert x==n["raw_ids"]  # Both A and B were independently verified to restore the full IDs.
            if arch["arm"]=="GLOBAL":
                endpoint=at_cap if at_cap is not None else x
                stop=endpoint.index(native.EOT) if native.EOT in endpoint else 256
                capped.append(dict(case=arch["case"],image_id=i,raw_B_logical_nfe=arch["total_nfe"],native_cap=n["nfe"],
                                   at_cap_body_masks=endpoint[:stop].count(native.MASK),
                                   at_cap_exact_native=endpoint==n["raw_ids"]))
            out.append(dict(case=arch["case"],arm="A" if arch["arm"]=="NATIVE" else "B",
                            image_id=i,trace=rows))
    assert len(out)==230
    with gzip.open(HERE/"AB_timeline.jsonl.gz","wt",compresslevel=4) as f:
        for r in out:
            f.write(json.dumps(r,separators=(",",":"))+"\n")
    with (HERE/"B_at_native_cap.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,list(capped[0]))
        w.writeheader()
        w.writerows(capped)
    print("Reconstructed",len(out),"original comparator trajectories.")

if __name__=="__main__":
    main()
