"""Seal the original online cases and exact EXP35 comparator records."""
import csv
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
PREV=HERE.parent/"EXP35"
sys.path.insert(0,str(HERE.parent/"EXP34-B"))
from freeze import native,read_archive


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def write_z(path,rows):
    with gzip.open(path,"wt",compresslevel=3) as f:
        for r in rows:
            f.write(json.dumps(r,separators=(",",":"),ensure_ascii=False)+"\n")


def main():
    panel=json.loads((PREV/"panel.json").read_text())
    head=json.loads((PREV/"heads_frozen.json").read_text())
    manifest=json.loads((PREV/"manifest.json").read_text())
    assert sha(PREV/"panel.json")==manifest["hashes"]["panel.json"]
    assert sha(PREV/"heads_frozen.json")==manifest["hashes"]["heads_frozen.json"]
    images=[{**r,"cases":[c for c in r["cases"] if c["group"]=="precommit"]}
            for r in panel["images"] if r["split"]=="holdout"]
    assert len(images)==36 and all(r["cases"] for r in images)
    assert all(not c["rewind"] for r in images for c in r["cases"])
    labels={r["case_id"]:r for r in csv.DictReader((PREV/"eligibility_audit.csv").open()) if r["eligible"]=="True"}
    cases={c["case_id"]:c for r in images for c in r["cases"]}
    assert Counter(labels[k]["outcome"] for k in cases)=={"PERSISTENT_R3":106,"TRANSIENT_R3":9}
    expected={"GLOBAL":"C","VISUAL":"D","RAW_RANDOM_VISUAL":"E"}
    archive,first,artifacts=[],[],{}
    preview=[]
    with gzip.open(native.ARCHIVE/"C6_history.json.gz","rt") as f:
        legacy={str(x["image_id"]):x for x in json.load(f)}
    audit={r["image_id"]:r for r in csv.DictReader((HERE.parent/"EXP34-A/archive_validation.csv").open())
           if r["panel"]=="COCO500"}
    for image in images:
        i=image["image_id"]
        raw=read_archive(audit[str(i)],legacy)
        assert raw["nfe"]==image["native_nfe"]
        fs=list(native.read_frames(raw))
        for c in image["cases"]:
            block=c["next_block"]
            stop=next((f.step for f in fs[c["trigger"]:] if f.block!=block),len(fs)+1)
            exposures=sum(bool(set(c["span"])&f.eligible) for f in fs[c["trigger"]:stop-1])
            preview.append((c["case_id"],i,exposures,raw["nfe"]-c["trigger"]))
        path=PREV/"evidence/all"/f"{i}.jsonl.gz"
        artifacts[str(i)]=sha(path)
        with gzip.open(path,"rt") as f:
            for r in map(json.loads,f):
                if r["kind"]!="branch" or r["case"] not in cases:
                    continue
                assert r["native_nfe"]==image["native_nfe"]
                if r["arm"] in ("NATIVE","GLOBAL"):
                    assert r["status"]=="COMPLETE" and r["exact_native_ids"]
                    archive.append(r)
                if r["arm"] in expected:
                    fr=r["trace"][0]
                    c=cases[r["case"]]
                    assert fr["step"]==c["next_step"] and fr["source"]=="FORWARD"
                    first.append(dict(case=r["case"],arm=expected[r["arm"]],writes=fr["writes"],
                                      fallback=fr["fallback"],candidates=fr["candidates"]))
    assert len(archive)==230 and len(first)==345
    # Exercise sustained effects on two independently chosen legal states.
    # Rank by native opportunities only, with suffix length as a runtime tie-break.
    pilot=[]
    seen=set()
    for c,i,n,s in sorted(preview,key=lambda z:(-z[2],z[3],z[1],z[0])):
        if n>=3 and i not in seen and len(pilot)<2:
            pilot.append(c)
            seen.add(i)
    assert len(pilot)==2
    (HERE/"panel.json").write_text(json.dumps(dict(images=images,smoke=pilot),separators=(",",":"))+"\n")
    (HERE/"heads_frozen.json").write_bytes((PREV/"heads_frozen.json").read_bytes())
    write_z(HERE/"exp35_AB_archive.jsonl.gz",archive)
    write_z(HERE/"first_forward_witness.jsonl.gz",first)
    with (HERE/"case_labels.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,["case","image_id","outcome","focus_event","trigger","next_step","target_text","native_nfe"])
        w.writeheader()
        for owner in images:
            for c in owner["cases"]:
                l=labels[c["case_id"]]
                w.writerow(dict(case=c["case_id"],image_id=c["image_id"],outcome=l["outcome"],focus_event=l["focus_event"],
                                trigger=c["trigger"],next_step=c["next_step"],target_text=c["target_text"],native_nfe=owner["native_nfe"]))
    seals={f:sha(HERE/f) for f in ("panel.json","heads_frozen.json","first_forward_witness.jsonl.gz","exp35_AB_archive.jsonl.gz","case_labels.csv")}
    (HERE/"manifest.json").write_text(json.dumps(dict(experiment="EXP36",config=dict(L=256,B=32,S=256,tau=.90,temperature=0,cache=False),
         images=36,cases=115,new_branches=345,archived_branches=230,raw_EXP35_sha256=artifacts,hashes=seals,
         stop="first guided block closure or all targets committed, full suffix capped at the archived Native actual NFE",
         raised_logits=1.0,head_selection="EXP35 frozen V and same-layer V_random exactly",
         smoke_cases=pilot),indent=2)+"\n")
    print(dict(images=len(images),cases=len(cases),archived=len(archive),witnesses=len(first),pilot=pilot))

if __name__=="__main__":
    main()
