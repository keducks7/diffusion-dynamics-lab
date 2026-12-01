"""PR1 archive readers and atomic outputs."""
from collections import defaultdict
from hashlib import sha256
import csv
import gzip
import json
from pathlib import Path
from statistics import mean

HERE=Path(__file__).resolve().parent
PR0=HERE.parent/"PR0"
LAYERS=(8,16,24,31)
KINDS=("R1","R2","R3")
MASK=126336
EOT=126348
SPECIAL={126080,126081,126336,126346,126347,126348}
MISSING="MISSING"


def rows(file):
    with file.open() as stream:
        yield from csv.DictReader(stream)


def read(file):
    if file.suffix==".gz":
        with gzip.open(file,"rt") as f:
            return json.load(f)
    return json.loads(file.read_text())


def save(name,data):
    dest=HERE/name
    tmp=dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    tmp.replace(dest)


def table(name,data,fields=None):
    dest=HERE/name
    tmp=dest.with_suffix(".tmp")
    if fields is None:
        fields=list(dict.fromkeys(k for r in data for k in r)) or ["status"]
    with tmp.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        for r in data:
            writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list,tuple)) else v
                             if v is not None else MISSING for k,v in r.items()})
    tmp.replace(dest)


def digest(path):
    with path.open("rb") as f:
        h=sha256()
        for block in iter(lambda:f.read(2**20),b""):
            h.update(block)
    return h.hexdigest()


def avg(seq):
    finite=[v for v in seq if v is not None]
    return mean(finite) if finite else None


def get_events():
    clean=defaultdict(list); bad=set()
    for r in rows(PR0/"pr0_repetition_formation_timeline.csv"):
        path=r["path"]
        if r["kind"]==MISSING:
            bad.add(path)
            continue
        r.update(first=json.loads(r["first"]),second=json.loads(r["second"]),words=json.loads(r["words"]),
                 form=int(r["first_native_word_boundary_visible"]),full_commit=int(r["first_native_full_commit"]),
                 image_id=int(r["image_id"]),L=int(r["L"]),S=int(r["S"]))
        clean[path].append(r)
    return clean,bad


def load_predictions():
    by_path=defaultdict(lambda:defaultdict(dict))
    for r in rows(PR0/"pr0_prediction_entropy.csv"):
        raw=r
        def value(k):
            v=raw[k]
            return None if v in ("",MISSING) else float(v)
        topids=json.loads(r["top_ids"])
        probs=json.loads(r["top_probs"])
        change=value("delta_entropy")
        row=dict(pos=int(r["pos"]),prediction=int(r["native_top1"]),top_ids=topids,top_probs=probs,entropy=value("entropy"),
                 confidence=probs[0],margin_logit=value("margin_logit"),margin_probability=value("margin_probability"),
                 delta_entropy_pr0=change,entropy_decrease=-change if change is not None else None,
                 confidence_change=value("delta_conf"),temporal_js=value("temporal_js"),planned=r["planned"]=="True",
                 active=r["active_before_eot"]=="True",mask_fraction=float(r["mask_fraction"]),
                 commit=int(r["commit_forward"]) if r["commit_forward"].isdigit() else None,
                 changed=None if r["top1_changed"] in ("",MISSING) else r["top1_changed"]=="True",
                 native_conf=value("native_commit_confidence"),image_id=int(r["image_id"]),L=int(r["L"]),S=int(r["S"]))
        by_path[r["path"]][int(r["forward"])][row["pos"]]=row
    for z in by_path.values():
        preceding={}
        for f,qs in sorted(z.items()):
            for q,d in qs.items():
                last=preceding.get(q)
                d["candidate_persistence"]=last["candidate_persistence"]+1 if last and last["prediction"]==d["prediction"] else 1
            preceding=qs
    assert len(by_path)==40
    return by_path
