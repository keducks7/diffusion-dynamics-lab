"""Data contracts shared by preparation, generation and offline analysis."""
import csv
import gzip
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
REPO = STUDY.parents[1]
MASK, EOT = 126336, 126348
BANNED = {MASK, 126081, 126080, 126346, 126347}
PROTOCOL = json.loads((HERE / "protocol.json").read_text())
MATRIX = PROTOCOL["matrix"]
PROMPT = "Please describe the image in detail."


def open_text(path, mode="r"):
    path = Path(path)
    return gzip.open(path, mode+"t", encoding="utf-8") if path.suffix==".gz" else path.open(mode, encoding="utf-8")


def read(path):
    with open_text(path) as stream:
        return json.load(stream)


def rows(path):
    with open_text(path) as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def append(stream, item):
    stream.write(json.dumps(item, ensure_ascii=False, allow_nan=False, separators=(",", ":"))+"\n")


def save(path, value):
    path = Path(path)
    tmp = path.with_name(path.stem+".tmp"+path.suffix)
    with open_text(tmp, "w") as stream:
        append(stream, value)
    tmp.replace(path)


def table(path, items):
    items = list(items)
    keys = list(dict.fromkeys(k for row in items for k in row)) or ["status"]
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, keys)
        writer.writeheader()
        for item in items:
            writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict,tuple)) else v
                             for k,v in item.items()})


def sha(path):
    d = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for buf in iter(lambda: stream.read(1024*1024), b""):
            d.update(buf)
    return d.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",", ":")).encode()).hexdigest()


def committed(frame):
    before, after = frame["before"], frame["after"]
    return [(i, token) for i,token in enumerate(after) if before[i] == MASK and token != MASK]


def normalize_frame(frame):
    f = dict(frame)
    f["writes"] = committed(f)
    f["predictions"] = f.get("predictions", [])
    if "virtual" in f:
        if len(f["virtual"])!=len(f["before"]):
            raise ValueError("Virtual length mismatch")
    else:
        f["virtual"] = None
    f.setdefault("planned", f["after"])
    return f


def validate_path(record):
    L = record["L"]
    trail = record["trace"]
    if not trail or len(trail)!=record["nfe"]:
        raise ValueError("NFE mismatch")
    before = [MASK]*L
    for i, f in enumerate(trail, 1):
        if f["forward"]!=i or f["before"]!=before or len(f["after"])!=L:
            raise ValueError("State chain mismatch")
        if any(a!=MASK and a!=b for a,b in zip(before,f["after"],strict=True)):
            raise ValueError("Committed token edited")
        before = f["after"]
    end = before.index(EOT) if EOT in before else L
    if record["raw_ids"]!=before or record["ids"]!=before[:end] or BANNED.intersection(record["ids"]):
        raise ValueError("Illegal returned sequence")
    return record
