import csv
import gzip
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MISSING = "MISSING"


def readdata(name):
    p = ROOT / name
    with (gzip.open(p, "rt") if p.suffix == ".gz" else p.open()) as stream:
        return json.load(stream)


def jsonlines(name):
    with (ROOT / name).open() as stream:
        yield from map(json.loads,stream)


def rows(name):
    with (ROOT / name).open() as stream:
        yield from csv.DictReader(stream)


def digest(name):
    return hashlib.sha256((ROOT / name).read_bytes()).hexdigest()


def write_csv(name, records):
    records = list(records)
    fields = list(dict.fromkeys(key for record in records for key in record))
    assert fields, name
    with (HERE / name).open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fields,restval=MISSING)
        writer.writeheader()
        for record in records:
            writer.writerow({key:json.dumps(value,ensure_ascii=False,separators=(",",":"))
                             if isinstance(value,(list,dict)) else MISSING if value is None else value
                             for key,value in record.items()})


def write_json(name, value):
    (HERE / name).write_text(json.dumps(value,indent=2,ensure_ascii=False)+"\n")


def safe_mean(values):
    values = [v for v in values if v is not None]
    return sum(values)/len(values) if values else None
