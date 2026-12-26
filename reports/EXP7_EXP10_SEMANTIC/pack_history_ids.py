import csv
import json
from pathlib import Path
root=Path(__file__).resolve().parents[2]
here=Path(__file__).resolve().parent
remote={}
for line in (here/'archive/final500_L512.jsonl').open():
    group=json.loads(line)
    remote[group['marker']['output']]=group['rows']
for record in csv.DictReader((here/'exp8/history.csv').open()):
    origin=record['raw_source']
    rows=remote.get(origin)
    if rows is None:
        rows=[json.loads(l) for l in (root/origin).open() if l.strip()]
    for row in rows:
        print(json.dumps([record['config'],row['image'],row['ids'],row['text']]))
