"""Only identical EXP25-B R3 spans, with image as the pairing unit."""
import ast
import csv,gzip,json,sys
from collections import defaultdict
from pathlib import Path
from statistics import mean
H=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(H/'EXP25-B'))
from replay import tables
from summarize import mean_diff
with (H/'EXP25-B/paired_events.csv').open() as f:
    panel={(int(r['image_id']),tuple(ast.literal_eval(r['target_positions']))) for r in csv.DictReader(f)}
keys=defaultdict(dict)
with gzip.open(H/'EXP25-C/event_signals.jsonl.gz','rt') as f:
    for r in map(json.loads,f):
        k=(r['image_id'],tuple(r['span']))
        if r['kind']=='later_R3_copy' and k in panel:
            keys[k,r['anchor'],r['offset']][r['config']]=r
stats=defaultdict(list)
for ((i,span),stage,offset),pair in keys.items():
    if len(pair)!=2:continue
    for m in ('confidence','entropy','agreement','target_writes','written_confidence','written_entropy'):
        a,b=[pair[c][m] for c in ('C6','C7')]
        if a is not None and b is not None:stats[stage,offset,m].append((i,b-a))
out=[]
for (stage,offset,metric),x in sorted(stats.items()):
    n,d,lo,hi=mean_diff(x)
    out.append(dict(stage=stage,offset=offset,metric=metric,events=len(x),images=n,delta_080_minus_090=d,ci_low=lo,ci_high=hi))
tables(H/'EXP25-C/paired_signals.csv',out)
