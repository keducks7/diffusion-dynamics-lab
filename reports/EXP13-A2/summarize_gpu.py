"""Summarize measured GPU branches and expose changed text for semantic review."""
import argparse
import csv
import difflib
import json
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'EXP13-A'))
from build import content_metrics, rows

p=argparse.ArgumentParser()
p.add_argument('output',type=Path)
p.add_argument('results',nargs='+',type=Path)
args=p.parse_args()
records=[row for path in args.results for row in rows(path)]
native={r['image_id']:r for r in rows(HERE.parent/'EXP13-A/native_projection.jsonl.gz')}
table=[]
for r in records:
    i=r['image_id']
    text=r.get('text','')
    changes=[line for line in difflib.ndiff(native[i]['text'].split('. '),text.split('. ')) if line.startswith(('- ','+ '))] if text else []
    metrics=content_metrics(text) if r['status']=='MEASURED' else {}
    trace=r.get('trace',[])
    table.append(dict(image_id=i,arm=r['arm'],hold=r['hold'],status=r['status'],nfe=r['nfe'],
                      mask_count=r.get('mask_count'),eot=r.get('eot'),exact_full_ids=r.get('exact_full_ids'),
                      exact_target_ids=r.get('exact_target_ids'),R1=metrics.get('R1'),R2=metrics.get('R2'),
                      R3_project_lexical=metrics.get('R3'),
                      blocked_planned=sum(len(t['blocked_planned']) for t in trace),
                      fallbacks=sum(t['fallback'] for t in trace),peak_reserved_mib=r.get('peak_reserved_mib'),
                      latency_s=r.get('latency_s'),changes=' | '.join(changes)))
with args.output.open('w',newline='') as f:
    out=csv.DictWriter(f,fieldnames=list(table[0]))
    out.writeheader()
    out.writerows(table)
