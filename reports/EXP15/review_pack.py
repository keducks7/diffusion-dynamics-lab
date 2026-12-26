"""Prepare image-conditioned proposal review without imputing correctness."""
import argparse
import csv
import json
from pathlib import Path
from html import escape

here=Path(__file__).resolve().parent
cli=argparse.ArgumentParser()
cli.add_argument('results',type=Path)
a=cli.parse_args()
panel={r['image_id']:r for r in json.loads((here/'frozen_dev.json').read_text())['cases']}
table=[]
body=['<!doctype html><meta charset="utf-8"><title>EXP15 visual facts</title>',
      '<style>body{font:16px system-ui;margin:2rem auto;max-width:980px} img{max-width:470px} p{white-space:pre-wrap}</style>',
      '<h1>EXP15 视觉事实候选审核</h1>']
with a.results.open() as f:
    rows=[json.loads(line) for line in f if line.strip()]
for i,case in panel.items():
    img=case['image_row']['image']
    body.append(f'<h2>{i}</h2><img src="../EXP4_EXP6_COCO100/images/{img}" alt="COCO {i}">')
    body.append('<p>'+escape('\n'.join(r['text'] for r in case['visible_clauses']))+'</p>')
    for row in rows:
        if row['image_id']!=i:continue
        body.append(f'<h3>{row["arm"]}</h3><p>'+escape(row['text'])+'</p>')
        for rank,text in enumerate(row['candidates'],1):
            table.append(dict(image_id=i,arm=row['arm'],candidate_rank=rank,candidate=text,
              visual_support='PENDING',novelty='PENDING',relevance='PENDING',
              span_compatibility='PENDING',echo='PENDING',frozen_candidate_selection='PENDING'))
if table:
    with (here/'b_candidate_review_queue.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
(here/'b_visual_review.html').write_text('\n'.join(body))
