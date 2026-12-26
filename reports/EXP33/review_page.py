"""Build an image-linked audit page from accepted paths and optional manual labels."""
from collections import defaultdict
import csv
import gzip
from html import escape
import json
import os
from pathlib import Path

here=Path(__file__).resolve().parent
source=here.parent/'resource_changes/visual_prefix_20261117/llavabench_verified_source'
full=(here/'question_results.csv').exists()
results=here if full else here/'progress'

def csv_data(path,delimiter=','):
    with path.open() as stream:
        return list(csv.DictReader(stream,delimiter=delimiter))

def display(candidate):
    return escape(str(candidate))

references={r['question_id']:r for r in map(json.loads,(source/'answers_gpt4.jsonl').read_text().splitlines())}
items=csv_data(results/'question_results.csv')
events=defaultdict(list)
for row in csv_data(results/'r3_event_timeline.csv'):
    events[row['question_id']].append(row)
candidates=defaultdict(list)
with gzip.open(results/'online_candidates.jsonl.gz','rt') as f:
    for row in map(json.loads,f):
        if row['status']=='TRANSIENT_R3':
            candidates[str(row['question_id'])].append(row)
manual=defaultdict(list)
if (here/'semantic_review.tsv').exists():
    for row in csv_data(here/'semantic_review.tsv','\t'):
        manual[row['question_id']].append(row)
records=[]
for q in items:
    qid=q['question_id']
    file=source/'images'/q['image']
    img=escape(os.path.relpath(file,results))
    reference=references[int(qid)]
    stored=reference.get('text',reference.get('answer',''))
    groups=[]
    for event in events[qid]:
        groups.append(
            f"<li>{display(event['target_text'])} "
            f"<small>参考完成 F{display(event['reference_complete'])} · Virtual F{display(event['first_complete_virtual'])} "
            f"· 实际首写 F{display(event['first_actual'])} · 写完 F{display(event['target_complete'])} "
            f"· 靶段单步最大写入 {display(event['max_target_parallel'])}</small></li>")
    transient=sorted(candidates[qid],key=lambda c:-c['n_steps'])[:4]
    for event in transient:
        groups.append(f"<li>暂时词面候选 {display(event['target_text'])} "
                      f"<small>F{event['first']}–{event['last']}，终态同坐标／签名未命中</small></li>")
    labels=''.join(f"<p>{display(r['label'])} · {display(r['evidence'])}</p>" for r in manual[qid])
    records.append(f"""<article><img src="{img}" loading="lazy" alt="题 {qid} 原图"><div>
    <h2>{qid} · {display(q['category'])}</h2><p>{display(q['question'])}</p>
    <p>实际 NFE {q['actual_nfe']} · 正文 {q['effective_tokens']} Token · 严格 R3 {q['R3']}</p>
    <pre>{display(q['answer'])}</pre><details><summary>数据集参考回答</summary><pre>{display(stored)}</pre></details>
    <ul>{''.join(groups)}</ul>{labels}
    </div></article>""")
status="完整面板" if full else f"进行中，仅 {len(items)}/60 条归档通过回放"
(results/'case_review.html').write_text(f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>EXP33 图文复核</title><style>
body{{margin:24px auto;max-width:1200px;padding:0 18px;font:16px system-ui;color:#18282f}}
article{{display:grid;grid-template-columns:minmax(180px,310px) 1fr;gap:20px;padding:20px 0;border-top:1px solid #b5c5cb}}
img{{width:100%;max-height:450px;object-fit:contain}} pre{{white-space:pre-wrap;font:inherit}}
small{{color:#435464}} @media(max-width:700px){{article{{grid-template-columns:1fr}}}}
</style><h1>EXP33 图文复核</h1><p>{status}。参考回答只用于离线复核，官方 Judge 待评。</p>
{''.join(records)}</html>\n""")
