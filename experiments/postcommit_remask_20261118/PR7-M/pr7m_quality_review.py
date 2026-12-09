"""Local image/text review with development path labels hidden by default."""
import html
import json
import random
from collections import defaultdict

from common import HERE,ROOT,jsonlines,rows,readdata,write_json

h=html.escape
panel=readdata("PR7-M/pr7m_frozen_image_panel.json")
images={r["image_id"]:r["image"] for r in panel["fixed_granularity"]}
choices=[]
for r in jsonlines("E8/e8_length_generation.jsonl"):
    i=int(r["image_id"])
    if i in images and (r["L"],r["S"]) in ((64,16),(128,32),(256,64)):
        choices.append((f"Fixed4_{i}_L{r['L']}",i,r["text"]))
for r in rows("PR7-M/pr7m_top1_capacity_results.csv"):
    i,L=int(r["image_id"]),int(r["L"])
    if r["status"]=="COMPLETE":
        raw=readdata(f"PR3/gpu_evidence/L{L}/{i}_A1.json.gz" if L!=64 else f"PR7-M/gpu_evidence/worker_results/{i}_L64_Top1.json.gz")
        choices.append((r["path"],i,raw["text"]))
random.Random(710).shuffle(choices)
claims=defaultdict(list)
for row in jsonlines("PR7-M/pr7m_semantic_propositions.jsonl"):
    code=row.get("semantic_class")
    if code not in (None,"FIRST_OR_NONREDUNDANT"):
        claims[row["path"]].append((code,row["sentence"]))
cards=[]
key={}
for k,(path,i,caption) in enumerate(choices,1):
    label=f"M{k:02d}"
    key[label]=dict(path=path,image_id=i)
    marked="".join(f"<li><b>{h(code)}</b> {h(note)}</li>" for code,note in claims[path])
    cards.append(f'<article><h2>{label} · COCO {i}</h2><img loading="lazy" src="../PR6/images/{images[i]}" alt="COCO {i}">'
                 f'<p>{h(caption)}</p><ul>{marked}</ul><details><summary>归档配置</summary>{h(path)}</details></article>')
(HERE/"pr7m_quality_review.html").write_text(
    '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>PR7-M 图文审阅</title>'
    '<style>body{max-width:70rem;margin:auto;padding:2rem;font:16px/1.6 system-ui;color:#222}'
    'img{max-width:min(28rem,100%)} p{white-space:pre-wrap}article{padding:1rem 0;border-bottom:1px solid #ddd}</style>'
    '<h1>PR7-M 原图与完整输出</h1><p>固定顺序编号。审阅由助手完成。历史标注的 A/B 可能无法细分；'
    '旧 Top1 的图文标注只展示已核对的见证，无法用于推算完整语义复述比例。</p>'
    + "".join(cards) + "</html>")
write_json("quality_review_key.json",key)
