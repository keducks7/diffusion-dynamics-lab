"""Summarize the single-reviewer full-text inventory without treating mentions as independent images."""
import collections
import csv
import gzip
import hashlib
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
panel = json.loads((ROOT / "review_text_index.json").read_text())
reviews = list(csv.DictReader((ROOT / "output_review.csv").open()))
with gzip.open(ROOT / "paths.jsonl.gz", "rt") as archive:
    paths = [json.loads(line) for line in archive]
inventory = (ROOT / "atomic_inventory.txt").read_text().splitlines()
metrics = []
mentions = []
panels = []
for index, (line, sample, review) in enumerate(zip(inventory, panel, reviews, strict=True)):
    key, entries = line.split(" ", 1)
    assert int(key) == index and str(sample["image_id"]) == review["image_id"]
    path = paths[index]
    image_id = sample["image_id"]
    picture = f"images/COCO_val2014_{image_id:012d}.jpg"
    assert path["image_id"] == image_id and path["text"] == sample["text"]
    assert hashlib.sha256((ROOT / picture).read_bytes()).hexdigest() == path["image_sha256"]
    resolved = []
    counted = collections.Counter()
    prior = {}
    cursor = 0
    shown = []
    for sentence_id, (codes, sentence) in enumerate(zip(entries.split("|"), sample["sent"], strict=True)):
        start = sample["text"].index(sentence, cursor)
        cursor = start + len(sentence)
        facts = []
        for token in codes.split():
            if token.startswith("="):
                facts.extend(resolved[int(token[1:])])
            else:
                facts.append(token)
        resolved.append(facts)
        list_items = []
        for token in facts:
            tags = {"?": "unverifiable", "!": "contradicted", "^": "necessary", "–": "non_visual", "_": "unparsed"}
            status = tags.get(token[0], "supported")
            fact = token[1:] if token[0] in tags else token
            reference = prior.get(fact) if status in {"supported", "unverifiable", "contradicted"} else None
            row = dict(image_id=image_id, sentence=sentence_id, char_start=start, char_end=cursor,
                       context=sentence, fact=fact, visual_status=status, reference=reference,
                       novelty=("repeat" if reference is not None else "first") if status in {"supported", "unverifiable", "contradicted"} else None,
                       token_mapping="WITNESS_ONLY_SEPARATE_TABLE")
            if row["novelty"] == "first":
                prior[fact] = len(mentions)
            mentions.append(row)
            counted[status] += 1
            if reference is not None:
                counted[f"repeated_{status}"] += 1
            list_items.append(html.escape(f"{status} · {fact}" + (f" ↪ {reference}" if reference is not None else "")))
        shown.append("<p>" + html.escape(sentence) + "<br><small>" + "<br>".join(list_items) + "</small></p>")
    determinate = counted["supported"] + counted["contradicted"]
    redundancy = counted["repeated_supported"] + counted["repeated_contradicted"]
    metrics.append(dict(image_id=image_id, review_category=review["category"], effective_length=review["length"],
                        determinate=determinate, repeated_determinate=redundancy,
                        determinate_redundancy=redundancy / determinate if determinate else None,
                        support_mentions=counted["supported"], repeated_supported=counted["repeated_supported"],
                        unique_supported=counted["supported"] - counted["repeated_supported"],
                        contradicted=counted["contradicted"], repeated_contradicted=counted["repeated_contradicted"],
                        unverifiable=counted["unverifiable"], repeated_unverifiable=counted["repeated_unverifiable"],
                        necessary=counted["necessary"], non_visual_segments=counted["non_visual"],
                        unparsed_segments=counted["unparsed"], total_segments=len(resolved)))
    panels.append(f'<article><h2>{image_id} · {review["category"]}</h2><img loading="lazy" width="360" src="{picture}">'+ "".join(shown) + "</article>")
assert len(metrics) == 100 and len(paths) == 400
with (ROOT / "atomic_mentions.jsonl").open("w") as stream:
    for row in mentions:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
with (ROOT / "semantic_capacity.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(metrics[0]))
    writer.writeheader()
    writer.writerows(metrics)
(ROOT / "atomic_review.html").write_text('<!doctype html><html lang="zh"><meta charset="utf-8"><title>COCO100 视觉命题审阅</title><style>body{max-width:820px;margin:2rem auto;padding:1rem;font:17px/1.6 system-ui}article{border-bottom:1px solid #ccc}small{color:#344365}img{max-width:100%}</style><h1>COCO100 视觉命题审阅</h1><p>助手单轮标注。每行保留原句、归一化命题与视觉判定。回指编号对应 JSONL 的从零开始行索引。</p>'+ "".join(panels))
totals = {k: sum(int(x[k]) for x in metrics) for k in metrics[0] if k not in {"image_id", "review_category", "determinate_redundancy"}}
totals["images_with_repeated_supported"] = sum(x["repeated_supported"] > 0 for x in metrics)
totals["pure_screen_with_repeated_supported"] = sum(x["review_category"] == "C" and x["repeated_supported"] > 0 for x in metrics)
totals["review_categories"] = collections.Counter(x["review_category"] for x in metrics)
(ROOT / "semantic_totals.json").write_text(json.dumps(totals, indent=2))
print(json.dumps(totals, indent=2))
