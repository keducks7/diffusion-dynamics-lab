import collections
import csv
import gzip
import json
from pathlib import Path

root = Path(__file__).resolve().parent
metrics = {int(row["image_id"]):row for row in csv.DictReader((root/"semantic_capacity.csv").open())}
with gzip.open(root/"paths.jsonl.gz","rt") as archive:
    paths = [json.loads(line) for line in archive]
threshold = {row["image_id"]:row for row in paths[:100]}
diff = next(row for row in paths if row["config"]=="block32_top1" and row["image_id"]==476300)
assert [p for p in paths if p["config"]=="block32_top1" and p["ids"]!=threshold[p["image_id"]]["ids"]] == [diff]
pairs = []
for row in paths:
    i = row["image_id"]
    original = threshold[i]
    same = original["text"]==row["text"]
    status = "THRESHOLD_REVIEW" if row["config"]=="block32_threshold_090" else (
        "REUSED_EXACT_TEXT" if same else "REVIEWED_PROPOSITION_EQUIVALENT" if row is diff else "NOT_REVIEWED_DIFFERENT_TEXT")
    pairs.append(dict(config=row["config"],image_id=i,ids_equal=original["ids"]==row["ids"],
                      text_equal=same,status=status,review_category=metrics[i]["review_category"] if status!="NOT_REVIEWED_DIFFERENT_TEXT" else None))
with (root/"paired_review.csv").open("w",newline="") as stream:
    writer=csv.DictWriter(stream,fieldnames=list(pairs[0]))
    writer.writeheader()
    writer.writerows(pairs)
print(collections.Counter((x["config"],x["status"]) for x in pairs))
