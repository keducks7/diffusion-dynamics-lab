"""Run from the archived deployment root. Emits gzip JSONL to stdout."""
import gzip, hashlib, json, sys
from pathlib import Path
panel = json.loads(Path("summaries_20261212/per_image.json").read_text())
with gzip.GzipFile(fileobj=sys.stdout.buffer,mode="wb") as out:
 for group in ["block32_threshold_090","block32_top1","full_top1","full_fixed_s128"]:
  for r in panel[group]:
   f=Path("run100/groups")/group/"measured"/(r["path"]+".json.gz")
   buf=f.read_bytes(); assert hashlib.sha256(buf).hexdigest()==r["record_sha256"]
   d=json.loads(gzip.decompress(buf)); commits={}
   if group=="block32_threshold_090":
    for step in d["trace"]:
     preds={p["pos"]:p for p in step["predictions"]}
     for j,t in step["writes"]:
      p=preds[j];assert t==p['native_top1'] and j not in commits
      commits[j]=[step["forward"],t,p["p_max"],step["fallback"],p]
   obj={k:d[k] for k in ("config","image_id","image_sha256","ids","text","nfe")};obj["commits"]=commits
   out.write((json.dumps(obj,separators=(",",":"))+"\n").encode())
