"""Export a compact copy for local review while retaining all raw rows on 22938."""
import gzip
import hashlib
import json
from pathlib import Path
import shutil
from summarize_gpu import incoming_baseline, read

root=Path(__file__).resolve().parent
source=root/"worker_results"
out=root/"review_bundle"
out.mkdir(exist_ok=True)
paths=[]
plan=json.loads((root/"run_plan.json").read_text())
cases=source/"case_cost.json"
if not cases.exists():
    raise SystemExit("No complete case")
cost=json.loads(cases.read_text())
for case in plan["cases"]:
    tag=case["case_id"]
    if tag not in cost:continue
    for phase in ("B","C","D"):
        p=source/f"{tag}_{phase}.json.gz"
        paths.append(p)
        name=out/p.name
        if name.exists():continue
        data=read(p)
        if phase=="D":
            shutil.copyfile(p,name)
            continue
        if phase=="B":
            data["region_summary"]=list(incoming_baseline(case,data))
            del data["frames"]
        if phase=="C":
            labels=read(source/f"{tag}_B.json.gz")["labels"]
            for a in data.values():
                for f in a.get("attention",[]):
                    f.pop("incoming",None)
        with gzip.open(name,"wt") as f:
            json.dump(data,f,ensure_ascii=False,separators=(",",":"))
(out/"case_cost.json").write_text(json.dumps(cost))
raw=source/"complete.json"
if raw.exists():
    shutil.copyfile(raw,out/raw.name)
    paths.append(raw)
(out/"remote_raw.sha256").write_text(''.join(
    hashlib.sha256(p.read_bytes()).hexdigest()+"  "+str(p.relative_to(root))+"\n" for p in paths))
(out/"projection.sha256").write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+"  "+p.name+"\n"
    for p in sorted(out.iterdir()) if p.name!="projection.sha256"))
