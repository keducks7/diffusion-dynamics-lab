"""Check only historical-reference disagreements against current native SDPA."""
import gzip
import json
from pathlib import Path
import os

import torch

from worker_capture import generate, geometry, compact, load, prefill

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/"run"
OUT=HERE/"run"


@torch.inference_mode()
def main():
    OUT.mkdir(exist_ok=False)
    rows=[]
    for path in sorted(SOURCE.glob("??_L*_S*.json.gz")):
        with gzip.open(path,"rt") as f:
            r=json.load(f)
        if r["reference_validation"]=="DIFF_PRESERVED_REJECTED":
            rows.append((path.name.removesuffix(".json.gz"),r))
    assert len(rows)==4
    plan=json.loads((HERE/"plan.json").read_text())
    panel={r["panel_index"]:r for r in plan["panel"]}
    tok,m,proc=load(plan)
    results={}
    last_image=None
    for name,data in rows:
        item=panel[data["panel_index"]]
        if item["panel_index"]!=last_image:
            embed,info=prefill(m,tok,proc,item)
            g=geometry(m,embed,info)
            last_image=item["panel_index"]
        assert g["prompt_embedding_sha256"]==data["geometry"]["prompt_embedding_sha256"]
        config={k:data[k] for k in ("L","B","S")}
        actual=generate(m,tok,embed,g,config,plan,[])
        same=compact(actual)==compact(data)
        top1=all(a["native_candidates"]==b["native_candidates"]
                 for a,b in zip(actual["trace"],data["trace"],strict=True)) if actual["nfe"]==data["nfe"] else False
        confidence=all(a["native_committed_confidence"]==b["native_committed_confidence"]
                 for a,b in zip(actual["trace"],data["trace"],strict=True)) if actual["nfe"]==data["nfe"] else False
        results[name]=dict(native_trace_exact=same,all_mask_top1_exact=top1,
               native_selected_confidence_exact=confidence,new_validation_forward=actual["nfe"],
               wall_seconds=actual["seconds"],peak_reserved_mib=actual["peak_reserved_mib"],
               gpu_uuid=os.environ["CUDA_VISIBLE_DEVICES"],accepted=bool(same and top1 and confidence))
        print(name,results[name],flush=True)
    tmp=OUT/"receipt.tmp"
    tmp.write_text(json.dumps(results,indent=2)+"\n")
    tmp.replace(OUT/"complete.json")

if __name__=="__main__":
    main()
