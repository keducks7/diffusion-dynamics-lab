"""Observe the first real reforecast in each frozen PR3 branch."""
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter

import torch

from pr3_worker import BEngine, MASK
from runtime_e8 import load,prefill

ROOT=Path(__file__).resolve().parent


def save(path,data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


@torch.inference_mode()
def main():
    plan_path=ROOT/"probe_plan.json"
    assert sha256(plan_path.read_bytes()).hexdigest()==(ROOT/"probe_plan.sha256").read_text().strip()
    plan=json.loads(plan_path.read_text())
    out=ROOT/"probe_results"
    out.mkdir(exist_ok=False)
    begin=perf_counter()
    tok,m,processor=load(plan)
    save(out/"load.json",dict(seconds=perf_counter()-begin,gpu=os.environ["CUDA_VISIBLE_DEVICES"]))
    previous=None
    written=[]
    for c in plan["probes"]:
        image=c["image"]
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        wall=perf_counter()
        if previous!=c["image_id"]:
            prompt,geo=prefill(m,tok,processor,image)
            torch.cuda.synchronize()
            vision=perf_counter()-wall
            previous=c["image_id"]
        else:
            vision=0
        assert all(geo[k]==v for k,v in c["geometry"].items())
        x=c["state"]
        pos=c["position"]
        assert x[pos]==MASK
        assert sha256(json.dumps(x,separators=(",",":")).encode()).hexdigest()==c["first_state_sha256"]
        engine=BEngine(m,prompt)
        start=perf_counter()
        top,p,lp,confidence=engine.predict(x,"probe")
        torch.cuda.synchronize()
        elapsed=perf_counter()-start
        assert engine.calls["probe"]==1
        row=lp[pos]
        tval,tids=row.topk(10)
        ids=tids.tolist()
        old=c["archived_top5"]
        old_p=float(p[pos,old["old_id"]])
        probabilities=p[pos,tids].tolist()
        expected_plan=c["archived_first_plan"]
        slot=engine.choose(x,(top,p,lp,confidence),expected_plan["natural_write_count"])
        parity=dict(top5_ids_equal=ids[:5]==old["top5_ids"],old_p_abs_error=abs(old_p-old["old_p"]),
                    top5_max_error=max(abs(a-b) for a,b in zip(probabilities,old["top5_p"])),
                    old_is_top1=ids[0]==old["old_id"],
                    natural_slots_and_ids_equal=slot is not None and slot[:2]==(expected_plan["positions"],expected_plan["ids"]),
                    natural_commit_p_error=None if slot is None else max(abs(a-b) for a,b in zip(slot[2],expected_plan["probabilities"])))
        exact=parity["top5_ids_equal"] and parity["old_is_top1"] and parity["natural_slots_and_ids_equal"] and (
             max(parity[k] for k in ("old_p_abs_error","top5_max_error","natural_commit_p_error"))<=1e-5)
        info=dict(case_id=c["case_id"],arm=c["arm"],image_id=c["image_id"],forward=c["forward"],position=pos,
            valid=exact,parity=parity,state_sha256=c["first_state_sha256"],current_virtual=[int(a) if t==MASK else t for a,t in zip(top.tolist(),x)],
            old_id=old["old_id"],old_p=old_p,top10_ids=ids,top10_p=probabilities,top10_logp=tval.tolist(),
            total_nonold_p=float(p[pos,:old["old_id"]].sum()+p[pos,old["old_id"]+1:].sum()),actual_forward=1,
            seconds=elapsed,vision_seconds=vision,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
        tag=c["case_id"]+"_"+c["arm"]
        save(out/f"{tag}.json",info)
        print(tag,"PASS" if exact else "MISMATCH",flush=True)
        assert exact, parity
        written.append(tag)
    save(out/"complete.json",dict(probes=written,new_forwards=len(written)))


if __name__=="__main__":
    main()
