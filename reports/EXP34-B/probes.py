"""Run matched non-generative probes on frozen coordinates and input variants."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace

from worker import (Admission,BEngine,MASK,ROOT,load,original_score_check,predict,runtime_e8,
                    setup,torch,js)


def scope_metrics(logp, base, probe_ids, scope):
    z = logp[scope]
    reference = base[scope]
    old = z.gather(1,torch.tensor(probe_ids,device=z.device)[:,None])
    p = z.exp()
    h = -(p*z.nan_to_num(neginf=0)).sum(-1)
    top_p, top_id = z.topk(5,dim=-1)
    divergence=js(p,reference.exp())
    features = torch.stack([old.flatten().exp(),(z>old).sum(-1)+1,
                            h,top_p[:,0]-top_p[:,1],divergence],dim=-1).tolist()
    values=[]
    for j,v,rows,inds,scores in zip(scope,probe_ids,features,top_id.tolist(),top_p.exp().tolist(),strict=True):
        values.append(dict(position=j,probe_token_id=v,p_old=rows[0],rank=int(rows[1]),
                           entropy=rows[2],margin=rows[3],js=rows[4],top5=inds,p_top5=scores))
    return values


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--panel",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    a=cli.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    panel=load(a.panel)
    images={r["image_id"]:r for r in load(ROOT/"EXP24/sample_manifest.json")["panel"]}
    setup_args=SimpleNamespace(images=ROOT/"EXP24/images",weight_receipt=ROOT/"profile/weight_verification.json")
    with (a.out/"admission.jsonl").open("a") as admission, (a.out/"probes.jsonl").open("x") as out, \
            Admission(ROOT/"gpu_locks",admission),torch.inference_mode():
        tok,model,proc=setup(setup_args,ROOT/"run100",load(ROOT/"run100/manifest.json"))
        for image_id in sorted({q["image_id"] for q in panel}):
            qs=[q for q in panel if q["image_id"]==image_id]
            raw=(ROOT/"EXP24/paths/C6"/f"{image_id}.json.gz").read_bytes()
            assert hashlib.sha256(raw).hexdigest()==qs[0]["trace_sha"]
            archive=json.loads(gzip.decompress(raw))
            image=images[image_id]
            embs={}
            for variant,entry in [("real",None),*(qs[0]["occlusion"] or {}).items()]:
                start=time.perf_counter()
                home=runtime_e8.IMAGES
                try:
                    if entry:
                        runtime_e8.IMAGES=ROOT/"exp25to28_run/visual"
                    emb,geo=runtime_e8.prefill(model,tok,proc,image,
                        image_name=entry["name"] if entry else None,image_sha=entry["sha"] if entry else None)
                finally:
                    runtime_e8.IMAGES=home
                torch.cuda.synchronize()
                base=archive["geometry"]
                assert all(geo[k]==base[k] for k in ("size","processed_shapes","g0","vision_start","vision_end",
                                                     "raw_input_ids","full_prompt"))
                if not entry:
                    assert geo["prompt_embedding_sha256"]==base["prompt_embedding_sha256"]
                embs[variant]=emb
                print(json.dumps(dict(kind="prefill",image_id=image_id,variant=variant,
                    geometry=geo,seconds=time.perf_counter()-start)),file=out,flush=True)
            for p in qs:
                fr=archive["trace"][p["step"]-1]
                state=fr["before"]
                assert hashlib.sha256(json.dumps(state,separators=(",",":")).encode()).hexdigest()==p["state_sha"]
                variants=[("real","real",[])]
                if p["ordinary"]:
                    assert len(p["ordinary"])==len(p["reference"])
                    variants += [("reference_mask","real",p["reference"]),("ordinary_mask","real",p["ordinary"])]
                if p["occlusion"]:
                    variants += [("target_region_mask","target",[]),("other_region_mask","control",[])]
                baseline=None
                for arm,visual,region in variants:
                    xs=state.copy()
                    assert not set(region)&set(p["scope"]) and all(xs[j]!=MASK for j in region)
                    for j in region:
                        xs[j]=MASK
                    start=time.perf_counter()
                    lp=predict(BEngine(model,embs[visual]),xs)
                    if arm=="real":
                        error=original_score_check(lp,fr)
                        baseline=lp
                    else:
                        error=None
                    m=scope_metrics(lp,baseline,p["probe_token_ids"],p["scope"])
                    torch.cuda.synchronize()
                    result=dict(kind="probe",image_id=image_id,event=p["event"],step=p["step"],arm=arm,
                                visual_variant=visual,masked_text=region,positions=m,parity_error=error,forward=1,
                                seconds=time.perf_counter()-start,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
                    print(json.dumps(result,separators=(",",":")),file=out,flush=True)
                    del lp
                del baseline
            del embs
    (a.out/"finished.json").write_text('{"finished":true}\n')

if __name__=="__main__":
    main()
