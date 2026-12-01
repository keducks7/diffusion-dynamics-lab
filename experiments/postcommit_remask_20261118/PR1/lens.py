"""PR1-C/D from archived post-layer residual vectors. No language-model call."""
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from safetensors import safe_open
import torch
from torch.nn import functional as F
from llava.model.language_model.modeling_llada import LLaDARMSNorm
from ebr_runtime import VIEW

BLOCKED=(126081,126080,126346,126347)


def info(x, ids, future):
    lp=x.log_softmax(-1).nan_to_num(neginf=-1e30)
    t,p=lp.topk(5,dim=-1)
    probs=lp.exp()
    h=-(probs*lp).sum(-1)
    batches=[]
    for row,q in enumerate(ids):
        y=future[str(q)]
        batches.append(dict(q=q,top1=int(x[row].argmax()),top5_ids=p[row].tolist(),top5_probs=t[row].exp().tolist(),
              entropy=float(h[row]),confidence=float(t[row,0].exp()),future_id=y,future_probability=float(probs[row,y]),
              future_rank=int((x[row]>x[row,y]).sum())+1))
    return batches,lp,probs


def weights():
    conf=json.loads((VIEW/"config.json").read_text())
    wm=json.loads((VIEW/"model.safetensors.index.json").read_text())["weight_map"]
    keys=("model.norm.weight","lm_head.weight")
    parts={}
    for key in (*keys,"lm_head.bias"):
        if key in wm:
            with safe_open(VIEW/wm[key],framework="pt",device="cpu") as f:
                parts[key]=f.get_tensor(key).to(device="cuda",dtype=torch.float16)
    d=len(parts[keys[0]])
    norm=LLaDARMSNorm(d,eps=conf["rms_norm_eps"]).to("cuda",dtype=torch.float16)
    norm.weight.copy_(parts[keys[0]])
    return norm,parts[keys[1]],parts.get("lm_head.bias"),conf


def project(h,norm,head,bias,g,L,ids):
    # Keep the native LM Head matmul shape for numerical equivalence with the
    # original FP16 kernel. Prefix/other suffix rows are intentionally unused.
    x=torch.zeros((1,g+L,h.shape[-1]),device=h.device,dtype=h.dtype)
    ind=torch.tensor(ids,device=h.device)+g
    x[0,ind]=h
    with torch.autocast(device_type="cuda",dtype=torch.float16):
        y=F.linear(norm(x),head,bias)
    return y[0].index_select(0,ind).float()


def filtered(logits):
    z=logits.clone()
    z[:,list(BLOCKED)]=-torch.inf
    return z


def verify_rows(records,expected,tol):
    probs=[];ent=[]
    for rec in records:
        old=expected[str(rec["q"])]
        if rec["top1"]!=int(old["native_top1"]) or rec["top5_ids"]!=json.loads(old["top_ids"]):
            return dict(pass_rows=False,reason="TOPK_DIFFERENCE",q=rec["q"])
        probs.extend(abs(a-b) for a,b in zip(rec["top5_probs"],json.loads(old["top_probs"]),strict=True))
        ent.append(abs(rec["entropy"]-float(old["entropy"])))
    return dict(pass_rows=max(probs)<=tol and max(ent)<=tol,max_probability_abs_delta=max(probs),max_entropy_abs_delta=max(ent))


@torch.inference_mode()
def run(work,out):
    t=perf_counter()
    jobs=json.loads((work/"lens_jobs.json").read_text())
    proof=json.loads((work/"hidden_receipt.json").read_text())
    archive=np.load(work/"hidden_subset.npz",allow_pickle=False)
    norm,head,bias,conf=weights()
    witness=jobs["layer31_gate"]
    a=jobs["jobs"][witness["path"]]
    gate=a["frames"]["1"]
    qs=gate["selected"]
    x=torch.from_numpy(archive[f'{witness["path"]}_F01_L31']).to("cuda")
    y=filtered(project(x,norm,head,bias,a["geom"],a["L"],qs))
    found=sha256(y.cpu().numpy().tobytes()).hexdigest()
    people,_,_=info(y,qs,gate["final_ids"])
    audit=verify_rows(people,gate["references"],1e-5)
    gate_ok=found==witness["expected_logit_sha256"] and audit["pass_rows"]
    result=dict(status="COMPLETE" if gate_ok else "STOPPED_LAYER31_MISMATCH", witness=witness,observed_logit_sha256=found,
                exact_logit_bytes=found==witness["expected_logit_sha256"],archive_probability_comparison=audit,
                norm_eps=conf["rms_norm_eps"],lm_head_shape=list(head.shape),vocab=head.shape[0],
                norm_dtype=str(norm.weight.dtype),head_dtype=str(head.dtype),bias=bias is not None,
                capture="post decoder-layer residual prior to final RMSNorm",language_forwards=0,
                f1_hidden_hashes=proof["f1_layer31_sha256"])
    del x,y
    layers=[];pairs=[];audits=[]
    all_pairs={}
    for p in jobs["pairs"]:
        all_pairs.setdefault((p["path"],p["forward"]),[]).append(p)
    if gate_ok:
        for name,p in jobs["jobs"].items():
            for fs,frame in p["frames"].items():
                f=int(fs)
                if name==witness["path"] and f==1:
                    continue
                qs=frame["selected"]
                idx={q:i for i,q in enumerate(qs)}
                pending={};temp_pairs=[]
                for layer in (31,8,16,24):
                    h=torch.from_numpy(archive[f"{name}_F{f:02}_L{layer}"]).to("cuda")
                    before=project(h,norm,head,bias,p["geom"],p["L"],qs)
                    entries,logs,probs=info(filtered(before),qs,frame["final_ids"])
                    plain,_,_=info(before,qs,frame["final_ids"])
                    if layer==31:
                        check=verify_rows(entries,frame["references"],1e-5)
                        audits.append(dict(path=name,forward=f,**check))
                        if not check["pass_rows"]:
                            break
                    for raw,ref in zip(plain,entries,strict=True):
                        native=int(frame["references"][str(ref["q"])]["native_top1"])
                        pending.setdefault(layer,[]).append(dict(path=name,image_id=p["image_id"],forward=f,layer=layer,
                              raw_top1=raw["top1"],raw_entropy=raw["entropy"],raw_candidate_probability=raw["future_probability"],
                              raw_candidate_rank=raw["future_rank"],native_final_top1=native,
                              matches_native_final_top1=ref["top1"]==native,**ref))
                    for pair in all_pairs.get((name,f),[]):
                        i,j=idx[pair["q"]],idx[pair["peer"]]
                        a,b=logs[i],logs[j]
                        u,v=probs[i],probs[j]
                        blend=torch.logaddexp(a,b)-0.6931471805599453
                        js=((u*(a-blend)).sum()+(v*(b-blend)).sum()).mul(.5).clamp_min(0)
                        same=entries[i]["top1"]==entries[j]["top1"]
                        sets=(set(entries[i]["top5_ids"]),set(entries[j]["top5_ids"]))
                        temp_pairs.append(dict(pair,image_id=p["image_id"],layer=layer,deterministic_top1_equal=same,
                                              full_collision=float(u@v),full_js=float(js),
                                              top5_jaccard=len(sets[0]&sets[1])/len(sets[0]|sets[1])))
                    del before,logs,probs
                if len(pending)==4:
                    layers.extend(x for d in pending.values() for x in d)
                    pairs.extend(temp_pairs)
    result.update(projected_query_layers=len(layers),pair_layers=len(pairs),state_validation=audits,
                  peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,seconds=perf_counter()-t)
    (out/"lens.json").write_text(json.dumps(dict(audit=result,layers=layers,pairs=pairs),allow_nan=False,indent=2)+"\n")
    return result
