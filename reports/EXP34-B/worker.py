"""Read-only continuation-state probes. Use from the sealed EXP24 project root."""
import argparse
from collections import Counter
from contextlib import contextmanager
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
import sys
import time

import numpy as np

ROOT = Path.cwd()
sys.path[:0] = [str(ROOT / "exp25to28_run")]
from gpu_worker import Admission, BEngine, EOT, MASK, load, plan, setup, torch
from gpu_worker import predict, runtime_e8
from spatial_grid import local_grid

LAYERS = 32
METRICS = ("visual_mass", "text_mass", "reference_mass", "reference_mass_per_key",
           "body_mass", "prompt_mass", "other_mask_mass", "self_mass", "visual_cond_entropy",
           "local_mass", "local_overlap_ref", "local_js_previous", "local_overlap_previous")
HIDDEN = ("hidden_norm", "hidden_cos_ref", "hidden_cos_previous")
N_BINS = 8


def tensor_mean(x):
    return torch.nanmean(x.float(), dim=-1)


def mean_overlap(a, b):
    return torch.minimum(a, b).sum(-1)


def js(a, b):
    mix = (a+b)*.5
    return .5*((a * (a.clamp_min(1e-30).log()-mix.clamp_min(1e-30).log())).sum(-1) +
               (b * (b.clamp_min(1e-30).log()-mix.clamp_min(1e-30).log())).sum(-1))


def original_score_check(logs, fr):
    legacy = "t" in fr
    before = fr["before"]
    archive_p = dict(fr["p"]) if legacy else dict(zip(fr["mask"], fr["p"], strict=True))
    ids, fallback, top, prob = plan(before, fr["eligible"], logs)
    assert ids == fr["writes"] and fallback == fr["fallback"]
    masked = [i for i,x in enumerate(before) if x == MASK]
    assert top[masked].tolist() == [fr["virtual"][i] for i in masked]
    score_error = max((abs(a-b) for a,b in zip(prob[list(archive_p)].tolist(),archive_p.values(),strict=True)),default=0)
    # A stored float32 observer can round the native double-precision probabilities.
    assert score_error <= 1e-5, score_error
    return score_error


class Readout:
    def __init__(self, model, emb, geo, tok, image):
        self.g = geo["g0"]
        start, end = geo["vision_start"],geo["vision_end"]
        sep = model.model.image_newline.to(device=emb.device,dtype=emb.dtype)
        valid = (emb[0,start:end] != sep).any(-1).nonzero().flatten().tolist()
        self.visual = [start+j for j in valid]
        raw = geo["raw_input_ids"]
        text = tok(image["prompt"],add_special_tokens=False).input_ids
        begins = [j for j in range(start,len(raw)) if raw[j:j+len(text)]==text]
        assert len(begins)==1 and begins[0]>start
        self.prompt = list(range(begins[0]+end-start-1,begins[0]+end-start-1+len(text)))
        self.device = emb.device
        self.model = model
        self.grid = local_grid(geo,self.visual)
        coords = self.grid["positions"]
        self.local = self.index([j for j,_,_ in coords])
        self.vis = self.index(self.visual)
        width,height = geo["size"]
        def bin_at(x, dimension):
            return max(0,min(N_BINS-1,int(N_BINS*x/dimension)))
        self.grid_bins = self.index([bin_at(y,height)*N_BINS+bin_at(x,width) for _,x,y in coords])
        self.previous_hidden = {}
        self.previous_visual = {}
        self.reference_hidden = {}
        self.reference_visual = {}

    def index(self, a):
        return torch.tensor(a,dtype=torch.long,device=self.device)

    @contextmanager
    def capture(self, fr, request, make_map):
        before, tasks = fr["before"],request["tasks"]
        step = request["step"]
        pos = sorted({j for task in tasks for j in task["q"]})
        assert all(before[j]==MASK for j in pos)
        ix = {p:i for i,p in enumerate(pos)}
        qi = self.index([self.g+p for p in pos])
        sections = [self.index([self.g+p for p,x in enumerate(before) if x not in (MASK,EOT)]),
                    self.index(self.prompt), self.index([self.g+p for p,x in enumerate(before) if x==MASK])]
        queries = [self.index([ix[p] for p in task["q"]]) for task in tasks]
        refs = [[self.g+j for j in task["reference"] if before[j] not in (MASK,EOT)] for task in tasks]
        reference_q = {p for task in tasks if task["role"]=="reference" for p in task["q"]}
        current_visual, current_hidden, metrics, hidden, maps = {},{},{},{},{}
        prev_hidden = self.previous_hidden if getattr(self,"last",None)==step-1 else {}
        prev_visual = self.previous_visual if getattr(self,"last",None)==step-1 else {}
        f = torch.nn.functional
        sdpa = f.scaled_dot_product_attention
        counter = 0

        def snap(layer):
            def hook(_module,_args,result):
                x = result[0] if isinstance(result,tuple) else result
                now = x[0].index_select(0,qi).float()
                metric_rows = []
                for task, jmap in zip(tasks,queries,strict=True):
                    pair = {p:(p0,t) for p,p0,t in task.get("ref_pairs",[])}
                    norms, reference, previous = [],[],[]
                    for p in task["q"]:
                        j = ix[p]
                        norms.append(now[j].norm())
                        old = self.reference_hidden.get((layer,*pair[p])) if p in pair else None
                        if old is not None:
                            reference.append(f.cosine_similarity(now[j],old.float(),dim=0))
                        old = prev_hidden.get((layer,p))
                        if old is not None:
                            previous.append(f.cosine_similarity(now[j],old.float(),dim=0))
                    nan = now.new_tensor(float("nan"))
                    metric_rows.append(torch.stack([torch.stack(z).mean() if z else nan
                                                   for z in (norms,reference,previous)]))
                hidden[layer] = torch.stack(metric_rows)
                archive = now.half()
                for p,j in ix.items():
                    current_hidden[layer,p] = archive[j]
                    if p in reference_q:
                        self.reference_hidden[layer,p,step] = archive[j]
            return hook

        def bridge(q,k,v,attn_mask=None,dropout_p=0.,is_causal=False,*,scale=None,enable_gqa=False):
            nonlocal counter
            layer = counter
            counter += 1
            kw = {"attn_mask":attn_mask,"dropout_p":dropout_p,"is_causal":is_causal}
            if scale is not None:
                kw["scale"] = scale
            if enable_gqa:
                kw["enable_gqa"] = True
            base = sdpa(q,k,v,**kw)
            assert not is_causal and dropout_p==0 and q.shape[0]==1 and q.shape[-2]==k.shape[-2]==self.g+len(before)
            if q.shape[1]!=k.shape[1]:
                assert enable_gqa and q.shape[1]%k.shape[1]==0
                k=k.repeat_interleave(q.shape[1]//k.shape[1],dim=1)
            with torch.autocast("cuda",enabled=False):
                scores=(q[0].index_select(1,qi).float()@k[0].float().transpose(-1,-2)) * (
                    scale if scale is not None else q.shape[-1]**-.5)
                if attn_mask is not None:
                    mask = attn_mask.expand(1,q.shape[1],q.shape[-2],k.shape[-2])[0].index_select(1,qi)
                    if mask.dtype==torch.bool:
                        scores.masked_fill_(~mask,-torch.inf)
                    else:
                        scores+=mask.float()
                attn = scores.softmax(-1)
                visual = attn.index_select(-1,self.vis)
                visual_mass = visual.sum(-1)
                vv = visual / visual_mass.clamp_min(1e-30)[...,None]
                entropy = -(vv*vv.clamp_min(1e-30).log()).sum(-1)/math.log(len(self.visual))
                entropy.masked_fill_(visual_mass<=1e-8,float("nan"))
                local = attn.index_select(-1,self.local)
                local_mass = local.sum(-1)
                bins = local.new_zeros((*local.shape[:-1],N_BINS*N_BINS))
                bins.scatter_add_(-1,self.grid_bins.expand_as(local),local)
                bins /= local_mass.clamp_min(1e-30)[...,None]
                bins.masked_fill_((local_mass<=1e-8)[...,None],float("nan"))
                own = attn.gather(-1,qi[None,:,None].expand(attn.shape[0],-1,-1))[...,0]
                body,prompt,masks = (attn.index_select(-1,j).sum(-1) for j in sections)
                all_metrics, all_maps = [],[]
                for task, jmap, ref in zip(tasks,queries,refs,strict=True):
                    reference_mass = attn.index_select(1,jmap).index_select(-1,self.index(ref)).sum(-1)
                    if not ref:
                        reference_mass.fill_(float("nan"))
                    data = [z.index_select(1,jmap) for z in
                            (visual_mass,body+prompt+masks-own,body,prompt,masks-own,own,entropy,local_mass)]
                    first, textual, *rest = data
                    pair = {p:(p0,t) for p,p0,t in task.get("ref_pairs",[])}
                    overlap,delta,previous_overlap = [],[],[]
                    for p in task["q"]:
                        now = bins[:,ix[p]]
                        old = self.reference_visual.get((layer,*pair[p])) if p in pair else None
                        if old is not None:
                            overlap.append(mean_overlap(now,old.float()))
                        old = prev_visual.get((layer,p))
                        if old is not None:
                            delta.append(js(now,old.float()))
                            previous_overlap.append(mean_overlap(now,old.float()))
                    nan = first.new_full((attn.shape[0],),float("nan"))
                    compared = [tensor_mean(torch.stack(z,dim=-1)) if z else nan
                                for z in (overlap,delta,previous_overlap)]
                    all_metrics.append(torch.stack([tensor_mean(z) for z in
                        (first,textual,reference_mass,reference_mass/max(len(ref),1),*rest)]+compared,dim=-1))
                    if make_map:
                        all_maps.append(torch.nanmean(bins.index_select(1,jmap),dim=(0,1)))
                metrics[layer]=torch.stack(all_metrics)
                if make_map:
                    maps[layer]=torch.stack(all_maps)
                compact=bins.half()
                for p,j in ix.items():
                    current_visual[layer,p]=compact[:,j]
                    if p in reference_q:
                        self.reference_visual[layer,p,step]=compact[:,j]
                return base

        handles = [m.register_forward_hook(snap(l)) for l,m in enumerate(self.model.model.layers)]
        f.scaled_dot_product_attention = bridge
        payload={}
        try:
            yield payload
            assert counter==len(handles)==LAYERS
            payload["metrics"] = torch.stack([metrics[l] for l in range(LAYERS)],dim=1).cpu().numpy()
            payload["hidden"] = torch.stack([hidden[l] for l in range(LAYERS)],dim=1).cpu().numpy()
            if maps:
                payload["maps"] = torch.stack([maps[l] for l in range(LAYERS)],dim=1).cpu().numpy()
            self.previous_visual,self.previous_hidden = current_visual,current_hidden
            self.last = step
        finally:
            f.scaled_dot_product_attention=sdpa
            for handle in handles:
                handle.remove()


def probe_image(owner, image, n, emb, geo, model,tok, out, smoke_limit):
    readout = Readout(model,emb,geo,tok,image)
    engine = BEngine(model,emb)
    archive = n.get("frames",n.get("trace"))
    start=time.perf_counter()
    check_rows, metadata, metrics, hidden, visual_maps, map_metadata = [],[],[],[],[],[]
    for r in owner["states"][:smoke_limit]:
        t=r["step"]
        fr=archive[t-1]
        before=fr["before"]
        assert hashlib.sha256(json.dumps(before,separators=(",",":")).encode()).hexdigest()==r["sha"]
        assert fr.get("block",fr.get("block_start"))//32==r["block"]
        with readout.capture(fr,r,any(k["stages"] for k in r["tasks"])) as data:
            lp = predict(engine,before)
        error = original_score_check(lp,fr)
        check_rows.append(dict(step=t,error=error,physical_forward=1))
        del lp
        metadata.extend(dict(step=t,block=r["block"], **k) for k in r["tasks"])
        metrics.append(data["metrics"])
        hidden.append(data["hidden"])
        if "maps" in data:
            for j,k in enumerate(r["tasks"]):
                if k["stages"]:
                    visual_maps.append(data["maps"][j])
                    map_metadata.append(dict(step=t,role=k["role"],id=k["id"],stages=k["stages"]))
    torch.cuda.synchronize()
    i=owner["image_id"]
    temp=out/f".{i}.npz"
    np.savez_compressed(temp,metrics=np.concatenate(metrics),hidden=np.concatenate(hidden),
                        maps=np.asarray(visual_maps),
                        meta=json.dumps(metadata,separators=(",",":")),
                        map_meta=json.dumps(map_metadata,separators=(",",":")),
                        names=METRICS,hidden_names=HIDDEN)
    temp.replace(out/f"{i}.npz")
    completion=dict(image_id=i,source_sha=owner["archive_sha"],prefill_sha=geo["prompt_embedding_sha256"],
                    physical_nfe=len(check_rows),checks=check_rows,vision_keys=len(readout.visual),
                    geometry=readout.grid["local_shape"],gpu_seconds=time.perf_counter()-start,
                    peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    (out/f"{i}.json").write_text(json.dumps(completion,separators=(",",":"))+"\n")
    print(i,completion["physical_nfe"],round(completion["gpu_seconds"],2),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--panel",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--part",type=int,default=0)
    p.add_argument("--parts",type=int,default=1)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    panel=load(a.panel)
    images={r["image_id"]:r for r in load(ROOT/"EXP24/sample_manifest.json")["panel"]}
    needed={x["image_id"] for x in panel if x["historic"]}
    legacy={n["image_id"]:n for n in load(ROOT/"EXP24/C6_history.json.gz") if n["image_id"] in needed}
    chosen=[r for r in panel if r["image_id"] in {249443,172733}] if a.smoke else panel[a.part::a.parts]
    with (a.out/"admission.jsonl").open("a") as log, Admission(ROOT/"gpu_locks",log),torch.inference_mode():
        setup_args=SimpleNamespace(images=ROOT/"EXP24/images",weight_receipt=ROOT/"profile/weight_verification.json")
        before=time.perf_counter()
        tok,model,processor=setup(setup_args, ROOT/"run100",load(ROOT/"run100/manifest.json"))
        print("loaded",time.perf_counter()-before,flush=True)
        for c in chosen:
            i=c["image_id"]
            if (a.out/f"{i}.npz").exists() and (a.out/f"{i}.json").exists():
                continue
            native_path=ROOT/"EXP24/paths/C6"/f"{i}.json.gz"
            if c["historic"]:
                n=legacy[i]
                assert n["original_sha256"]==c["archive_sha"]
            else:
                blob=native_path.read_bytes()
                assert hashlib.sha256(blob).hexdigest()==c["archive_sha"]
                n=json.loads(gzip.decompress(blob))
            assert (n["L"],n["B"],n["S"],n["tau"])==(256,32,None,.90)
            image=images[i]
            assert n["image_sha256"]==c["image_sha"]==image["image_sha256"]
            t0=time.perf_counter()
            emb,geo=runtime_e8.prefill(model,tok,processor,image)
            torch.cuda.synchronize()
            assert geo==n["geometry"]
            print("prefill",i,round(time.perf_counter()-t0,3),flush=True)
            try:
                probe_image(c,image,n,emb,geo, model,tok,a.out,3 if a.smoke else None)
            except (AssertionError,ValueError,IndexError) as exc:
                print("state blocked",i,repr(exc),flush=True)
                (a.out/f"{i}.blocked.json").write_text(json.dumps(dict(image=i,status="FAILED_PARITY_OR_GEOMETRY",error=repr(exc))))
            del emb
    (a.out/"finished.json").write_text(json.dumps(dict(images=[r["image_id"] for r in chosen],smoke=a.smoke))+"\n")


if __name__=="__main__":
    main()
