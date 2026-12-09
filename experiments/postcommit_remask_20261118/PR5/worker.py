"""Frozen PR5 diagnostic worker. No continuation or candidate forcing."""
from collections import defaultdict
from contextlib import contextmanager
import gzip
import json
import math
from pathlib import Path
from time import perf_counter

import torch

from archive import HERE, MASK, SPECIAL, compact_json
from pr3_worker import BEngine
from runtime_e8 import load, prefill


def read_plan():
    import hashlib
    path=HERE/"run_plan.json"
    assert hashlib.sha256(path.read_bytes()).hexdigest()==(HERE/"run_plan.sha256").read_text().strip()
    return json.loads(path.read_text())


def save(path,obj):
    tmp=path.with_suffix(path.suffix+".tmp")
    op=gzip.open if path.suffix==".gz" else open
    with op(tmp,"wt") as handle:
        json.dump(obj,handle,ensure_ascii=False,allow_nan=False)
    tmp.replace(path)


def key_regions(m, embed, geo, tokenizer, row, x):
    g=geo["g0"]
    a,b=geo["vision_start"],geo["vision_end"]
    raw=geo["raw_input_ids"]
    phrase=tokenizer(row["prompt"],add_special_tokens=False).input_ids
    hits=[i for i in range(len(raw)-len(phrase)+1) if raw[i:i+len(phrase)]==phrase]
    assert len(hits)==1 and hits[0]>a
    user=set(range(hits[0]+(b-a)-1,hits[0]+(b-a)-1+len(phrase)))
    sep=set()
    if hasattr(m.model,"image_newline"):
        newline=m.model.image_newline.to(device=embed.device,dtype=embed.dtype)
        sep={a+i for i in (embed[0,a:b]==newline).all(-1).nonzero().flatten().tolist()}
    labels=["TEMPLATE_SPECIAL"]*(g+len(x))
    for i in range(a,b):
        labels[i]="VISION_SEPARATOR" if i in sep else "VISION"
    for i in user:
        labels[i]="USER_PROMPT"
    for j,v in enumerate(x):
        labels[g+j]="MASK" if v==MASK else "GEN_SPECIAL" if v in SPECIAL else "ORDINARY_COMMITTED"
    return labels


def q_groups(labels,case,g):
    risks={g+i for i in case["target"]}
    n=len(labels)
    ordinary={i for i in range(g,n) if labels[i] not in ("GEN_SPECIAL","MASK") and i not in risks and i-g not in case["reference"]}
    valid={i for i,z in enumerate(labels) if z not in ("TEMPLATE_SPECIAL","GEN_SPECIAL","VISION_SEPARATOR")}
    return dict(ALL_VALID=valid,ACTIVE_MASK={i for i in valid if labels[i]=="MASK"},
                RISK=risks&valid,ORDINARY=ordinary)


def read_rows(q,k,mask,positions,scale,gqa):
    # Compute FP32 weights from the actual SDPA inputs. Sampling still uses native SDPA.
    if q.shape[1]!=k.shape[1]:
        assert gqa and q.shape[1]%k.shape[1]==0
        k=k.repeat_interleave(q.shape[1]//k.shape[1],dim=1)
    ix=torch.tensor(positions,device=q.device)
    with torch.autocast("cuda",enabled=False):
        scores=(q[0].index_select(1,ix).float() @ k[0].float().transpose(-1,-2))*(scale or q.shape[-1]**-.5)
        accessible=None
        if mask is not None:
            b=mask.expand(1,q.shape[1],q.shape[-2],k.shape[-2])[0].index_select(1,ix)
            if mask.dtype==torch.bool:
                accessible=b
                scores.masked_fill_(~b,-torch.inf)
            else:
                accessible=torch.isfinite(b)&(b!=torch.finfo(b.dtype).min)
                scores.add_(b.float())
                scores.masked_fill_(~accessible,-torch.inf)
        return scores.softmax(-1),accessible


def reduction(q,k,mask,gqa,scale,case,labels,layer,watch,full):
    g=len(labels)-len(case["state"])
    groups=q_groups(labels,case,g)
    wanted=sorted(set.union(*groups.values()) if full else set(watch))
    n=len(labels)
    h=q.shape[1]
    totals={name:torch.zeros((4,h,n),device=q.device) for name in groups} if full else None
    bins={label:torch.tensor([i for i,t in enumerate(labels) if t==label],device=q.device)
          for label in ("VISION","USER_PROMPT") if label in labels}
    mass=[]
    for i in range(0,len(wanted),24):
        block=wanted[i:i+24]
        p,accessible=read_rows(q,k,mask,block,scale,gqa)
        assert torch.isfinite(p).all()
        selected=[i for i,j in enumerate(block) if j in watch]
        if selected:
            mass.append({name: p[:,selected].index_select(-1,idx).sum(-1).detach().cpu().tolist() for name,idx in bins.items()})
        if not full:
            continue
        queries=torch.tensor(block,device=q.device)
        keys=torch.arange(n,device=q.device)
        distance=(queries[:,None]-keys[None,:]).abs()
        # Drop the diagonal and nearby pairs for generation-to-generation incoming comparisons.
        valid=(distance!=0) & ~((distance<=4)&(queries[:,None]>=g)&(keys[None,:]>=g))
        valid=valid[None] if accessible is None else valid[None]&accessible
        ranked=p.masked_fill(~valid,-1).topk(4,dim=-1).indices
        hits=torch.zeros_like(p,dtype=torch.bool).scatter_(-1,ranked,True)
        for name,subset in groups.items():
            selected=[i for i,j in enumerate(block) if j in subset]
            if not selected:continue
            a=valid[:,selected]
            t=p[:,selected]
            totals[name][0]+=(t*a).sum(1)
            totals[name][1]+=a.sum(1)
            totals[name][2]+=(hits[:,selected]&a).sum(1)
            totals[name][3]+=((t>=.05)&a).sum(1)
    result=dict(layer=layer,attention_mass_on_remasked_queries=mass)
    if full:
        result["incoming"]={name:t.detach().cpu().tolist() for name,t in totals.items()}
    return result


@contextmanager
def observer(case,labels,targets,stats,incoming_layers=(),bias=None,layers=(8,16,24,31)):
    native=torch.nn.functional.scaled_dot_product_attention
    layer=-1
    g=len(labels)-len(case["state"])
    watch={g+j for j in targets}
    def bridge(q,k,v,attn_mask=None,dropout_p=0.,is_causal=False,*,scale=None,enable_gqa=False):
        nonlocal layer
        layer+=1
        assert not is_causal and dropout_p==0. and q.shape[-2]==k.shape[-2]==len(labels)
        mask=attn_mask
        if bias and watch and layer in layers:
            gate=torch.zeros((1,1,len(labels),len(labels)),dtype=q.dtype,device=q.device)
            qi=torch.tensor(sorted(watch),device=q.device)
            for region,weight in bias.items():
                ji=[i for i,z in enumerate(labels) if z==region]
                assert ji
                gate[0,0,qi[:,None],torch.tensor(ji,device=q.device)]=weight
            if mask is not None:
                if mask.dtype==torch.bool:
                    gate=gate.masked_fill(~mask,-torch.inf)
                else:
                    gate=gate+mask
            mask=gate
        kwargs=dict(attn_mask=mask,dropout_p=dropout_p,is_causal=is_causal)
        if scale is not None:kwargs["scale"]=scale
        if enable_gqa:kwargs["enable_gqa"]=True
        out=native(q,k,v,**kwargs)
        if layer in layers:
            stats.append(reduction(q,k,mask,enable_gqa,scale,case,labels,layer,watch,layer in incoming_layers))
        return out
    torch.nn.functional.scaled_dot_product_attention=bridge
    try:
        yield
        assert len(stats)==len(layers)
    finally:
        torch.nn.functional.scaled_dot_product_attention=native


def describe(out,x,coords,base,tok):
    top,p,lp,confidence=out
    virtual=[int(a) if t==MASK else t for a,t in zip(top.tolist(),x)]
    positions=[]
    for j in coords:
        a=lp[j]
        old=base[j]
        candidates,ids=a.topk(10)
        positions.append(dict(pos=j,old_id=old,old_p=float(p[j,old]),old_rank=1+int((a>a[old]).sum()),
            entropy=float(-(a.nan_to_num(neginf=-1e30)*p[j]).sum()),top10=ids.tolist(),
            top10_p=candidates.exp().tolist(),candidate_tokens=[tok.decode([i]) for i in ids.tolist()],
            mask=x[j]==MASK))
    end=x.index(126348)
    return dict(positions=positions,virtual_ids=virtual,virtual_text=tok.decode(virtual[:end],skip_special_tokens=True))


def run_case(model,tok,processor,case,output,prompt_controls):
    x=case["state"]
    prompt,geo=prefill(model,tok,processor,case["image"])
    assert all(geo[k]==v for k,v in case["geometry"].items())
    engine=BEngine(model,prompt)
    labels=key_regions(model,prompt,geo,tok,case["image"],x)
    for a,region in ((case["reference"],"REFERENCE"),(case["target"],"FORMING")):
        for j in a:
            if labels[engine.g+j]=="ORDINARY_COMMITTED":
                labels[engine.g+j]=region
    original=engine.predict(x,"baseline_native_validation")
    incoming=[]
    with observer(case,labels,(),incoming,incoming_layers=(8,16,24,31)):
        baseline=engine.predict(x,"baseline_incoming")
    assert all(torch.equal(a,b) for a,b in zip(original,baseline))
    del original
    native=case["native"]
    chosen=engine.choose(x,baseline,len(native["positions"]))
    expected=native.get("native_committed_confidence",native.get("commit_confidence"))
    assert chosen is not None and chosen[0]==native["positions"] and chosen[1]==native["proposed"] and chosen[3]==native["after"]
    assert max(abs(a-b) for a,b in zip(chosen[2],expected,strict=True))<=1e-5
    normal_masks=case["guidance_only_query"]
    normal_base=describe(baseline,x,normal_masks,x,tok) if normal_masks else None
    del baseline
    save(output/f'{case["case_id"]}_B.json.gz',dict(geometry=geo,labels=labels,state_sha256=case["state_sha256"],frames=incoming,
             native_observer_equal=True,archived_commitment_equal=True))
    arms={}
    guidance={}
    native_bias=(("D1",{"VISION":1}),("D2",{"USER_PROMPT":1}),("D3",{"VISION":1,"USER_PROMPT":1}))
    if normal_masks:
        variants={"D0":dict(status="MEASURED_UNREVIEWED",**normal_base)}
        for name,bias in native_bias:
            observed=[]
            with observer(case,labels,normal_masks,observed,bias=bias):
                result=engine.predict(x,"GUIDANCE_ONLY_"+name)
            variants[name]=dict(status="MEASURED_UNREVIEWED",bias=bias,attention=observed,**describe(result,x,normal_masks,x,tok))
            del result
        guidance["GUIDANCE_ONLY_NORMAL_MASK"]=variants
    else:
        guidance["GUIDANCE_ONLY_NORMAL_MASK"]={"status":"NOT_RUN_NO_ELIGIBLE_MASK"}
    alternative_prompt={}
    for version in ("revision","ordinary"):
        row=case["image"]
        alternative_prompt[version]=prefill(model,tok,processor,dict(row,prompt=row["prompt"]+" "+prompt_controls[version]))
    gr=alternative_prompt["revision"][1]
    gc=alternative_prompt["ordinary"][1]
    assert (gr["g0"],gr["vision_start"],gr["vision_end"])==(gc["g0"],gc["vision_start"],gc["vision_end"])
    assert gr["g0"]-geo["g0"]==prompt_controls["extra_prompt_tokens"]
    assert all(gr[k]==geo[k] for k in ("vision_start","vision_end","processed_shapes","image_sha256"))
    for arm,info in case["arms"].items():
        if arm=="C0":
            arms[arm]=dict(status="NATIVE_VALIDATED",positions_already_committed_are_auxiliary=True)
            continue
        positions=info.get("positions")
        if arm=="C3" and info.get("candidate_pool"):
            risk=incoming[-1]["incoming"]["RISK"]
            def score(r):
                v=r["positions"]
                parts=[risk[0][head][engine.g+j]/risk[1][head][engine.g+j]
                       for head in range(len(risk[0])) for j in v if risk[1][head][engine.g+j]>0]
                return sum(parts)/len(parts) if parts else -math.inf
            eligible=[r for r in info["candidate_pool"] if math.isfinite(score(r))]
            if eligible:
                pick=min(eligible,key=lambda r:(-score(r),r["positions"]))
                positions=sorted(set(info["base"])|set(pick["positions"]))
        if not positions:
            arms[arm]=dict(status=info["status"] if arm!="C3" else "NOT_RUN_NO_VALID_INCOMING_RISK_QUERY")
            continue
        z=x.copy()
        changed=labels.copy()
        for j in positions:
            assert x[j] not in SPECIAL
            z[j]=MASK
            changed[engine.g+j]="MASK"
        observed=[]
        with observer(case,changed,positions,observed,incoming_layers=(31,)):
            result=engine.predict(z,arm)
        arms[arm]=dict(status="MEASURED_UNREVIEWED",remasked=positions,attention=observed,**describe(result,z,positions,x,tok))
        del result
        save(output/f'{case["case_id"]}_C.json.gz',arms)
        if arm not in ("C2","C5"):continue
        variants={}
        for variant,bias in native_bias:
            observed=[]
            with observer(case,changed,positions,observed,bias=bias):
                result=engine.predict(z,arm+"_"+variant)
            variants[variant]=dict(status="MEASURED_UNREVIEWED",bias=bias,attention=observed,**describe(result,z,positions,x,tok))
            del result
        for name,(alternative,alt_geometry) in alternative_prompt.items():
            alt_engine=BEngine(model,alternative)
            result=alt_engine.predict(z,arm+"_D4_"+name)
            variants["D4_"+name]=dict(status="MEASURED_UNREVIEWED",geometry=alt_geometry,
                generation_rotary_position_delta=alt_geometry["g0"]-geo["g0"],**describe(result,z,positions,x,tok))
            engine.calls.update(alt_engine.calls)
            del result,alt_engine
        guidance[arm]=variants
        save(output/f'{case["case_id"]}_D.json.gz',guidance)
    return dict(calls=dict(engine.calls),vision_preparations=3,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)


@torch.inference_mode()
def main():
    output=HERE/"worker_results"
    output.mkdir(exist_ok=False)
    plan=read_plan()
    began=perf_counter()
    tok,m,processor=load(plan)
    counts={}
    expected_sha=plan["tokenizer_sha256"]
    for case in plan["cases"]:
        import hashlib
        assert hashlib.sha256(compact_json(case["state"]).encode()).hexdigest()==case["state_sha256"]
        torch.cuda.reset_peak_memory_stats()
        started=perf_counter()
        summary=run_case(m,tok,processor,case,output,plan["prompt_controls"])
        counts[case["case_id"]]=dict(**summary,elapsed=perf_counter()-started)
        save(output/"case_cost.json",counts)
        print(case["case_id"],counts[case["case_id"]],flush=True)
    save(output/"complete.json",dict(stages=["B","C","D1-D4"],counts=counts,
            elapsed=perf_counter()-began,tokenizer_sha256=expected_sha,full_continuation="NOT_RUN_QUALITY_GATE"))


if __name__=="__main__":
    main()
