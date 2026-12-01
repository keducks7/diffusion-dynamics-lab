"""Observe bounded, frozen native full-window states with SDPA output unchanged."""
from contextlib import contextmanager
from hashlib import sha256
import json
import math
from time import perf_counter

import torch
from torch.nn import functional as F
from runtime_e8 import load, prefill

MASK,EOT=126336,126348
BLOCKED=[126081,126080,126346,126347]
REGIONS=("VIS","PROMPT","REF","LOCAL-C","LOCAL-M","NORMAL-C","NORMAL-M","SELF","SPECIAL")


def hash_tensor(t):
    return sha256(t.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def prompt_positions(tok,info,row):
    text=info["full_prompt"]
    start=info["raw_input_ids"].index(-200)
    prefix,suffix=text.split("<image>",1)
    prefix_ids=tok(prefix).input_ids
    crop=int(bool(prefix_ids) and prefix_ids[0]==tok.bos_token_id)
    r=tok(suffix,return_offsets_mapping=True)
    ids=info["raw_input_ids"][start+1:]
    assert list(r["input_ids"][crop:])==ids, "same prompt segmentation cannot be proved"
    k=suffix.index(row["prompt"])
    return [info["vision_end"]+i for i,(a,b) in enumerate(r["offset_mapping"][crop:])
            if b>a and a<k+len(row["prompt"]) and b>k and ids[i] not in tok.all_special_ids]


def partition(geo,prompt,state,view,tok):
    q=view["q"]
    g=geo["g0"]
    groups={name:[] for name in REGIONS}
    vision=set(geo["visual_valid_positions"])
    special=set(tok.all_special_ids)|set(BLOCKED)|{EOT}
    loc=set(view["local"])
    ref=view["ref"]
    visible_ref=set(ref) if ref and all(state[j]!=MASK and state[j] not in special for j in ref) else set()
    for i in range(g+len(state)):
        j=i-g
        if i in vision:
            key="VIS"
        elif i in prompt:
            key="PROMPT"
        elif j==q:
            key="SELF"
        elif i<g or (state[j]!=MASK and state[j] in special):
            key="SPECIAL"
        elif j in visible_ref:
            key="REF"
        elif j in loc:
            key="LOCAL-M" if state[j]==MASK else "LOCAL-C"
        else:
            key="NORMAL-M" if state[j]==MASK else "NORMAL-C"
        groups[key].append(i)
    assert sorted(i for v in groups.values() for i in v)==list(range(g+len(state)))
    return groups


def score_row(q,k,indices,scale):
    with torch.autocast(device_type="cuda",enabled=False):
        ix=torch.tensor(indices,device=q.device)
        mat=(q[0].index_select(1,ix).float()@k[0].float().transpose(-2,-1))*scale
        return mat.softmax(-1)


def region_row(prob,positions,epsilon):
    n=len(positions)
    if not n:
        return dict(n=0,mass=0.0,density=None,entropy=None,entropy_status="NOT_APPLICABLE_EMPTY",
                    top1_abs=None,top4_abs=None,top8_abs=None,top1_cond=None,top4_cond=None,top8_cond=None)
    z=prob[positions]
    mass=float(z.sum())
    low=mass<epsilon
    cond=z/mass if not low else None
    ent=None if n==1 or low else float(-(cond*cond.clamp_min(1e-30).log()).sum()/math.log(n))
    top=[float(z.topk(min(k,n)).values.sum()) for k in (1,4,8)]
    return dict(n=n,mass=mass,density=mass/n,entropy=ent,
                entropy_status="NOT_APPLICABLE_ONE_KEY" if n==1 else "UNSTABLE_LOW_MASS" if low else "VALID",
                top1_abs=top[0],top4_abs=top[1],top8_abs=top[2],top1_cond=None if low else top[0]/mass,
                top4_cond=None if low else top[1]/mass,top8_cond=None if low else top[2]/mass)


@contextmanager
def observe(model,g,length,items,epsilon,active):
    original=F.scaled_dot_product_attention
    calls=[]
    info={}
    records=[]
    queries=sorted({g+view["q"] for _,_,_,view,groups in items})
    inverses={q:i for i,q in enumerate(queries)}
    def geometry(mod,args,kwargs):
        position_ids=kwargs["position_ids"]
        assert position_ids.tolist()==[list(range(g+length))]
        info["position_ids_sha256"]=hash_tensor(position_ids)
        cache=kwargs.get("past_key_value")
        if cache is not None:
            assert not active and int(cache.get_seq_length())==0, "native replay originally reused cache"
        if active:
            assert not kwargs.get("use_cache") and cache is None
        info["cache_argument"]="EMPTY_NATIVE_TRANSIENT_CONTAINER" if cache is not None else "NO_CACHE"
    def wrapper(q,k,v,*args,**kwargs):
        out=original(q,k,v,*args,**kwargs)
        layer=len(calls)
        mask=kwargs.get("attn_mask",args[0] if args else None)
        dropout=kwargs.get("dropout_p",args[1] if len(args)>1 else 0.0)
        causal=kwargs.get("is_causal",args[2] if len(args)>2 else False)
        assert not causal and dropout==0
        assert q.shape[-2]==g+length==k.shape[-2] and q.shape[:2]==k.shape[:2] and q.shape[0]==1
        if mask is not None:
            assert bool(mask.all()) if mask.dtype==torch.bool else bool((mask==0).all())
        calls.append(dict(layer=layer,shape=list(q.shape),dtype=str(q.dtype),mask="NONE" if mask is None else str(mask.dtype),
                         mask_sha=hash_tensor(mask) if mask is not None and layer==0 else None,is_causal=causal))
        if active and layer in (8,16,24,31):
            a=score_row(q,k,queries,scale=kwargs.get("scale") or q.shape[-1]**-.5).cpu()
            assert float((a.sum(-1)-1).abs().max())<2e-6
            for case,kind,lead,view,groups in items:
                ix=inverses[g+view["q"]]
                for h in range(a.shape[0]):
                    cooked={r:region_row(a[h,ix],groups[r],epsilon) for r in REGIONS}
                    assert abs(sum(d["mass"] for d in cooked.values())-1)<2e-6
                    vis=cooked["VIS"]["mass"]
                    text=sum(cooked[k]["mass"] for k in ("REF","LOCAL-C","NORMAL-C"))
                    ratios={f"{name}_over_vis":num/vis if vis>=epsilon else None for name,num in (
                        ("ref",cooked["REF"]["mass"]),("local_c",cooked["LOCAL-C"]["mass"]),("committed",text))}
                    records.append(dict(case_id=case,kind=kind,lead=lead,side=view["side"],view=view["view"],
                       q=view["q"],layer=layer,head=h,regions=cooked,visual_mass_stable=vis>=epsilon,
                       text_committed_mass=text,**ratios))
        return out
    hook=model.model.layers[0].self_attn.register_forward_pre_hook(geometry,with_kwargs=True)
    F.scaled_dot_product_attention=wrapper
    try:
        yield info,calls,records
    finally:
        F.scaled_dot_product_attention=original
        hook.remove()
    assert len(calls)==len(model.model.layers)


def direct(model,inp,g,L,items,epsilon,active):
    with observe(model,g,L,items,epsilon,active) as (geometry,calls,regions):
        with torch.autocast(device_type="cuda",dtype=torch.float16):
            arguments={"use_cache":False} if active else {}
            encoded=model.model(inputs_embeds=inp,output_hidden_states=False,**arguments)
            raw=model.lm_head(encoded[0])[0,g:g+L].float()
    return raw,geometry,calls,regions


def validate_logits(x,raw,frame,g,quota):
    length=len(x)
    masked=torch.tensor([v==MASK for v in x],device=raw.device)
    logits=raw.clone()
    logits[:,BLOCKED]=torch.where(masked.unsqueeze(1),-torch.inf,logits[:,BLOCKED])
    arg=logits.argmax(-1)
    top1=[[j,int(arg[j])] for j in masked.nonzero().flatten().tolist()]
    conf=logits.double().softmax(-1).gather(-1,arg.unsqueeze(1)).squeeze(1)
    score=torch.full((g+length,),-torch.inf,device=raw.device,dtype=conf.dtype)
    stop=x.index(EOT) if EOT in x else length
    score[g:g+stop]=torch.where(masked[:stop],conf[:stop],-torch.inf)
    proposed=sorted(j-g for j in score.topk(quota).indices.tolist() if g<=j)
    old=frame["positions"]
    after=x.copy()
    for q in proposed:
        if x[q]==MASK:
            after[q]=int(arg[q])
    conf_gap=max((abs(float(conf[q])-p) for q,p in zip(old,frame["native_committed_confidence"],strict=True)
                   if x[q]==MASK and q<stop and p is not None),default=0)
    return dict(top1_archive_equal=top1==frame["native_candidates"],native_commit_positions_equal=proposed==old,
       native_commit_state_equal=after==frame["after"],max_selected_confidence_abs_delta=conf_gap,
       replay_commit_positions=proposed,post_filter_logits_sha256=hash_tensor(logits),raw_logits_sha256=hash_tensor(raw))


def replay(work,out,plan,previous_run):
    inner=dict(plan, source_lock=plan["source_plan"], seed=0)
    tok,m,proc=load(inner)
    audit=[];last_image=None
    image_lookup={i["image_id"]:i for i in plan["images"]}
    for state in plan["states"].values():
        t=perf_counter()
        p=plan["paths"][state["path"]]
        item=image_lookup[p["image_id"]]
        if last_image!=p["image_id"]:
            embeds,g=prefill(m,tok,proc,item)
            last_image=p["image_id"]
        geom=p["geometry"]
        visual_exact=all(g[name]==geom[name] for name in ("g0","vision_start","vision_end","processed_shapes","raw_input_ids","image_sha256"))
        lo,hi=g["vision_start"],g["vision_end"]
        newline=m.model.image_newline.to(device=embeds.device,dtype=embeds.dtype)
        sep=((embeds[0,lo:hi]==newline).all(-1)).nonzero().flatten().tolist()
        visual_exact=visual_exact and [lo+i for i in sep]==geom["visual_separator_positions"]
        frame=state["frame"]
        before=frame["before"]
        ax=dict(state_id=state["state_id"],path=state["path"],image_id=p["image_id"],forward=state["forward"],
                visual_geometry_equal=visual_exact,archived_prefill_byte_equal=g["prompt_embedding_sha256"]==geom["prompt_embedding_sha256"],
                input_ids=before,actual_nfe=0)
        if not visual_exact:
            ax.update(status="REJECTED_GEOMETRY",seconds=perf_counter()-t)
            one=dict(audit=ax,regions=[])
            audit.append(one)
            (out/(state["state_id"]+".json")).write_text(json.dumps(one,allow_nan=False))
            continue
        prompt=prompt_positions(tok,geom,item)
        groups=[(a["case_id"],a["kind"],a["lead"],view,partition(geom,prompt,before,view,tok))
                    for a in state["entries"] for view in a["views"]]
        tensor=torch.tensor(before,device=embeds.device,dtype=torch.long).unsqueeze(0)
        inp=torch.cat((embeds,m.model.embed_tokens(tensor)),dim=1)
        torch.cuda.reset_peak_memory_stats()
        saved=json.loads((previous_run/(state["state_id"]+".json")).read_bytes())["audit"]
        assert saved["status"]=="PASS" and saved["input_ids"]==before
        probe,g1,k1,region=direct(m,inp,g["g0"],p["L"],groups,plan["rules"]["visual_floor"],True)
        parity=validate_logits(before,probe,frame,g["g0"],p["L"]//p["S"])
        ok_model=(parity["raw_logits_sha256"]==saved["raw_logits_sha256"] and g1==saved["pos_id_check"]
                  and k1[0]==saved["kernel_first"])
        ok_archive=all(parity[k] for k in ("top1_archive_equal","native_commit_positions_equal","native_commit_state_equal"))
        ok=ok_model and ok_archive and ax["archived_prefill_byte_equal"] and parity["max_selected_confidence_abs_delta"]<=1e-5
        ax.update(status="PASS" if ok else "REJECTED_NATIVE_EQUIVALENCE",actual_nfe=1,
                  position_and_kernel_equal=ok_model,native_and_observed_logits_exact=ok_model,pos_id_check=g1,
                  native_kernel_input=saved["native_kernel_input"],kernel_first=k1[0],same_state_reference_readout=True,
                  exact_prompt_positions=prompt,seconds=perf_counter()-t,reserved_mib=torch.cuda.max_memory_reserved()/2**20,**parity)
        one=dict(audit=ax,regions=region)
        audit.append(one)
        temp=out/(state["state_id"]+".tmp")
        temp.write_text(json.dumps(one,allow_nan=False,separators=(",",":")))
        temp.replace(out/(state["state_id"]+".json"))
        print(state["state_id"],ax["status"],ax["max_selected_confidence_abs_delta"],flush=True)
    (out/"attention_complete.json").write_text(json.dumps(dict(states=len(audit),passing=sum(x["audit"]["status"]=="PASS" for x in audit),
                                        forwards=sum(x["audit"]["actual_nfe"] for x in audit)),indent=2)+"\n")
