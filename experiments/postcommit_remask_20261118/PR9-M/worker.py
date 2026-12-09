"""Frozen LLaDA-V semantic condition and submission-only counterfactuals."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import gzip
import json
import math
import sys

import numpy as np
import torch
import runtime_e8
from runtime_e8 import load,prefill
from pr2_native_helpers import MASK,EOT,write,digest

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"PR5"))
from pr3_worker import BEngine


def summarize(out,base,c,tok):
    top,p,lp,confidence=out
    base_top,base_p,base_lp,_=base
    x=c["before"]
    virtual=[int(top[j]) if z==MASK else z for j,z in enumerate(x)]
    stop=x.index(EOT) if EOT in x else len(x)
    metrics=[]
    for j in c["select"]:
        a,b=base_lp[j],lp[j]
        pa,pb=base_p[j],p[j]
        middle=torch.logaddexp(a,b)-math.log(2)
        js=(0.5*(pa*(a-middle).nan_to_num()).sum()+0.5*(pb*(b-middle).nan_to_num()).sum()).item()
        values,ids=b.topk(10)
        old=c["virtual"][j]
        metrics.append(dict(position=j,old_id=old,native_top1=int(base_top[j]),top1=int(top[j]),
            original_p=float(pa[old]),p=float(pb[old]),rank=1+int((b>b[old]).sum()),
            top10=ids.tolist(),top10_p=values.exp().tolist(),top10_decoded=[tok.decode([v]) for v in ids.tolist()],
            entropy=float(-(pb*b.nan_to_num(neginf=-1e30)).sum()),margin=float(values[0]-values[1]),js=max(0.,js)))
    return dict(virtual=virtual,virtual_text=tok.decode(virtual[:stop],skip_special_tokens=False),
              risk=metrics,selected_delta=sum(m["native_top1"]!=m["top1"] for m in metrics),
              full_virtual_delta=sum(a!=b for a,b in zip(virtual,c["virtual"])))


def equal_geometry(reference,variant,image,base_embed,embed):
    rs,re=reference["vision_start"],reference["vision_end"]
    vs,ve=variant["vision_start"],variant["vision_end"]
    assert (rs,re)==(vs,ve)
    assert all(reference[k]==variant[k] for k in ("image_sha256","processed_shapes","size"))
    assert torch.equal(base_embed[:,rs:re],embed[:,vs:ve])
    delta=variant["g0"]-reference["g0"]
    a,b=reference["raw_input_ids"],variant["raw_input_ids"]
    first_diff=next((i for i,(u,v) in enumerate(zip(a,b)) if u!=v),len(a))
    assert b[:first_diff]==a[:first_diff] and b[first_diff+delta:]==a[first_diff:]
    return dict(g=variant["g0"],generation_position_shift=delta,
               visual_start=vs,visual_end=ve,visual_embedding_sha=digest(embed[:,vs:ve]),
               image_sha=image["image_sha256"],insert_raw_token_position=first_diff,raw_ids=b,
               template_prompt=variant["full_prompt"],prefix_embeds_sha=variant["prompt_embedding_sha256"])


def pick(eng,x,p,cap,frozen=()):
    stop=x.index(EOT) if EOT in x else len(x)
    count=sum(v==MASK for v in x[:stop])
    quota=min(cap,count)
    if quota==0:return None,None,[],False
    native=eng.choose(x,p,quota)
    assert native
    # Do not remove an EOT or another protected special position. Guard does not force any candidate.
    token_by_position=dict(zip(native[0],native[1]))
    veto=sorted(j for j in frozen if j in token_by_position and token_by_position[j] not in (EOT,126080,126081,126346,126347,MASK))
    if not veto:return native,native,[],False
    actual=eng.choose(x,p,quota,veto)
    if actual is None:return native,native,[],True
    return actual,native,veto,False


def run_suffix(model,tok,case,arm,prompt,seed,condition,veto,output):
    x=case["before"].copy()
    L,S=case["L"],case["S"]
    first=case["forward"];cap=L//S
    eng=BEngine(model,prompt)
    f0top,f0p=seed
    stored=(torch.tensor(f0top,device=prompt.device),None,None,torch.tensor(f0p,device=prompt.device,dtype=torch.float64))
    trace=[];start=perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for f in range(first,S+1):
        stop=x.index(EOT) if EOT in x else L
        if MASK not in x[:stop]:break
        p=stored if f==first else eng.predict(x,"SUFFIX")
        result,native,dropped,fallback=pick(eng,x,p,cap,case["veto"] if veto and f==first else ())
        positions,ids,confidence,y=result
        current=[j for j in case["select"] if x[j]==MASK and j<stop]
        if arm=="B0":
            ar=case["native_suffix"][f-first]
            assert ar["real"]==x and ar["actual_after"]==y and sorted(ar["actual_writes"])==positions,(case["case"],f)
        trace.append(dict(forward=f,before=x,after=y,positions=positions,ids=ids,confidence=confidence,
                          native_positions=native[0],native_predicted_ids=native[1],
                          risk_predictions=[dict(position=j,top1=int(p[0][j]),rank_probability=float(p[3][j]),
                                         original_trigger_top1=case["virtual"][j],committed=j in positions) for j in current],
                          veto=dropped,replacement=sorted(set(positions)-set(native[0])),fallback=fallback,
                          replacement_probability_loss=sum(native[2])-sum(confidence),input_sequence_length=eng.g+L))
        x=y
    stop=x.index(EOT) if EOT in x else L
    ids=x[:stop]
    if arm=="B0":
        assert ids==case["native_ids"] and first-1+len(trace)==case["NFE"],case["case"]
    torch.cuda.synchronize()
    write(output/f"{arm}.json.gz",dict(case=case["case"],arm=arm,condition=condition,veto_policy=veto,
      status="COMPLETE" if MASK not in ids else "INVALID_MASK",ids=ids,text=tok.decode(ids,skip_special_tokens=True),
      effective_length=len(ids),first_eot=next(([r["forward"],r["after"].index(EOT)] for r in trace if EOT not in r["before"] and EOT in r["after"]),
                 [1,case["before"].index(EOT)] if EOT in case["before"] else None),
      trajectory_nfe=first-1+len(trace),historical_prefix_nfe=first-1,reused_trial_trigger=1,new_suffix_nfe=sum(eng.calls.values()),
      online_extra_conditioned_trigger=1 if condition else 0,input_prefix_tokens=eng.g,trace=trace,
      seconds=perf_counter()-start,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20))


def static_generate(model,tok,prompt,c):
    eng=BEngine(model,prompt)
    begin=perf_counter()
    L,S=c["L"],c["S"];x=[MASK]*L
    trace=[]
    torch.cuda.reset_peak_memory_stats()
    for f in range(1,S+1):
        stop=x.index(EOT) if EOT in x else L
        if MASK not in x[:stop]:break
        p=eng.predict(x,"STATIC")
        result,_,_,_=pick(eng,x,p,L//S)
        pos,ids,conf,after=result
        trace.append(dict(forward=f,before=x,after=after,positions=pos,ids=ids,confidence=conf,input_sequence_length=eng.g+L,
            EOT_argmax=[j for j in range(L) if x[j]==MASK and int(p[0][j])==EOT],
            eot_probability_all_masked=[(j,float(p[1][j,EOT])) for j in range(L) if x[j]==MASK] if f==1 else None))
        x=after
    end=x.index(EOT) if EOT in x else L
    ids=x[:end]
    torch.cuda.synchronize()
    return dict(status="COMPLETE" if MASK not in ids else "INVALID_MASK",ids=ids,text=tok.decode(ids,skip_special_tokens=True),
        trajectory_nfe=len(trace),new_static_nfe=len(trace),effective_length=len(ids),trace=trace,input_prefix_tokens=eng.g,
        first_eot=next(([f["forward"],f["after"].index(EOT)] for f in trace if EOT in f["after"]),None),
        seconds=perf_counter()-begin,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)


@torch.inference_mode()
def main():
    p=ROOT/"pr9m_plan.json"
    assert sha256(p.read_bytes()).hexdigest()==p.with_suffix(".sha256").read_text().strip()
    plan=json.loads(p.read_text())
    runtime_e8.IMAGES=ROOT.parent/"PR6/images"
    mode=sys.argv[1] if len(sys.argv)>1 else "all"
    out=ROOT/"results"
    out.mkdir(exist_ok=(mode!="all"))
    tok,model,processor=load(plan)
    cache={}
    cases={}
    for c in plan["cases"]:
        dest=out/c["case"]; dest.mkdir(exist_ok=(mode!="all"))
        embeds=[];geos=[];geom=[]
        for a,pr in enumerate(c["prompts"]):
            image=dict(c["image"],prompt=pr)
            t=perf_counter()
            em,geo=prefill(model,tok,processor,image)
            torch.cuda.synchronize()
            secs=perf_counter()-t
            if a==0:assert geo["prompt_embedding_sha256"]==c["prefill_sha"]
            checked=equal_geometry(geos[0] if geos else geo,geo,image,embeds[0].to(em.device) if embeds else em,em)
            checked.update(arm=f"P{a}",prefill_seconds=secs,position_ids=list(range(geo["g0"],geo["g0"]+c["L"])),
                position_rule="Default contiguous cache_position from locked full-window model; use_cache false",attention="full noncausal SDPA")
            assert checked["generation_position_shift"]==c["prompt_append_counts"][a],(c["case"],a,checked)
            geos.append(geo);geom.append(checked);embeds.append(em.cpu())
            del em
        assert len({(g["g"],g["insert_raw_token_position"]) for g in geom[1:]})==1
        if mode in ("all","fixed"):
            reports=[];seeds=[]
            for a,em in enumerate(embeds):
                e=BEngine(model,em.to("cuda"))
                torch.cuda.reset_peak_memory_stats()
                then=perf_counter()
                p=e.predict(c["before"],"D")
                torch.cuda.synchronize()
                secs=perf_counter()-then
                if a==0:
                    base=p
                    expected,_,_,_=pick(e,c["before"],p,c["L"]//c["S"])
                    assert expected[0]==c["plan"] and expected[3]==c["native_after"]
                desc=summarize(p,base,c,tok)
                if a==0:assert desc["virtual"]==c["virtual"]
                desc.update(arm=f"D{a}",seconds=secs,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                            full_vocab_logprob=f"D{a}_risk_logp.npy.gz",nfe=1,prefix_tokens=e.g)
                with gzip.open(dest/desc["full_vocab_logprob"],"wb") as fd:
                    np.save(fd,p[2][c["select"]].cpu().numpy(),allow_pickle=False)
                reports.append(desc)
                seeds.append([p[0].tolist(),p[3].tolist()])
                del p
            del base
            write(dest/"fixed.json",dict(case=c["case"],geometry=geom,reports=reports,seeds=seeds,
                  native_prefill_and_F0_matches=True,body_state_untouched=True))
            print(c["case"],"D0-D5 COMPLETE",flush=True)
        else:
            saved=json.loads((dest/"fixed.json").read_text()); seeds=saved["seeds"]
            assert [g["prefix_embeds_sha"] for g in geom]==[g["prefix_embeds_sha"] for g in saved["geometry"]]
        cases[c["case"]]=embeds,seeds
    if mode=="fixed":return
    for c in plan["cases"]:
        dest=out/c["case"];embeds,seeds=cases[c["case"]]
        for arm,(condition,veto) in plan["branches"].items():
            if (dest/f"{arm}.json.gz").exists():continue
            run_suffix(model,tok,c,arm,embeds[condition].to("cuda"),seeds[condition],condition,veto,dest)
            print(c["case"],arm,"COMPLETE",flush=True)
    for c in plan["cases"]:
        dest=out/c["case"];embeds,seeds=cases[c["case"]]
        for a,pr in enumerate(c["prompts"][:5]):
            arm=f"S{a}"
            identity=c["image"]["image_id"],c["L"],c["S"],pr
            if identity not in cache:cache[identity]=(c["case"],static_generate(model,tok,embeds[a].to("cuda"),c))
            source,record=cache[identity]
            if a==0:assert record["ids"]==c["native_ids"] and record["trajectory_nfe"]==c["NFE"]
            write(dest/f"{arm}.json.gz",dict(case=c["case"],arm=arm,condition=a,**record,
                  static_reused_from_case=source if source!=c["case"] else None))
            print(c["case"],arm,"COMPLETE",flush=True)
    write(out/"complete.json",dict(status="COMPLETE",cases=4,budget=plan["budget"]))


if __name__=="__main__":
    main()
