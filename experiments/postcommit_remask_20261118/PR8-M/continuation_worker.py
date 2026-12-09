"""Finite frozen-panel suffix counterfactuals, gated on reviewed fixed-state evidence."""
import json
from pathlib import Path
from time import perf_counter

import torch
import runtime_e8
from runtime_e8 import load,prefill
from pr2_native_helpers import MASK,EOT,write
from region_worker import BEngine,HERE,key_regions,observed_attention


def active(before):
    stop=before.index(EOT) if EOT in before else len(before)
    return [j for j,z in enumerate(before[:stop]) if z==MASK]


def update(engine,x,p,cap,veto):
    slot=min(cap,len(active(x)))
    return engine.choose(x,p,slot,veto) if slot else None


def label(engine,model,prompt,geo,tok,case,x):
    labels=key_regions(model,prompt,geo,tok,case["image"],x)
    for j in case["reference"]:
        if x[j]!=MASK:labels[engine.g+j]="REFERENCE"
    return labels


def one(engine,tok,model,prompt,geo,case,arm,m2):
    from collections import Counter
    engine.calls=Counter()
    begin=perf_counter()
    x=case["before"].copy()
    trace=[]
    seen_eot=[f for f in range(1,case["forward"]) if f==1 and EOT in x]
    eot_t=1 if seen_eot else None
    once={"B2":"D1","B3":"D2","B4":"D3","B5":"D4","B6":"D3"}
    selected=m2["regions"].get(once.get(arm,""),[])
    if arm in once and not selected:
        return dict(status="NOT_RUN_NO_VALID_REGION")
    max_step=case["S"]
    quota=case["L"]//case["S"]
    assert quota*case["S"]==case["L"]
    for t in range(case["forward"],max_step+1):
        live=active(x)
        if not live:
            break
        q=[j for j in case["select"] if j in live]
        applies=bool(q and arm in once and t==case["forward"]+(0 if arm=="B6" else 1))
        attention=[]
        diag=engine.predict(x,"DIAGNOSTIC_COUNTERPART") if applies else None
        if applies:
            labels=label(engine,model,prompt,geo,tok,case,x)
            with observed_attention(labels,[engine.g+j for j in q],selected,attention):
                pred=engine.predict(x,"GENERATION_GUIDED")
        else:
            pred=engine.predict(x,"GENERATION_NATIVE")
        veto=case["veto"] if t==case["forward"] and arm in ("B1","B2","B3","B4","B5") else []
        free=set(live)-set(veto)
        if len(free)<min(quota,len(live)):
            return dict(status="NOT_FEASIBLE_FROZEN_VETO_QUOTA",trace=trace,forward_counts=dict(engine.calls))
        original=update(engine,x,pred,quota,[])
        planned=update(engine,x,pred,quota,veto)
        assert planned and original
        pos,token,confidence,y=planned
        w=dict(zip(pos,token))
        if t==case["forward"] and arm!="B6":
            assert original[0]==case["plan"] and original[3]==case["native_after"]
        entries=[]
        for j in q:
            guided_id=int(pred[0][j])
            raw=diag or pred
            entries.append(dict(position=j,old_id=case["virtual"][j],native_top1=int(raw[0][j]),
                 top1=guided_id,original_probability_of_selected=float(raw[1][j,guided_id]),
                 post_guidance_probability_of_selected=float(pred[1][j,guided_id]),
                 ranking_confidence=float(pred[3][j]),actual_written=w.get(j),
                 unfilled_reason=None if j in pos else "VETO" if j in veto else "OUTSIDE_CURRENT_CONFIDENCE_TOPK"))
        trace.append(dict(forward=t,before=x,virtual=[int(pred[0][j]) if z==MASK else z for j,z in enumerate(x)],
               actual_writes=pos,ids=token,confidence=confidence,after=y,queries=entries,
               veto=veto,replacements=sorted(set(pos)-set(original[0])),forward_guided=applies,
               replacement_confidence_loss=sum(original[2])-sum(confidence),attention=attention))
        x=y
        if EOT in x and eot_t is None:eot_t=t
    stop=x.index(EOT) if EOT in x else len(x)
    ids=x[:stop]
    nfe=case["forward"]-1+len(trace)
    complete=MASK not in ids
    if arm=="B0":
        assert complete and ids==case["native_ids"] and nfe==case["NFE"]
    torch.cuda.synchronize()
    return dict(status="COMPLETE" if complete else "INVALID_MASK",
                historical_prefix_forward=case["forward"]-1,nominal_max=max_step,
                trajectory_actual_nfe=nfe,actual_new_forward=sum(engine.calls.values()),
                real_execution_counts=dict(engine.calls),effective_length=len(ids),
                first_eot=[eot_t,stop] if EOT in x else None,ids=ids,text=tok.decode(ids,skip_special_tokens=True),
                trace=trace,seconds=perf_counter()-begin,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)


@torch.inference_mode()
def main():
    marker=json.loads((HERE/"reviewed_m2_gate.json").read_text())
    assert marker["status"]=="PASS_REASONABLE_CANDIDATES"
    plan=json.loads((HERE/"pr8m_state_panel.json").read_text())
    r=HERE/"continuation_results"
    r.mkdir(exist_ok=False)
    import gzip
    runtime_e8.IMAGES=HERE.parent/"PR6/images"
    tok,model,proc=load(plan)
    for case in plan["cases"]:
        if case["case"] not in ("street","baseball","toilet"):
            continue
        with gzip.open(HERE/"fixed_results"/f'{case["case"]}.json.gz',"rt") as f:
            m2=json.load(f)
        if m2["status"]!="MEASURED":continue
        prompt,geo=prefill(model,tok,proc,case["image"])
        assert geo["prompt_embedding_sha256"]==case["prefill_sha"]
        eng=BEngine(model,prompt)
        for arm in ("B0","B1","B2","B3","B4","B5","B6"):
            torch.cuda.reset_peak_memory_stats()
            record=one(eng,tok,model,prompt,geo,case,arm,m2)
            write(r/f'{case["case"]}_{arm}.json.gz',dict(case=case["case"],arm=arm,**record))
            print(case["case"],arm,record["status"],flush=True)
    write(r/"complete.json",dict(status="COMPLETE"))


if __name__=="__main__":
    main()
