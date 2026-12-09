"""One-round old-ID exclusion on fixed PR3 trigger, quotas, and positions."""
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import torch

from probe import ROOT, save
from pr3_worker import BEngine, BANNED, EOT, MASK
from runtime_e8 import load, prefill

ARMS=("C3","C4","C5")


def masked_choice(engine,x,output,quota,position,old,force):
    top,p,lp,c=output
    assert x[position]==MASK and 0<=old<p.shape[-1]
    stop=x.index(EOT) if EOT in x else len(x)
    legal=[j for j in range(stop) if x[j]==MASK]
    if position not in legal or quota>len(legal) or quota<1:
        return None
    # Propose the highest original-probability legal non-old ID only at the
    # revoked position. Score its absolute probability from the original model.
    rp=p[position].clone()
    rp[list(BANNED|{old})]=-torch.inf
    new=int(rp.argmax())
    if not torch.isfinite(rp[new]) or float(rp[new])<=0:
        return None
    scores=c.new_full((engine.g+len(x),),-torch.inf)
    scores[[engine.g+j for j in legal]]=c[legal]
    scores[engine.g+position]=-torch.inf if force else p[position,new]
    chosen=[j-engine.g for j in scores.topk(quota-int(force)).indices.tolist()]
    if force:
        chosen.append(position)
    positions=sorted(chosen)
    ids=[new if j==position else int(top[j]) for j in positions]
    if set(ids)&BANNED:
        return None
    out=x.copy()
    for j,new_id in zip(positions,ids):
        assert out[j]==MASK
        out[j]=new_id
    log=dict(restricted_position=position,old_id=old,old_original_p=float(p[position,old]),
             alternative_id=new,alternative_original_p=float(p[position,new]),
             original_top1=int(top[position]),logit_gap=float(lp[position,old]-lp[position,new]),
             alternative_committed=position in positions,forced=force,old_id_was_top1=int(top[position])==old,
             original_probabilities_used_for_ranking=True)
    return (positions,ids,[float(p[j,v]) for j,v in zip(positions,ids)],out),log


def continue_case(e,case,arm,reference,probe,shared,tok):
    wall=perf_counter()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    F=case["F"]
    remask=case["ordinary"]["positions"] if arm=="C5" else case["remask"]
    assert len(remask)==1
    j=remask[0]
    quotas=case["budget"]["remask"]
    x=case["state"].copy()
    old=x[j]
    expected={k:case["virtual"][k] for k in set(case["left"]+case["right"])}
    expected[j]=old
    watched=sorted(expected)
    frames=[]
    status="COMPLETE"
    restricted=None
    parity=None
    logical=F-1
    n_before=e.calls[arm]
    for i,quota in enumerate(quotas):
        current=F+i
        score=shared if i==0 else e.predict(x,arm)
        logical=current
        restriction=None
        if i==1:
            # The first reforecast must have exactly the same observables as the
            # corresponding PR3 branch, including real writes before masking scores.
            raw=e.choose(x,score,quota)
            anchor=next(z for z in reference[1]["target_predictions"] if z["position"]==j)
            row=e.detail(x,score,[j],{j:old})[0]
            parity=dict(state_equal=x==reference[1]["before"],top5_equal=row["top5_ids"]==anchor["top5_ids"],
                old_p_abs_diff=abs(row["old_p"]-anchor["old_p"]),
                native_next_commit_equal=raw is not None and raw[0]==reference[1]["positions"] and raw[1]==reference[1]["ids"])
            if arm!="C5":
                assert probe["valid"]
                parity["probe_top10_equal"]=score[2][j].topk(10).indices.tolist()==probe["top10_ids"]
            if not (parity["state_equal"] and parity["top5_equal"] and parity["native_next_commit_equal"]
                    and parity.get("probe_top10_equal",True) and parity["old_p_abs_diff"]<=1e-5):
                status="NOT_RUN_REFORECAST_MISMATCH"
                break
            out=masked_choice(e,x,score,quota,j,old,force=arm=="C4")
            if out is None:
                status="NOT_FEASIBLE_NO_LEGAL_ALTERNATIVE_OR_QUOTA"
                break
            choice,restriction=out
            restricted=dict(restriction,forward=current)
        else:
            choice=e.choose(x,score,quota,case["veto"] if i==0 else ())
        if choice is None:
            status="NOT_FEASIBLE_LEGAL_CAPACITY_OR_CANDIDATE"
            break
        positions,ids,prob,after=choice
        natural=after.copy()
        revoked=[]
        if i==0:
            assert x[j]==old and j not in positions
            revoked=[[j,old]]
            after[j]=MASK
            if not (positions==reference[0]["positions"] and ids==reference[0]["ids"] and
                    after==reference[0]["after"] and natural==reference[0]["after_natural_commit"]):
                status="NOT_RUN_TRIGGER_COMMIT_MISMATCH"
                break
        details=e.detail(x,score,watched,expected)
        frames.append(dict(forward=current,before=x,after=after,after_natural_commit=natural,positions=positions,
            ids=ids,committed_p=prob,remasked=revoked,veto=case["veto"] if i==0 else [],
            restriction=restriction,watch=details,actual_natural_writes=len(positions),
            extra_natural_writes=quota-case["budget"]["native"][i]))
        x=after
        end=x.index(EOT) if EOT in x else len(x)
        active=x[:end].count(MASK)
        remaining=sum(quotas[i+1:])
        if active==0 and remaining:
            status="NFE_MISMATCH_NATIVE_EOT_STOP"
            break
        if active!=remaining:
            status="NOT_FEASIBLE_FROZEN_QUOTA_AFTER_EOT_CHANGE" if end!=case["budget"]["stable_eot"] else "NOT_FEASIBLE_BUDGET_CHAIN"
            break
    end=x.index(EOT) if EOT in x else len(x)
    final=x[:end]
    if status=="COMPLETE" and (logical!=case["actual_nfe"] or MASK in final or BANNED.intersection(final) or not restricted):
        status="NOT_FEASIBLE_INCOMPLETE"
    old_commit=next((f["forward"] for f in frames[1:] if j in f["positions"] and f["ids"][f["positions"].index(j)]==old),None)
    new_commit=next((f["forward"] for f in frames[1:] if restricted and j in f["positions"]
                     and f["ids"][f["positions"].index(j)]==restricted["alternative_id"]),None)
    torch.cuda.synchronize()
    return dict(case_id=case["case_id"],arm=arm,image_id=case["image_id"],status=status,logical_nfe=logical,
         native_nfe=case["actual_nfe"],actual_new_branch_forward=e.calls[arm]-n_before,
         shared_trigger_reused=bool(frames),restored_old=x[j]==old,old_commit_forward=old_commit,
         alternative_commit_forward=new_commit,alternative_persisted=bool(restricted and j<end and x[j]==restricted["alternative_id"]),
         slot_position=j,slot_final_id=x[j],restriction=restricted,restriction_count=int(restricted is not None),first_reforecast_parity=parity,
         ids=final,raw_ids=x,text=tok.decode(final,skip_special_tokens=True),valid_content=(status=="COMPLETE"),
         eot_position=end if end<len(x) else None,final_mask_count=final.count(MASK),
         extra_natural_writes=sum(f["extra_natural_writes"] for f in frames),
         natural_writes_suffix=sum(f["actual_natural_writes"] for f in frames),
         seconds=perf_counter()-wall,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,trace=frames)


@torch.inference_mode()
def main():
    p=ROOT/"revision_plan.json"
    assert sha256(p.read_bytes()).hexdigest()==(ROOT/"revision_plan.sha256").read_text().strip()
    plan=json.loads(p.read_text())
    assert plan["gate"]["status"]=="PASS" and len(plan["cases"])==6
    out=ROOT/"revision_results"
    out.mkdir(exist_ok=False)
    t=perf_counter()
    tok,m,processor=load(plan)
    save(out/"load.json",dict(seconds=perf_counter()-t))
    for tag,bundle in plan["cases"].items():
        c=bundle["case"]
        t=perf_counter()
        prompt,geo=prefill(m,tok,processor,c["image"])
        torch.cuda.synchronize()
        vision=perf_counter()-t
        assert all(geo[k]==v for k,v in c["geometry"].items())
        x=c["state"]
        assert sha256(json.dumps(x,separators=(",",":")).encode()).hexdigest()==c["state_sha256"]
        e=BEngine(m,prompt)
        t=perf_counter()
        shared=e.predict(x,"trigger")
        torch.cuda.synchronize()
        trigger_seconds=perf_counter()-t
        native=e.choose(x,shared,c["budget"]["native"][0])
        original=c["native_suffix"][0]
        virtual=[int(i) if z==MASK else z for i,z in zip(shared[0].tolist(),x)]
        match=native is not None and (native[0]==original["positions"] and native[1]==original["proposed"] and
            native[3]==original["after"] and virtual==c["virtual"] and
            max(abs(a-b) for a,b in zip(native[2],original["native_committed_confidence"]))<=1e-5)
        save(out/f"{tag}_gate.json",dict(native_trigger_pass=match,image_id=c["image_id"],vision_seconds=vision,
                                         trigger_seconds=trigger_seconds,shared_trigger_forward=1))
        results=[]
        for arm in ARMS:
            prior="B4" if arm=="C5" else "B3"
            if prior not in bundle["expected"]:
                r=dict(case_id=tag,arm=arm,image_id=c["image_id"],status="NOT_RUN_NO_LEGAL_MATCH",actual_new_branch_forward=0)
            elif not match:
                r=dict(case_id=tag,arm=arm,image_id=c["image_id"],status="NOT_RUN_NATIVE_TRIGGER_MISMATCH",actual_new_branch_forward=0)
            else:
                r=continue_case(e,c,arm,bundle["expected"][prior],bundle["probe"],shared,tok)
            results.append(r)
            print(tag,arm,r["status"],r.get("logical_nfe"),flush=True)
            save(out/f"{tag}_arms.json",dict(case_id=tag,arms=results))
        save(out/f"{tag}_cost.json",dict(actual_forward_calls=dict(e.calls),new_forwards=sum(e.calls.values()),
                                         vision_seconds=vision,trigger_seconds=trigger_seconds))
        del e,shared,prompt
    save(out/"complete.json",dict(states=len(plan["cases"])))


if __name__=="__main__":
    main()
