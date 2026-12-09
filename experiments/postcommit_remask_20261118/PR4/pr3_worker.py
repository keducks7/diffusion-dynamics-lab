"""Native LLaDA-V budget controls and frozen-state revision branches."""
import argparse
from collections import Counter
from hashlib import sha256
import inspect
import json
import os
from pathlib import Path
from textwrap import dedent
from time import perf_counter

import torch
from runtime_e8 import load, prefill
from pr2_native_helpers import MASK, EOT, BANNED, NATIVE_TOPK, Trace, digest, write

ROOT=Path(__file__).resolve().parent
ARMS=("B0","B1","B2","B3","B4")
ALLOWED_BLOCKED=(126081,126080,126346,126347)


def observed_generator(model, observer):
    native=inspect.unwrap(model.generate_with_embeds)
    source=inspect.getsource(native)
    original="x_embeds[transfer_index] = x0_embeds[transfer_index]"
    assert source.count(original)==1 and source.count(NATIVE_TOPK)==1
    call="pr3_record(x, x0, logits, confidence, transfer_index, inputs_embeds.shape[1], gen_length)"
    patched=source.replace(original,call+"\n                    "+original)
    env=dict(native.__globals__,pr3_record=observer)
    exec(compile(dedent(patched),"<PR3 native write observer>","exec"),env)
    return env[native.__name__].__get__(model)


class AObserver(Trace):
    def __init__(self,model,reference,length):
        super().__init__(model,reference)
        self.length=length

    def record(self,x,x0,logits,confidence,transfer_index,g,L):
        t=perf_counter()
        before=x[0,g:g+L].tolist()
        path_positions=transfer_index[0,g:g+L].nonzero().flatten().tolist()
        predicted=x0[0,g:g+L].tolist()
        all_mask=[j for j,z in enumerate(before) if z==MASK]
        after=before.copy()
        for j in path_positions:
            after[j]=predicted[j]
        valid=[j for j in path_positions if before[j]==MASK and predicted[j]!=MASK]
        raw=logits[0,g:g+L]
        if not self.frames:
            r=self.reference
            a=raw[all_mask].float().log_softmax(-1)
            entropy=-(a.exp()*a.nan_to_num(neginf=-1e30)).sum(-1)
            top,ids=a.topk(5,dim=-1)
            expected=sorted(r["prediction_rows"],key=lambda z:z["pos"])
            self.f1=dict(before_equal=before==r["before"],prefill_equal=self.geometry["prompt_embedding_sha256"]==r["prefill_sha"],
                 visual_geometry_equal=all(self.geometry[k]==r["geometry"][k] for k in r["geometry"]),
                 layer31_bytes_equal=self.layer31_hash==r["layer31_sha256"],
                 top1_equal=[[j,predicted[j]] for j in all_mask]==r["native_candidates"],
                 top5_equal=ids.tolist()==[z["top_ids"] for z in expected],
                 max_entropy_error=max(abs(a-z["entropy"]) for a,z in zip(entropy.tolist(),expected,strict=True)),
                 max_top5_probability_error=max(abs(a-b) for obs,z in zip(top.exp().tolist(),expected)
                                                    for a,b in zip(obs,z["top_probs"])),
                 logits_sha=digest(raw),archive_logit_witness=r["probe_sha"])
            check=self.f1
            check["pass"]=all(check[k] for k in ("before_equal","prefill_equal","visual_geometry_equal","layer31_bytes_equal",
                                                "top1_equal","top5_equal")) and max(check["max_entropy_error"],check["max_top5_probability_error"])<=1e-5 and (
                r["probe_sha"] is None or check["logits_sha"]==r["probe_sha"])
            if not check["pass"]:
                raise RuntimeError("A F1 equivalence failed")
        selected=raw[valid].float().log_softmax(-1)
        entropy=(-(selected.exp()*selected.nan_to_num(neginf=-1e30)).sum(-1)).tolist()
        self.frames.append(dict(forward=self.model_forwards,before=before,after=after,
              positions=path_positions,proposed=[predicted[j] for j in path_positions],actual_writes=valid,
              natural_write_count=len(valid),native_candidates=[[j,predicted[j]] for j in all_mask],
              committed_p=confidence[0,g:g+L][valid].tolist(),committed_entropy=entropy,
              mask_count=len(all_mask)))
        self.trace_seconds+=perf_counter()-t


def first_eot(frames):
    return next(((f["forward"],f["after"].index(EOT)) for f in frames if EOT in f["after"]),(None,None))


def run_a(m,tok,processor,a,out):
    row=a["image"]
    L=a["L"]
    start=perf_counter()
    prompt,geometry=prefill(m,tok,processor,row)
    vision=perf_counter()-start
    records={}
    for arm,steps in a["arms"].items():
        trace=AObserver(m,a["reference"],L)
        trace.geometry=geometry
        generate=observed_generator(m,trace.record)
        first=m.model.register_forward_pre_hook(trace.begin,with_kwargs=True)
        layer=m.model.layers[31].register_forward_hook(trace.first_last_layer)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        then=perf_counter()
        dest=out/f"{row['image_id']}_{arm}.json.gz"
        try:
            answer=generate(prompt,steps=steps,gen_length=L,block_length=L,temperature=0.0,tokenizer=tok,stopping_criteria=["<|eot_id|>"])
        except Exception as error:
            write(out/f"{row['image_id']}_{arm}.failed.json",dict(error=repr(error),f1=trace.f1,nfe=trace.model_forwards))
            raise
        finally:
            first.remove()
            layer.remove()
        torch.cuda.synchronize()
        nfe=trace.model_forwards
        assert 0<nfe==len(trace.frames)<=steps
        native=trace.frames[-1]["after"]
        end=native.index(EOT) if EOT in native else L
        ids=answer[0].tolist()
        assert ids==native[:end]
        valid=MASK not in ids and not set(ids)&BANNED
        expected=[MASK]*L
        for i,f in enumerate(trace.frames,1):
            assert f["forward"]==i and f["before"]==expected
            expected=expected.copy()
            for j,tokid in zip(f["positions"],f["proposed"],strict=True):
                expected[j]=tokid
            assert expected==f["after"]
        if arm=="A1":
            assert all(f["natural_write_count"]==1 for f in trace.frames)
        metric=dict(status="COMPLETE" if valid else "INVALID_EFFECTIVE_MASK_OR_SPECIAL", phase="A",arm=arm,
            image_id=row["image_id"],L=L,B=L,S=steps,ref_threshold_path=a["threshold_path"],threshold_reference_nfe=a["threshold_nfe"],
            nfe=nfe,nfe_delta_to_threshold=nfe-a["threshold_nfe"],ids=ids,raw_ids=native,text=tok.decode(ids,skip_special_tokens=True),
            first_eot=first_eot(trace.frames),seconds=perf_counter()-then,vision_seconds_once_for_pair=vision,
            trace_seconds=trace.trace_seconds,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,f1=trace.f1,trace=trace.frames)
        records[arm]=metric
        write(dest,metric)
        print("A",L,row["image_id"],arm,nfe,metric["status"],flush=True)
    one,two=records.values()
    fields=("before","positions","proposed","after")
    identical=one["nfe"]==two["nfe"] and all(all(a[k]==b[k] for k in fields)
             for a,b in zip(one["trace"],two["trace"]))
    write(out/f"{row['image_id']}_equivalence.json",dict(A1_A2_full_schedule_and_state_equal=identical,
        output_ids_equal=one["ids"]==two["ids"],L=L,image_id=row["image_id"]))


class BEngine:
    def __init__(self,m,prompt):
        self.m=m
        self.prompt=prompt
        self.g=prompt.shape[1]
        self.calls=Counter()

    def predict(self,state,tag):
        t=torch.tensor([state],device=self.prompt.device)
        embeddings=torch.cat((self.prompt,self.m.model.embed_tokens(t)),1)
        mask_pattern=self.m.model.embed_tokens(t.new_tensor([MASK]))
        assert torch.equal((torch.abs(embeddings[:,self.g:]-mask_pattern)<1e-5).all(-1),t.eq(MASK))
        with torch.autocast("cuda",dtype=torch.float16):
            h=self.m.model(inputs_embeds=embeddings,output_hidden_states=False)[0]
            raw=self.m.lm_head(h).float()[0,self.g:]
        self.calls[tag]+=1
        masked=t[0].eq(MASK)
        for token in ALLOWED_BLOCKED:
            raw[masked,token]=-torch.inf
        lp=raw.double().log_softmax(-1)
        p=raw.double().softmax(-1)
        top=raw.argmax(-1)
        confidence=p.gather(1,top[:,None]).flatten()
        return top,p,lp,confidence

    def choose(self,before,output,quota,veto=()):
        top,p,lp,c=output
        stop=before.index(EOT) if EOT in before else len(before)
        eligible=[j for j in range(stop) if before[j]==MASK and j not in veto]
        if len(eligible)<quota:
            return None
        scores=c.new_full((self.g+len(before),),-torch.inf)
        indexes=[self.g+j for j in eligible]
        scores[indexes]=c[eligible]
        positions=sorted((scores.topk(quota).indices-self.g).tolist())
        ids=top[positions].tolist()
        if BANNED.intersection(ids):
            return None
        after=before.copy()
        for j,i in zip(positions,ids,strict=True):
            after[j]=i
        return positions,ids,c[positions].tolist(),after

    def detail(self,state,output,watch,expected):
        top,p,lp,c=output
        rows=[]
        for j in watch:
            if state[j]!=MASK:
                rows.append(dict(position=j,is_mask=False,before_id=state[j],old_id=expected[j]))
                continue
            prior=expected[j]
            raw=lp[j]
            best,ids=raw.topk(5)
            rows.append(dict(position=j,is_mask=True,old_id=prior,top1=int(top[j]),top1_p=float(c[j]),
                 old_p=float(p[j,prior]),top5_ids=ids.tolist(),top5_p=best.exp().tolist(),
                 entropy=float(-(raw.nan_to_num(neginf=-1e30)*p[j]).sum()),margin=float(best[0]-best[1])))
        return rows


def revise(e,c,arm,shared,tok):
    t=perf_counter()
    x=c["state"].copy()
    budget=c["budget"]
    remask=c["ordinary"]["positions"] if arm=="B4" else c["remask"] if arm in ("B2","B3") else []
    veto=c["veto"] if arm in ("B1","B3","B4") else []
    quotas=budget["remask"] if remask else budget["native"]
    expected={j:c["virtual"][j] for j in set(c["left"]+c["right"]+list(remask))}
    watch=sorted(expected)
    frames=[]
    status="COMPLETE"
    evaluated_last_forward=c["F"]-1
    for i,q in enumerate(quotas):
        F=c["F"]+i
        proposed=shared if i==0 else e.predict(x,arm)
        evaluated_last_forward=F
        select=e.choose(x,proposed,q,veto if i==0 else ())
        if select is None:
            status="NOT_FEASIBLE_LEGAL_CAPACITY_OR_CANDIDATE"
            break
        pos,ids,prob,after=select
        model_writes=after.copy()
        revoked=[]
        if i==0:
            for j in remask:
                assert x[j]==c["state"][j]!=MASK and j not in pos
                revoked.append([j,x[j]])
                after[j]=MASK
        if arm=="B0":
            native=c["native_suffix"][i]
            exact=(x==native["before"] and pos==native["positions"] and ids==native["proposed"] and after==native["after"])
            if not exact:
                status="NOT_RUN_B0_REPLAY_MISMATCH"
        details=e.detail(x,proposed,watch,expected)
        frames.append(dict(forward=F,after=after,before=x,positions=pos,ids=ids,probabilities=prob,
            natural_write_count=q,extra_natural_writes=q-budget["native"][i],remasked=revoked,
            veto=veto if i==0 else [],after_natural_commit=model_writes,target_predictions=details))
        x=after
        if status!="COMPLETE":
            break
        end=x.index(EOT) if EOT in x else len(x)
        active=x[:end].count(MASK)
        remaining=sum(quotas[i+1:])
        if active==0 and remaining:
            status="NFE_MISMATCH_NATIVE_EOT_STOP"
            break
        if active!=remaining:
            status="NOT_FEASIBLE_FROZEN_QUOTA_AFTER_EOT_CHANGE" if end!=budget["stable_eot"] else "NOT_FEASIBLE_BUDGET_CHAIN"
            break
    result_nfe=evaluated_last_forward
    end=x.index(EOT) if EOT in x else len(x)
    ids=x[:end]
    if status=="COMPLETE" and (result_nfe!=c["actual_nfe"] or MASK in ids or BANNED.intersection(ids)):
        status="NOT_FEASIBLE_INCOMPLETE"
    if arm=="B0" and status=="COMPLETE" and (x!=c["native_raw_ids"] or ids!=c["native_ids"]):
        status="NOT_RUN_B0_REPLAY_MISMATCH"
    return dict(status=status,arm=arm,case_id=c["case_id"],image_id=c["image_id"],L=c["L"],S=c["S"],nfe=result_nfe,
        ids=ids,raw_ids=x,text=tok.decode(ids,skip_special_tokens=True),final_mask=ids.count(MASK),eot=end if end<len(x) else None,native_eot_position_unchanged=end==budget["stable_eot"],
        real_remask=remask,revoked_count=sum(len(f["remasked"]) for f in frames),
        natural_writes=sum(f["natural_write_count"] for f in frames),
        extra_natural_writes=sum(f["extra_natural_writes"] for f in frames),
        all_revoked_restored=all(x[j]==c["state"][j] for j in remask) if remask else None,
        changed_full_ids=sum(a!=b for a,b in zip(x,c["native_raw_ids"],strict=True)),
        seconds_excluding_shared_trigger=perf_counter()-t,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,trace=frames)


def run_b(m,tok,processor,c,out):
    started=perf_counter()
    prompt,geo=prefill(m,tok,processor,c["image"])
    vision=perf_counter()-started
    assert all(geo[k]==v for k,v in c["geometry"].items())
    x=c["state"]
    assert sha256(json.dumps(x,separators=(",",":")).encode()).hexdigest()==c["state_sha256"]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    e=BEngine(m,prompt)
    t=perf_counter()
    shared=e.predict(x,"trigger")
    torch.cuda.synchronize()
    trigger_time=perf_counter()-t
    base=c["native_suffix"][0]
    native=e.choose(x,shared,len(base["positions"]))
    full_virtual=[int(i) if old==MASK else old for i,old in zip(shared[0].tolist(),x)]
    matched=(native is not None and native[0]==base["positions"] and native[1]==base["proposed"] and
             native[3]==base["after"] and full_virtual==c["virtual"] and
             max(abs(a-b) for a,b in zip(native[2],base["native_committed_confidence"]))<=1e-5)
    proof=dict(case_id=c["case_id"],status="PASS" if matched else "NOT_RUN_TRIGGER_MISMATCH",vision_seconds=vision,
               trigger_seconds=trigger_time,virtual_equal=full_virtual==c["virtual"],geometry_match=True,
               pending=c["veto"],remask=c["remask"],
               trigger_peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    write(out/f"{c['case_id']}_validation.json",proof)
    arms=[]
    for arm in ARMS:
        if not matched:
            arms.append(dict(arm=arm,status="NOT_RUN_NATIVE_REPLAY_GATE"))
        elif arm=="B4" and c["ordinary"] is None:
            arms.append(dict(arm=arm,status="NOT_RUN_NO_LEGAL_MATCH"))
        else:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            result=revise(e,c,arm,shared,tok)
            torch.cuda.synchronize()
            arms.append(result)
            if arm=="B0" and result["status"]!="COMPLETE":
                matched=False
        print("B",c["case_id"],arm,arms[-1]["status"],flush=True)
        write(out/f"{c['case_id']}_arms.json.gz",dict(case_id=c["case_id"],arms=arms))
    write(out/f"{c['case_id']}_cost.json",dict(case_id=c["case_id"],vision_seconds=vision,trigger_seconds=trigger_time,
         shared_trigger_forwards=1,actual_forwards_by_arm=dict(e.calls),total_forwards=sum(e.calls.values())))


@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--length",type=int,choices=[128,256],required=True)
    p=ap.parse_args()
    plan_file=ROOT/"plan.json"
    assert sha256(plan_file.read_bytes()).hexdigest()==(ROOT/"plan.sha256").read_text().strip()
    plan=json.loads(plan_file.read_text())
    out=ROOT/f"L{p.length}"
    out.mkdir(exist_ok=False)
    t=perf_counter()
    tok,m,processor=load(plan)
    write(out/"model_load.json",dict(seconds=perf_counter()-t,gpu=os.environ["CUDA_VISIBLE_DEVICES"]))
    for a in plan["A"]:
        if a["L"]==p.length:
            run_a(m,tok,processor,a,out)
    for c in plan["B"]:
        if c["L"]==p.length:
            run_b(m,tok,processor,c,out)
    write(out/"complete.json",dict(L=p.length,phase_A=sum(a["L"]==p.length for a in plan["A"]),
        phase_B=sum(c["L"]==p.length for c in plan["B"])))


if __name__=="__main__":
    main()
