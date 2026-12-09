"""Fixed-quota LLaDA-V generation. Only the native transfer selection hook is edited."""
from collections import Counter
import hashlib
import inspect
import json
from pathlib import Path
from textwrap import dedent
from time import perf_counter

import torch

from policy import choose, apply
from pr2_native_helpers import write, NATIVE_TOPK, MASK, EOT
from runtime_e8 import load, prefill
from virtual import Detector

ROOT=Path(__file__).resolve().parent


def observer_sampler(model, selector):
    native=inspect.unwrap(model.generate_with_embeds)
    code=inspect.getsource(native)
    hook="x_embeds[transfer_index] = x0_embeds[transfer_index]"
    assert code.count(hook)==1 and code.count(NATIVE_TOPK)==1
    call="transfer_index = _pr6_pick(x, x0, logits, confidence, transfer_index, inputs_embeds.shape[1], gen_length, x_embeds, x0_embeds, mask_index)"
    after="x[transfer_index] = x0[transfer_index]"
    assert code.count(after)==1
    src=code.replace(hook,call+"\n                    "+hook).replace(after,after+
        "\n                    _pr6_after(x, x_embeds)")
    context=dict(native.__globals__,_pr6_pick=selector[0],_pr6_after=selector[1])
    exec(compile(dedent(src),"<PR6 preserve native sampling, replace post-TopK transfer selection>","exec"),context)
    return context[native.__name__].__get__(model)


def first_stop(frames):
    return next(((r["forward"],r["after"].index(EOT)) for r in frames if EOT in r["after"]),None)


def run_arm(model,tok,prefill_embeds,det,case,arm,matched=None,geometry=None):
    frames=[]
    calls=[]
    prior={}
    seconds=0.
    placeholder_audit=[]
    live_audit=None
    L=case["L"]
    def track(module,args,kwargs):
        assert kwargs.get("past_key_values") is None and kwargs.get("attention_mask") is None
        assert "inputs_embeds" in kwargs
        calls.append(True)

    def select(x,x0,logits,confs,native,g,length,xemb,x0emb,mask_index):
        nonlocal prior,seconds,live_audit
        begin=perf_counter()
        assert length==L and g==prefill_embeds.shape[1] and len(calls)==len(frames)+1
        prefix=native[0,:g].nonzero().flatten()
        if prefix.numel():
            selected=native[0].nonzero().flatten()
            top_scores,top_raw=torch.topk(confs[0],k=len(selected))
            assert set(top_raw.tolist())==set(selected.tolist())
            assert torch.isneginf(confs[0,prefix]).all() and not mask_index[0,prefix].any()
            assert torch.equal(x[0,prefix],x0[0,prefix])
            assert torch.equal(xemb[0,prefix],x0emb[0,prefix])
            clean=lambda t:[float(z) if float("-inf")<z<float("inf") else "-inf" if z==float("-inf") else "NONFINITE" for z in t.tolist()]
            data=dict(forward=len(calls),generation_start=g,generation_stop=g+L,
                input_id_tracker=x[0].tolist(),prefix_inputs_are_multimodal=True,geometry=geometry,
                mask_positions=mask_index[0].nonzero().flatten().tolist(),
                native_planned_quota=len(selected),raw_topk_indices=top_raw.tolist(),raw_topk_scores=clean(top_scores),
                raw_confidence=clean(confs[0]),non_mask_positions_are_negative_infinity=bool(torch.isneginf(confs[~mask_index]).all()),
                legal_finite_generation_masks=int((torch.isfinite(confs[:,g:g+L])&mask_index[:,g:g+L]).sum()),
                prefix_placeholder_positions=prefix.tolist(),eot_before=x[0,g:g+L].tolist().index(EOT) if EOT in x[0,g:g+L].tolist() else None)
            live_audit=(data,x[0].clone(),xemb[0,:g].clone())
            placeholder_audit.append(data)
        before=x[0,g:g+L].tolist()
        preds=x0[0,g:g+L].tolist()
        native_slots=native[0,g:g+L].nonzero().flatten().tolist()
        conf_cpu=confs[0,g:g+L].tolist()
        confidence=[float(p) if float("-inf")<p<float("inf") and before[i]==MASK else None for i,p in enumerate(conf_cpu)]
        if arm=="B0":
            slots=native_slots
            control=dict(deferred=0,deferred_positions=[],replacement_positions=[],confidence_mass_loss=0.,confidence_rank_loss=0,fallback_used=False)
        else:
            reference=None
            if matched is not None:
                step=len(frames)
                reference=matched[step] if step<len(matched) else dict(deferred=0,dropped_confidence_mean=0.,dropped_rank_mean=0.,confidence_mass_loss=0.,confidence_rank_loss=0)
            slots,control=choose(det,before,preds,confidence,native_slots,arm,reference)
        assert len(slots)==len(native_slots)
        after=apply(before,preds,slots)
        virtual=apply(before,preds,(i for i,z in enumerate(before) if z==MASK))
        reforecast=[]
        for j,old in prior.items():
            assert before[j]==MASK
            lp=logits[0,g+j].float().log_softmax(-1)
            reforecast.append(dict(position=j,prior_top1=old,current_top1=preds[j],changed=old!=preds[j],
                old_probability=float(lp[old].exp()),entropy=float(-(lp.exp()*lp.nan_to_num(neginf=-1e30)).sum())))
        prior={j:preds[j] for j in control["deferred_positions"]}
        frame=dict(forward=len(calls),real=before,virtual=virtual,planned_positions=slots,original_planned_positions=native_slots,
            actual_writes=[j for j in slots if before[j]==MASK and preds[j]!=MASK],after=after,
            adjusted_candidates=control,reforecast_from_previous=reforecast)
        if arm!="B0":
            measured=sorted(set(native_slots+slots+control["deferred_positions"]))
            for step in range(0,len(measured),16):
                group=measured[step:step+16]
                lp=logits[0,[g+j for j in group]].float().log_softmax(-1)
                ent=-(lp.exp()*lp.nan_to_num(neginf=-1e30)).sum(-1)
                top=lp.topk(2,dim=-1).values
                frame.setdefault("write_diagnostics",[]).extend(dict(position=j,p=confidence[j],entropy=ent[k].item(),margin=float(top[k,0]-top[k,1])) for k,j in enumerate(group))
        frames.append(frame)
        if arm=="B0":
            expected=case["trace"][len(frames)-1]
            assert (frame["real"],frame["virtual"],frame["planned_positions"],frame["actual_writes"],frame["after"])==(
                      expected["real"],expected["virtual"],expected["planned_positions"],expected["actual_writes"],expected["actual_after"]), ("native parity mismatch",case["path"],len(frames))
        if arm=="B0":
            seconds+=perf_counter()-begin
            return native
        adjusted=native.clone()
        adjusted[:,g:g+L]=False
        adjusted[0,[g+j for j in slots]]=True
        seconds+=perf_counter()-begin
        return adjusted

    def after_native(x,xemb):
        nonlocal live_audit
        if live_audit is None:return
        data,before,emb=live_audit
        g=prefill_embeds.shape[1]
        data["changed_absolute_ids"]=(before!=x[0]).nonzero().flatten().tolist()
        data["prefix_embeddings_bitwise_equal"]=torch.equal(emb,xemb[0,:g])
        data["prefix_ids_bitwise_equal"]=torch.equal(before[:g],x[0,:g])
        data["actual_new_write_relative"]=[i-g for i in data["changed_absolute_ids"] if g<=i<g+L]
        assert data["prefix_embeddings_bitwise_equal"] and data["prefix_ids_bitwise_equal"]
        live_audit=None

    first=model.model.register_forward_pre_hook(track,with_kwargs=True)
    gen=observer_sampler(model,(select,after_native))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    wall=perf_counter()
    try:
        result=gen(prefill_embeds,steps=case["S"],gen_length=L,block_length=L,temperature=0.0,
           tokenizer=tok,stopping_criteria=["<|eot_id|>"])
    finally:
        first.remove()
    torch.cuda.synchronize()
    nfe=len(calls)
    ids=result[0].tolist()
    raw=frames[-1]["after"]
    end=raw.index(EOT) if EOT in raw else L
    assert nfe==len(frames) and len(frames)<=case["S"] and ids==raw[:end]
    if arm=="B0":
        assert nfe==case["NFE"] and ids==case["ids"], ("native archive mismatch",case["path"])
    archive_eot=next(((i,f["actual_after"].index(EOT)) for i,f in enumerate(case["trace"],1) if EOT in f["actual_after"]),None)
    eot=first_stop(frames)
    events,missing,_,words=det.run(tuple(ids))
    counts=Counter(e[0] for e in events)
    coverage={kind:len(set().union(*(set(a)|set(b) for e,units in events.items() for a,b in [e[2:]] if e[0]==kind)))/len(ids)
              for kind in counts} if ids else {}
    status="COMPLETE"
    if any(x in det.special for x in ids):
        status="INVALID_EFFECTIVE_BODY"
    elif arm!="B0" and (eot != archive_eot or nfe!=case["NFE"]):
        status="EOT_OR_NFE_MISMATCH"
    return dict(path=case["path"],image_id=case["image"]["image_id"],L=L,S=case["S"],arm=arm,status=status,
        ids=ids,nfe=nfe,first_eot=eot,archived_first_eot=archive_eot,archived_nfe=case["NFE"],text=tok.decode(ids,skip_special_tokens=True),
        NFE_matches=nfe==case["NFE"],first_EOT_matches=eot==archive_eot,effective_length=end,events=dict(counts),
        covered_token_fraction=coverage,unaligned_ranges=missing,valid_content_words=words,
        parity=arm=="B0",selection_seconds=seconds,seconds=perf_counter()-wall,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
        trace=frames,placeholder_audit=placeholder_audit)


@torch.inference_mode()
def main():
    p=ROOT/"run_plan.json"
    assert hashlib.sha256(p.read_bytes()).hexdigest()==(ROOT/"run_plan.sha256").read_text().strip()
    plan=json.loads(p.read_text())
    out=ROOT/"worker_results"
    out.mkdir(exist_ok=False)
    tok,model,processor=load(plan)
    detector=Detector(Path("/root/likeda/research_20261201/profile/paper_model/tokenizer.json"),plan["tokenizer_sha256"])
    import gzip
    old=ROOT.parent/"PR6"/"worker_results"
    sealed=json.loads((ROOT/"expected_old_hashes.json").read_text())
    assert len(sealed)==100
    for filename,expected in sealed.items():
        assert hashlib.sha256((old/filename).read_bytes()).hexdigest()==expected
    cases={r["path"]:r for r in plan["cells"]}
    checks={}
    for tag in ("00_L128_S32","04_L256_S32"):
        case=cases[tag]
        prompt,geo=prefill(model,tok,processor,case["image"])
        assert geo["prompt_embedding_sha256"]==case["prefill_sha"]
        traces={}
        for arm in plan["arms"]:
            ref=arm[3:] if arm.startswith("B3_") else None
            r=run_arm(model,tok,prompt,detector,case,arm,traces.get(ref),geometry=geo)
            traces[arm]=[x["adjusted_candidates"] for x in r["trace"]]
            with gzip.open(old/f"{tag}_{arm}.json.gz","rt") as f:hist=json.load(f)
            equal=all(json.loads(json.dumps(r[k]))==hist[k] for k in ("ids","nfe","first_eot","status")) and len(r["trace"])==len(hist["trace"])
            keys=("real","virtual","planned_positions","original_planned_positions","actual_writes","after","adjusted_candidates")
            equal=bool(equal and all(all(a[k]==b[k] for k in keys) for a,b in zip(r["trace"],hist["trace"])))
            checks[f"{tag}_{arm}"]=dict(pass_exact=equal,forward=r["nfe"])
            write(out/"pr6r_observer_validation.json",checks)
            assert equal,(tag,arm)
    for tag in ("15_L256_S64","20_L128_S32","20_L256_S32","20_L256_S64"):
        case=cases[tag]
        prompt,geo=prefill(model,tok,processor,case["image"])
        assert geo["prompt_embedding_sha256"]==case["prefill_sha"]
        traces={}
        for arm in plan["arms"]:
            ref=arm[3:] if arm.startswith("B3_") else None
            r=run_arm(model,tok,prompt,detector,case,arm,traces.get(ref),geometry=geo)
            if tag=="15_L256_S64" and arm=="B0":
                assert r["placeholder_audit"]
                write(out/"observer_failure_replay.json",r["placeholder_audit"])
            write(out/f"{tag}_{arm}.json.gz",r)
            traces[arm]=[x["adjusted_candidates"] for x in r["trace"]]
            print(tag,arm,r["status"],r["nfe"],flush=True)
    write(out/"complete.json",dict(verified_old_paths=len(sealed),validation=checks,result_count=20,PR6_D="NOT_RUN"))


if __name__=="__main__":
    main()
