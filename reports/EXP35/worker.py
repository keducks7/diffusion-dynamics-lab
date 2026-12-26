"""Frozen, single-Forward attention interventions on the original C6 scheduler."""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace

ROOT=Path.cwd()
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/"EXP34-B"),str(ROOT/"exp25to28_run")]
exp34_spec=importlib.util.spec_from_file_location("exp34_readout",ROOT/"EXP34-B/worker.py")
exp34=importlib.util.module_from_spec(exp34_spec)
exp34_spec.loader.exec_module(exp34)
original_score_check,js=exp34.original_score_check,exp34.js
from gpu_worker import (Admission,BEngine,EOT,MASK,load,plan,predict,runtime_e8,
                        setup,state_positions,torch)

LENGTH=256
B=32
PRE=("NATIVE","GLOBAL","VISUAL","REFERENCE","JOINT","RAW_RANDOM_VISUAL","RAW_RANDOM_JOINT","RANDOM_VISUAL","RANDOM_REFERENCE",
     "RANDOM_JOINT","OUT_VISUAL","OUT_REFERENCE","OUT_JOINT","OUT_RANDOM_JOINT")
PART=("NATIVE","JOINT_NO_REMASK","REMASK_NATIVE","JOINT","RANDOM_JOINT","OUT_JOINT","OUT_RANDOM_JOINT")


def state_sha(xs):
    return hashlib.sha256(json.dumps(xs,separators=(",",":")).encode()).hexdigest()


def fstep(fr):
    return fr.get("forward",fr.get("t"))


def fblock(fr):
    return fr.get("block_start",fr.get("block"))


def layer_map(pairs):
    result=defaultdict(list)
    for l,h in pairs:
        result[l].append(h)
    return result


def select_arm(arm):
    mode=arm.removesuffix("_NO_REMASK")
    if mode in ("NATIVE","REMASK_NATIVE","ZERO"):
        return None
    typ="output" if mode.startswith("OUT_") else "logit"
    family=mode.removeprefix("OUT_")
    modified=family.removeprefix("RAW_").removeprefix("RANDOM_")
    dv=1. if modified in ("GLOBAL","VISUAL","JOINT") else 0.
    dr=-1. if modified in ("REFERENCE","JOINT") else 0.
    return family,typ,dv,dr


def match(delta, norm):
    """Match the layer norm on the selected Query and Head slice."""
    raw=torch.linalg.vector_norm(delta)
    return delta*(norm/raw.clamp_min(1e-20))*(raw>1e-20)


class RegionalAttention:
    def __init__(self,model,embed,geometry,spec):
        self.g=geometry["g0"]
        self.device=embed.device
        lo,hi=geometry["vision_start"],geometry["vision_end"]
        sep=model.model.image_newline.to(device=self.device,dtype=embed.dtype)
        mask=(embed[0,lo:hi]!=sep).any(-1)
        self.visual=[j+lo for j in mask.nonzero().flatten().tolist()]
        self.spec={k:layer_map(v) for k,v in spec.items()}
        assert self.visual and len(model.model.layers)==32

    def idx(self,j):
        return torch.as_tensor(j,dtype=torch.long,device=self.device)

    @contextmanager
    def patch(self,arm,state,watch,ref):
        scheme=select_arm(arm)
        payload=[]
        if scheme is None and arm!="ZERO":
            yield payload
            return
        assert watch and all(state[j]==MASK for j in watch)
        assert ref and all(state[j] not in (MASK,EOT) for j in ref)
        qidx=self.idx([self.g+j for j in watch])
        vmask=torch.zeros(self.g+len(state),device=self.device,dtype=torch.bool)
        rmask=vmask.clone()
        vmask[self.idx(self.visual)]=True
        rmask[self.idx([self.g+j for j in ref])]=True
        F=torch.nn.functional
        sdpa=F.scaled_dot_product_attention
        layers=0
        raw_stats=[]

        def call(q,k,v,attn_mask=None,dropout_p=0.,is_causal=False,*,scale=None,enable_gqa=False):
            nonlocal layers
            layer=layers
            layers+=1
            kw=dict(attn_mask=attn_mask,dropout_p=dropout_p,is_causal=is_causal)
            if scale is not None:
                kw["scale"]=scale
            if enable_gqa:
                kw["enable_gqa"]=True
            base=sdpa(q,k,v,**kw)
            if arm=="ZERO":
                # Exercise the exact reconstruction path at every layer without
                # a nonzero delta so numerical parity is an explicit test.
                family,typ,dv,dr="GLOBAL","logit",0.,0.
            else:
                family,typ,dv,dr=scheme
            raw_random=family.startswith("RAW_RANDOM_")
            is_rand=family.removeprefix("RAW_").startswith("RANDOM_")
            roots=family.removeprefix("RAW_").removeprefix("RANDOM_")
            role="V" if roots=="VISUAL" else "J"
            ref_heads=self.spec[role].get(layer,[])
            use_heads=(list(range(q.shape[1])) if family=="GLOBAL" else
                       self.spec[role+"_random"].get(layer,[]) if is_rand else ref_heads)
            if not use_heads:
                return base
            assert q.shape[-2]==k.shape[-2]==self.g+len(state) and not dropout_p and not is_causal
            assert q.shape[0]==1 and q.shape[1]==32
            # Select query heads and determine the grouped KV index before converting.
            grouped=q.shape[1]//k.shape[1]
            assert grouped==1 or enable_gqa
            with torch.autocast("cuda",enabled=False):
                def parts(heads):
                    h=self.idx(heads)
                    kh=h//grouped
                    qs=q[0].index_select(0,h).index_select(1,qidx).float()
                    ks=k[0].index_select(0,kh).float()
                    vs=v[0].index_select(0,kh).float()
                    scores=(qs@ks.transpose(-1,-2))*(scale if scale is not None else q.shape[-1]**-.5)
                    if attn_mask is not None:
                        m=attn_mask.expand(1,q.shape[1],q.shape[-2],k.shape[-2])[0].index_select(0,h).index_select(1,qidx)
                        if m.dtype==torch.bool:
                            scores.masked_fill_(~m,-torch.inf)
                        else:
                            scores.add_(m.float())
                    p=scores.softmax(-1)
                    guided=(scores+dv*vmask+dr*rmask).softmax(-1)
                    dl=(guided-p)@vs
                    # Rebalance the *output* contributions without altering Q/K weights.
                    raw=((dv*vmask+dr*rmask)*p)@vs if typ=="output" else dl
                    return h,p,guided,dl,raw
                h,p,guided,dl,raw=parts(use_heads)
                norm=torch.linalg.vector_norm(dl)
                if is_rand and not raw_random:
                    _,_,_,reference_dl,_=parts(ref_heads)
                    norm=torch.linalg.vector_norm(reference_dl)
                interpolated=(is_rand and not raw_random) or typ=="output"
                delta=match(raw,norm) if interpolated else raw
                old=base[0,h[:,None],qidx[None,:]].float()
                z=base.clone()
                new=(old+delta).to(base.dtype)
                z[0,h[:,None],qidx[None,:]]=new
                applied=(new.float()-old)
                alternative=guided if not interpolated else p
                # For magnitude-matched random logits, the executed operation is
                # interpolation/extrapolation of the score-bias output delta.
                rows=torch.stack((p[...,vmask].sum(-1).mean(-1),p[...,rmask].sum(-1).mean(-1),
                    guided[...,vmask].sum(-1).mean(-1),guided[...,rmask].sum(-1).mean(-1),
                    alternative[...,vmask].sum(-1).mean(-1),alternative[...,rmask].sum(-1).mean(-1),
                    torch.linalg.vector_norm(old,dim=(1,2)),
                    torch.linalg.vector_norm(delta,dim=(1,2)),torch.linalg.vector_norm(applied,dim=(1,2)),
                    torch.linalg.vector_norm(new.float(),dim=(1,2))),-1)
                raw_stats.append((layer,use_heads,rows,norm,torch.linalg.vector_norm(delta),
                                  torch.linalg.vector_norm(applied)))
                return z
        F.scaled_dot_product_attention=call
        try:
            yield payload
            assert layers==32, layers
            for layer,heads,rows,norm,want,got in raw_stats:
                payload.append(dict(layer=layer,heads=heads,stats=rows.tolist(),matched_to=float(norm),
                                    delta_before_rounding=float(want),actual_delta=float(got)))
        finally:
            F.scaled_dot_product_attention=sdpa


def candidate_stats(lp,positions,expected):
    if not positions:
        return []
    z=lp[positions]
    old=z.gather(1,torch.tensor([expected[j] for j in positions],device=z.device)[:,None])
    p=z.exp()
    val,tokens=z.topk(5,dim=-1)
    tab=torch.stack((old.flatten().exp(),(z>old).sum(-1)+1,
                      -(p*z.nan_to_num(neginf=0)).sum(-1),val[:,0]-val[:,1]),dim=-1)
    return [dict(position=j,old_id=expected[j],old_p=row[0],old_rank=int(row[1]),entropy=row[2],margin=row[3],
                 top5=v,top5_p=m) for j,row,v,m in zip(positions,tab.tolist(),tokens.tolist(),val.exp().tolist(),strict=True)]


def source_history(n):
    return n.get("trace",n.get("frames"))


def apply(xs,writes):
    for j,tok in writes:
        assert xs[j]==MASK
        xs[j]=tok


def branch(eng,reader,tok,n,c,arm,archive,shared):
    frs=source_history(n)
    t=c["trigger"]
    trigger=frs[t-1]
    x=trigger["before"].copy()
    assert state_sha(x)==c["trigger_state_sha"]
    # Consume the unaltered trigger's original write. The method first acts
    # on the next scheduled real Forward, including for Partial Remask.
    apply(x,trigger["writes"])
    assert state_sha(x)==c["next_sha"]
    next_block=c["next_block"]*B
    assert set(c["span"])&set(state_positions(x,next_block))
    target=dict(zip(c["span"],c["predicted_ids"],strict=True))
    before=x.copy()
    remask=c["rewind"] if c["group"]=="partial" and arm not in ("NATIVE","JOINT_NO_REMASK") else []
    assert all(next_block<=j<next_block+B and x[j] not in (MASK,EOT) for j in remask)
    assert not set(remask)&set(c["reference"])
    for j in remask:
        x[j]=MASK
    records=[]
    physical=0
    real_latency=0.
    applied_attention=0
    for lo in range(next_block,LENGTH,B):
        used=c["already_used_next_block"] if lo==next_block else 0
        while used<B:
            eligible=state_positions(x,lo)
            if not eligible:
                break
            watch=[j for j in eligible if j in target]
            atten=bool(not records and select_arm(arm))
            assert not atten or watch
            measure_native=not records and arm in ("NATIVE","REMASK_NATIVE")
            key=(lo,tuple(x))
            baseline=archive.get(key)
            cached=shared.get(key)
            if not atten and not measure_native and baseline is not None:
                rec=dict(writes=baseline["writes"],fallback=baseline["fallback"],source="EXACT_NATIVE_REUSE",
                         archive_step=fstep(baseline))
            elif not atten and not measure_native and cached is not None:
                rec=dict(cached,source="EXACT_SHARED_REUSE")
            else:
                torch.cuda.synchronize()
                start=time.perf_counter()
                if atten:
                    with reader.patch(arm,x,watch,c["reference"]) as amp:
                        lp=predict(eng,x)
                    applied_attention+=1
                else:
                    lp=predict(eng,x)
                    amp=[]
                physical+=1
                w,fall,_,_=plan(x,eligible,lp)
                if measure_native and baseline is not None:
                    assert w==baseline["writes"] and fall==baseline["fallback"]
                focus=candidate_stats(lp,watch,target) if not records else None
                torch.cuda.synchronize()
                elapsed=time.perf_counter()-start
                real_latency+=elapsed
                rec=dict(source="FORWARD",writes=w,fallback=fall,seconds=elapsed,attention=amp,
                         candidates=focus,eligible=eligible)
                if not atten:
                    shared[key]=dict(writes=w,fallback=fall,eligible=eligible)
                del lp
            assert all(j in eligible for j,v in rec["writes"])
            records.append(dict(step=t+len(records)+1,block=lo//B,**rec))
            apply(x,rec["writes"])
            used+=1
        stop=x.index(EOT) if EOT in x else LENGTH
        if MASK not in x[:stop] or state_positions(x,lo):
            break
    missing=x[:stop].count(MASK)
    assert all(old==MASK or j in remask or x[j]==old for j,old in enumerate(before))
    if arm=="NATIVE":
        assert x==n["raw_ids"] and t+len(records)==n["nfe"]
    status="INCOMPLETE_MASK" if missing else "EARLY_EOT" if stop<len(n["ids"]) else "COMPLETE"
    return dict(kind="branch",case=c["case_id"],image_id=c["image_id"],group=c["group"],arm=arm,
                trigger=t,intervention_step=t+1,applied_attention=applied_attention,native_nfe=n["nfe"],
                total_nfe=t+len(records),physical_forward=physical,physical_seconds=real_latency,
                reused_forwards=len(records)-physical,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                exact_native_ids=x==n["raw_ids"],extra_rewrites=len(remask),remasked=remask,special_stop=stop,
                masks=missing,target_ids=[x[j] for j in target],original_candidate_ids=list(target.values()),
                target_text=tok.decode([x[j] for j in target if x[j] not in (MASK,EOT)],skip_special_tokens=True),
                text=tok.decode(x[:stop],skip_special_tokens=True),ids=x[:stop],status=status,trace=records)


def probe(tok,eng,reader,n,c):
    f=source_history(n)[c["trigger"]-1]
    x=f["before"]
    watch=sorted(set(f["eligible"])&set(c["span"]))
    expected=dict(zip(c["span"],c["predicted_ids"],strict=True))
    torch.cuda.synchronize()
    start=time.perf_counter()
    base=predict(eng,x)
    error=original_score_check(base,f)
    yield dict(kind="probe",case=c["case_id"],image_id=c["image_id"],arm="NATIVE",
               source_forward=c["trigger"],physical_forward=1,error=error,candidates=candidate_stats(base,watch,expected),
               writes=f["writes"],seconds=time.perf_counter()-start)
    for arm in ("ZERO",*PRE[1:]):
        torch.cuda.synchronize()
        start=time.perf_counter()
        with reader.patch(arm,x,watch,c["reference"]) as amps:
            lp=predict(eng,x)
        if arm=="ZERO":
            assert torch.equal(base,lp),"zero-bias log probabilities differed"
            assert original_score_check(lp,f)<=1e-5
        w,fall,_,_=plan(x,f["eligible"],lp)
        z=candidate_stats(lp,watch,expected)
        divergence=js(lp[watch].exp(),base[watch].exp()).tolist()
        assert arm=="ZERO" or amps
        if arm.startswith("OUT_") or arm.startswith("RANDOM_"):
            for a in amps:
                assert abs(a["matched_to"]-a["delta_before_rounding"])<1e-3*max(1,a["matched_to"])
        torch.cuda.synchronize()
        yield dict(kind="probe",case=c["case_id"],image_id=c["image_id"],arm=arm,
                   source_forward=c["trigger"],physical_forward=1,writes=w,fallback=fall,
                   candidates=z,js=divergence,amplitude=amps,seconds=time.perf_counter()-start)
        del lp
    del base


def emit(f,r):
    f.write(json.dumps(r,ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n")
    f.flush()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--mode",choices=("all","smoke"),default="all")
    p.add_argument("--parts",type=int,default=1)
    p.add_argument("--part",type=int,default=0)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    frozen=load(HERE/"panel.json")
    head=load(HERE/"heads_frozen.json")
    imgs={r["image_id"]:r for r in load(ROOT/"EXP24/sample_manifest.json")["panel"]}
    legacy={r["image_id"]:r for r in load(ROOT/"EXP24/C6_history.json.gz")}
    smoke=set(frozen["smoke"])
    chosen=[r for r in frozen["images"] if (any(c["case_id"] in smoke for c in r["cases"]) if a.mode=="smoke"
                                            else r["split"]=="holdout" and r["cases"])][a.part::a.parts]
    setup_args=SimpleNamespace(images=ROOT/"EXP24/images",weight_receipt=ROOT/"profile/weight_verification.json")
    with (a.out/"admission.jsonl").open("a") as log:
        admission=Admission(ROOT/"gpu_locks",log)
        # EXP34-B's full 32-layer readout peaked at 26,336 MiB. A 31,000 MiB
        # floor still leaves >4,096 MiB above that observed high-water mark.
        # Preserve the upstream stable window, exclusive local lock and watchdog.
        admission.policy={**admission.policy,"minimum_free_mib":31_000}
        execute(a,chosen,log,admission,legacy,imgs,head,setup_args,smoke)
    (a.out/f"finished_{a.part}.json").write_text(json.dumps(dict(mode=a.mode,images=len(chosen)))+"\n")


def execute(a,chosen,log,admission,legacy,imgs,head,setup_args,smoke):
    with admission,torch.inference_mode():
        tok,model,proc=setup(setup_args,ROOT/"run100",load(ROOT/"run100/manifest.json"))
        for i in chosen:
            image_id=i["image_id"]
            finished=a.out/f"{image_id}.jsonl.gz"
            if finished.exists():
                continue
            temp=a.out/f".{image_id}.jsonl.gz"
            with gzip.open(temp,"wt",compresslevel=2) as writer:
                case_id=None
                try:
                    if i["historic"]:
                        n=legacy[image_id]
                        assert n["original_sha256"]==i["archive_sha"]
                    else:
                        path=ROOT/"EXP24/paths/C6"/f"{image_id}.json.gz"
                        buf=path.read_bytes()
                        assert hashlib.sha256(buf).hexdigest()==i["archive_sha"]
                        n=json.loads(gzip.decompress(buf))
                    assert n["image_sha256"]==i["image_sha"] and (n["L"],n["B"],n["S"],n["tau"])==(256,32,None,.9)
                    start=time.perf_counter()
                    emb,geo=runtime_e8.prefill(model,tok,proc,imgs[image_id])
                    torch.cuda.synchronize()
                    assert geo==n["geometry"]
                    emit(writer,dict(kind="prefill",image_id=image_id,seconds=time.perf_counter()-start,
                                     embedding_sha=geo["prompt_embedding_sha256"]))
                    eng=BEngine(model,emb)
                    reader=RegionalAttention(model,emb,geo,head["specs"])
                    frs=source_history(n)
                    arch={(fblock(f),tuple(f["before"])):f for f in frs}
                    assert len(arch)==len(frs)
                    shared={}
                    cases=[c for c in i["cases"] if a.mode!="smoke" or c["case_id"] in smoke]
                    for idx,c in enumerate(cases):
                        case_id=c["case_id"]
                        if a.mode=="smoke":
                            for r in probe(tok,eng,reader,n,c):
                                emit(writer,r)
                        elif idx==0:
                            fr=frs[c["trigger"]-1]
                            start=time.perf_counter()
                            lp=predict(eng,fr["before"])
                            err=original_score_check(lp,fr)
                            emit(writer,dict(kind="validation",image_id=image_id,case=case_id,error=err,
                                             physical_forward=1,seconds=time.perf_counter()-start))
                            del lp
                        for arm in PRE if c["group"]=="precommit" else PART:
                            torch.cuda.reset_peak_memory_stats()
                            try:
                                result=branch(eng,reader,tok,n,c,arm,arch,shared)
                            except (AssertionError,ValueError,IndexError):
                                if a.mode=="smoke":
                                    raise
                                result=dict(kind="invalid_branch",image_id=image_id,case=case_id,arm=arm,
                                            error=traceback.format_exc())
                            emit(writer,result)
                        print(f"{image_id} {idx+1}/{len(cases)} {case_id}",flush=True)
                    del reader,eng,emb
                except (AssertionError,ValueError,IndexError):
                    emit(writer,dict(kind="invalid_image",image_id=image_id,case=case_id,
                                     error=traceback.format_exc()))
                    if a.mode=="smoke":
                        raise
            temp.replace(finished)

if __name__=="__main__":
    main()
