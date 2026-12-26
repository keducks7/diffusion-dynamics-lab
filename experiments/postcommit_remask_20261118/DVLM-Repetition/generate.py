"""User-invoked native LLaDA-V runner. GPU work is never triggered by preparation."""
import argparse
from contextlib import contextmanager, nullcontext
import fcntl
import gzip
import inspect
import linecache
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
from textwrap import dedent
import threading
import time
import traceback

import torch

from records import (BANNED, EOT, HERE, MASK, MATRIX, PROTOCOL, STUDY, append, fingerprint,
                     read, save, sha, validate_path)
from observe import Attention, Predictions

sys.path[1:1]=[str(STUDY/"PR2"), str(STUDY/"E8"), str(STUDY/"shared")]
import runtime_e8
from threshold_worker import NATIVE_TOPK


def measurement():
    run=lambda *args: subprocess.check_output(["nvidia-smi",*args,"--format=csv,noheader,nounits"],text=True,timeout=10).strip()
    card=os.environ["CUDA_VISIBLE_DEVICES"]
    if not card or "," in card:
        raise ValueError("Set CUDA_VISIBLE_DEVICES to exactly one physical index or GPU UUID")
    uuid,free=[p.strip() for p in run("-i",card,"--query-gpu=uuid,memory.free").split(",")]
    clients=run("--query-compute-apps=gpu_uuid,pid,used_memory").splitlines()
    return dict(uuid=uuid,free_mib=int(free),compute=clients)


class Admission:
    """An explicit runner invocation waits for stable space; only this worker can be aborted."""
    def __init__(self,lock_root,log):
        self.root=lock_root
        self.log=log
        self.finished=threading.Event()
        self.policy=PROTOCOL["resource"]

    def __enter__(self):
        ready=measurement()
        self.root.mkdir(parents=True,exist_ok=True)
        self.lock=(self.root/f'{ready["uuid"]}.lock').open("a")
        try:
            fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            stable=None
            start=time.monotonic()
            while True:
                card=measurement()
                now=time.monotonic()
                if card["free_mib"]<self.policy["minimum_free_mib"]:
                    stable=None
                elif stable is None:
                    stable=now
                elif now-stable>=self.policy["stable_seconds"]:
                    append(self.log,dict(event="GPU_ADMITTED",card=card,stable_seconds=now-stable))
                    self.log.flush()
                    break
                if now-start>3600:
                    raise RuntimeError("GPU admission wait expired")
                self.finished.wait(5)
            thread=threading.Thread(target=self.watch,daemon=True)
            thread.start()
            self.thread=thread
        except BaseException:
            self.lock.close()
            raise

    def watch(self):
        import signal
        missed=0
        while not self.finished.wait(5):
            try:
                card=measurement()
                missed=0
            except (OSError,KeyError,ValueError,subprocess.SubprocessError):
                missed+=1
                if missed<3:continue
                card={"free_mib":None}
            if card["free_mib"] is None or card["free_mib"]<self.policy["abort_below_mib"]:
                with Path(self.log.name).with_suffix(".resource_abort.json").open("w") as dst:
                    append(dst,dict(reason="GPU_MONITOR_OR_LOW_MEMORY",card=card))
                os.kill(os.getpid(),signal.SIGTERM)
                return

    def __exit__(self,*exc):
        self.finished.set()
        self.thread.join()
        self.lock.close()


def selection(confidence, predicted, before, tau):
    eligible=torch.isfinite(confidence)
    if not bool(eligible.any()):
        raise ValueError("No eligible position")
    chosen=eligible & (confidence>=tau)
    fallback=not bool(chosen.any())
    if fallback:
        chosen[confidence.argmax()]=True
    for i in eligible.nonzero().flatten().tolist():
        if before[i]!=MASK or int(predicted[i]) in BANNED:
            raise ValueError("Illegal threshold candidate")
    return chosen,fallback


def active_block_confidence(scores, lo, hi, stop):
    eligible=scores.clone()
    eligible[:lo]=-torch.inf
    eligible[min(stop,hi):]=-torch.inf
    return eligible


def patched_generator(model, collector, tau):
    native=inspect.unwrap(model.generate_with_embeds)
    source=inspect.getsource(native)
    stub="transfer_index = torch.zeros_like(x0, dtype=torch.bool, device=x0.device)\n                    "+NATIVE_TOPK
    target="x[transfer_index] = x0[transfer_index]"
    model_forward="outputs = self.model(inputs_embeds=x_embeds, output_hidden_states=(ctev_on or int(kwargs.get('dar_entropy', 0)) > 0))"
    if any(source.count(s)!=1 for s in (stub,target,model_forward)):
        raise ValueError("Pinned native sampler markers changed")
    def pick(x,x0,confidence,g,L,block_start,block_end,stop):
        eligible=active_block_confidence(confidence[0,g:g+L],block_start-g,block_end-g,stop-g)
        choice,_=selection(eligible,x0[0,g:g+L],x[0,g:g+L].tolist(),tau)
        result=torch.zeros_like(x,dtype=torch.bool)
        result[0,g:g+L]=choice
        return result
    if tau is not None:
        source=source.replace(stub,"transfer_index = _dv_pick(x,x0,confidence,inputs_embeds.shape[1],gen_length,block_start,block_end,stop_position)")
    source=source.replace(model_forward,"_dv_pre(x,inputs_embeds.shape[1],gen_length,block_start,block_end)\n                        "+model_forward)
    source=source.replace(target, target+"\n                    _dv_post(x,x0,logits,confidence,transfer_index,inputs_embeds.shape[1],gen_length,block_start,block_end,stop_position)")
    env=dict(native.__globals__,_dv_pick=pick,_dv_pre=collector.before_forward,_dv_post=collector.after_forward)
    exec(compile(dedent(source),"<dvlm observer on pinned native>", "exec"),env)
    return env[native.__name__].__get__(model)


class Trace:
    def __init__(self, tau, detailed, attention=None):
        self.tau=tau
        self.detailed=detailed
        self.pred=Predictions()
        self.frames=[]
        self.attention=attention

    def before_forward(self,x,g,L,block_start,block_end):
        self.before=x[0,g:g+L].tolist()
        if self.attention:
            self.attention.begin(self.before,block_start-g,block_end-g)

    def after_forward(self,x,x0,logits,confidence,transfer,g,L,block_start,block_end,stop_position):
        after=x[0,g:g+L].tolist()
        before=self.before
        selected=transfer[0,g:g+L].nonzero().flatten().tolist()
        actually=[i for i in selected if before[i]==MASK and after[i]!=MASK]
        values=x0[0,g:g+L].tolist()
        conf=confidence[0,g:g+L]
        eligible=torch.isfinite(active_block_confidence(conf,block_start-g,block_end-g,stop_position-g))
        if any(not bool(eligible[i]) for i in actually):
            raise ValueError("Observed write outside active block/stop")
        fallback=self.tau is not None and not bool((eligible&(conf>=self.tau)).any())
        if self.attention:self.attention.finish()
        predictions=self.pred.measure(logits[0,g:g+L],values,before,set(actually)) if self.detailed else []
        stop=before.index(EOT) if EOT in before else L
        self.frames.append(dict(forward=len(self.frames)+1,before=before,after=after,planned=after,
          virtual=[values[i] if v==MASK else v for i,v in enumerate(before)] if self.detailed else None,
          predictions=predictions,selected=selected,eligible=eligible.nonzero().flatten().tolist(),
          writes=[[i,after[i]] for i in actually],positions=actually,proposed=[after[i] for i in actually],
          ignored_nominal_slots=int(transfer.sum())-len(actually),fallback=fallback if self.tau is not None else None,
          commit_probabilities=conf[actually].tolist(),
          threshold_passed=len(actually) if self.tau is not None and not fallback else 0,
          block_start=block_start-g,block_end=block_end-g,mask_ratio=before.count(MASK)/L,eot_before=stop if stop<L else None,
          eot_after=after.index(EOT) if EOT in after else None))


@contextmanager
def untouched_native_trace(model, frames):
    """Read the original sampler's real commit statements during fixed-quota smoke."""
    native=inspect.unwrap(model.generate_with_embeds)
    code=native.__code__
    if sys.gettrace() is not None:
        raise RuntimeError("Native smoke needs exclusive use of Python line tracing")
    pending=None

    def trace(frame,event,arg):
        nonlocal pending
        if frame.f_code is not code:
            return None
        if event=="line":
            loc=frame.f_locals
            if pending is not None:
                g,L=pending.pop("geometry")
                frames.append(dict(pending,after=loc["x"][0,g:g+L].tolist()))
                pending=None
            if linecache.getline(code.co_filename,frame.f_lineno).strip()=="x[transfer_index] = x0[transfer_index]":
                g,L=loc["inputs_embeds"].shape[1],loc["gen_length"]
                pending=dict(before=loc["x"][0,g:g+L].tolist(),
                             selected=loc["transfer_index"][0,g:g+L].nonzero().flatten().tolist(),
                             geometry=(g,L))
        return trace

    sys.settrace(trace)
    try:
        yield
    finally:
        sys.settrace(None)

def run_path(model,tok,embeds,task,collector,hook_count,native=False):
    kwargs=dict(steps=task["S"] or task["L"],gen_length=task["L"],block_length=task["B"],temperature=0.,
                tokenizer=tok,stopping_criteria=["<|eot_id|>"])
    gen=model.generate_with_embeds if native else patched_generator(model,collector,task["tau"])
    native_frames=[]
    scope=untouched_native_trace(model,native_frames) if native else (
        collector.attention.installed() if collector.attention else nullcontext())
    hook_count[0]=0
    with scope:
        start=time.perf_counter()
        ids=gen(embeds,**kwargs)[0].tolist()
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-start
    if native:
        if len(native_frames)!=hook_count[0]:
            raise ValueError("Untouched sampler line trace does not match Forward hook")
        return dict(ids=ids,raw_ids=native_frames[-1]["after"],nfe=hook_count[0],trace=native_frames)
    trace=collector.frames
    if len(trace)!=hook_count[0]:
        raise ValueError("Forward hook and sampler disagreed")
    return validate_path(dict(ids=ids,text=tok.decode(ids,skip_special_tokens=True),raw_ids=trace[-1]["after"],
          nfe=hook_count[0],trace=trace,L=task["L"],B=task["B"],S=task["S"],tau=task["tau"],generation_seconds=elapsed))


def parity(a,b):
    a_sig=[(f["before"],f["after"],f.get("selected")) for f in a["trace"]]
    b_sig=[(f["before"],f["after"],f.get("selected")) for f in b["trace"]]
    equal=all(a[k]==b[k] for k in ("ids","raw_ids","nfe")) and a_sig==b_sig
    if not equal:raise ValueError("Observer changed IDs, commits, NFE or EOT")


def setup(args,out,manifest):
    revision=read(out/"model_revision.json")
    if sha(out/"model_revision.json")!=manifest["model_revision_sha256"]:
        raise ValueError("Model record changed")
    verification=Path(args.weight_receipt).resolve()
    model_path=Path(os.environ["DYNAMICS_MODEL_VIEW"]).resolve()
    receipt=read(verification)
    if receipt["revisions"]!=revision["revisions"] or Path(receipt["model_view"]).resolve()!=model_path:
        raise ValueError("Pinned model receipt mismatch")
    if sha(model_path/"config.json")!=receipt["model_view_config_sha256"]:
        raise ValueError("Model view config changed")
    for k,v in manifest["code_sha256"].items():
        if sha(HERE/k)!=v:
            raise ValueError(f"Code changed after preparation: {k}")
    if sha(out/"protocol.json")!=manifest["protocol_sha256"] or sha(HERE/"protocol.json")!=manifest["protocol_sha256"]:
        raise ValueError("Protocol changed")
    runtime_e8.BASE=verification.parent
    if verification.name!="weight_verification.json":
        raise ValueError("Use profile/weight_verification.json")
    runtime_e8.IMAGES=Path(args.images or manifest["images"])
    return runtime_e8.load(dict(revision,seed=0))


def sample(task,m,tok,processor,args,out,mode,log,hook_count):
    image=task["image"]
    tag=task["path"]
    results=out/"groups"/task["config"]/("replays" if mode=="replay" else "measured")
    results.mkdir(parents=True,exist_ok=True)
    file=results/f"{tag}.json.gz"
    attention_file=results/f"{tag}.attention.jsonl.gz"
    if mode=="replay" and file.exists():
        raise FileExistsError("Replay already exists; preserve the previous attempt")
    if mode=="run" and file.exists():
        existing=read(file)
        validate_path(existing)
        if existing["run_inputs_sha256"]!=args.run_inputs_sha256:
            raise ValueError("Existing attempt uses another runtime")
        if existing["attention_sha256"] and sha(attention_file)!=existing["attention_sha256"]:
            raise ValueError("Existing attention artifact changed")
        return
    tmp=results/f"{tag}.attention.partial.gz"
    if tmp.exists() or (not file.exists() and attention_file.exists()):
        raise FileExistsError("An incomplete attempt is present; keep its artifacts and use a separate run directory")
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    embeds,geo=runtime_e8.prefill(m,tok,processor,image)
    torch.cuda.synchronize()
    prefill=time.perf_counter()-start
    if mode=="smoke":
        native_reference=run_path(m,tok,embeds,task,Trace(task["tau"],False),hook_count,native=True) if task["tau"] is None else None
        plain=run_path(m,tok,embeds,task,Trace(task["tau"],False),hook_count)
        if native_reference is not None:
            parity(native_reference,plain)
        with gzip.open(out/"groups"/task["config"]/f"{tag}.smoke_attention.tmp.gz","wt",encoding="utf-8") as stream:
            attention=Attention(m,embeds,geo,tok,image,stream)
            observed=run_path(m,tok,embeds,task,Trace(task["tau"],True,attention),hook_count)
        parity(plain,observed)
        save(out/"groups"/task["config"]/f"{tag}.smoke.json",dict(status="PASS",path=tag,
             nfe=observed["nfe"],forward_overhead=plain["nfe"]+observed["nfe"]+(native_reference["nfe"] if native_reference else 0),
             ids_hash=fingerprint(observed["ids"]),commits_hash=fingerprint([f["writes"] for f in observed["trace"]]),
             run_inputs_sha256=args.run_inputs_sha256))
        return
    plan=None
    if args.query_plan:
        p=read(args.query_plan)
        plan={int(f):{int(q):v for q,v in block.items()} for f,block in p.get(tag,{}).items()}
        if not plan or any(not 1<=f<=task["L"] or len(queries)>64 or
                           any(not 0<=q<task["L"] or any(type(j) is not int or not 0<=j<task["L"] for j in v)
                               for q,v in queries.items()) for f,queries in plan.items()):
            raise ValueError("Frozen query plan needs valid coordinates and at most 64 queries per Forward")
    with (gzip.open(tmp,"wt",encoding="utf-8") if not args.no_attention else nullcontext(None)) as stream:
        attention=Attention(m,embeds,geo,tok,image,stream,plan) if stream else None
        r=run_path(m,tok,embeds,task,Trace(task["tau"],True,attention),hook_count)
    archived=None
    if mode=="replay":
        archived=read(args.replay_reference)
        expected=[(f["before"],f["after"]) for f in archived["trace"]]
        current=[(f["before"],f["after"]) for f in r["trace"]]
        if archived["ids"]!=r["ids"] or archived["nfe"]!=r["nfe"] or expected!=current:
            save(results/f"{tag}.replay_mismatch.json.gz",r)
            raise ValueError("Replay disagrees with original trajectory")
    if tmp.exists():
        tmp.replace(attention_file)
    elif attention_file.exists():
        raise RuntimeError("Prior incomplete Attention artifact needs a separate attempt")
    r.update(path=tag,config=task["config"],image_id=image["image_id"],image_sha256=image["image_sha256"],
             geometry=geo,reused=False,status="COMPLETE",replay=mode=="replay",prefill_seconds=prefill,
             total_path_seconds=time.perf_counter()-start,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
             peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
             attention_sha256=sha(attention_file) if attention_file.exists() else None,
             attention_sampling="FROZEN_QUERY_REPLAY" if mode=="replay" else "ACTIVE_BLOCK_8_MASK_4_COMMITTED" if attention_file.exists() else "NOT_CAPTURED",
             runtime=dict(host=socket.gethostname(),python=platform.python_version(),torch=torch.__version__,
             device=measurement()["uuid"]),run_inputs_sha256=args.run_inputs_sha256)
    save(file,r)
    append(log,dict(event="PATH_COMPLETE",path=tag,nfe=r["nfe"],sha256=sha(file)))
    log.flush()


@torch.inference_mode()
def main(args):
    out=args.out.resolve()
    manifest=read(out/"manifest.json")
    tasks=manifest["tasks"]
    if args.config:
        tasks=[t for t in tasks if t["config"] in args.config]
    if args.image_id:
        tasks=[t for t in tasks if t["image"]["image_id"] in args.image_id]
    if args.mode=="run":
        tasks=[t for t in tasks if not t["reused"]]
    if not tasks:
        raise ValueError("No matching paths")
    if args.mode=="replay" and (len(tasks)!=1 or args.replay_reference is None):
        raise ValueError("Replay needs exactly one frozen path and reference")
    if args.query_plan and args.mode!="replay":
        raise ValueError("Detailed event-based query plan only applies to frozen replay")
    if args.mode=="replay":
        if args.no_attention or args.query_plan is None:
            raise ValueError("Detailed replay requires a frozen attention query plan")
        original=read(args.replay_reference)
        t=tasks[0]
        if (original["path"],original["image_id"],original["L"],original["B"],original["S"],original.get("tau"))!=(
            t["path"],t["image"]["image_id"],t["L"],t["B"],t["S"],t["tau"]):
            raise ValueError("Replay reference belongs to another task")
        if original.get("reused"):
            if sha(args.replay_reference)!=t.get("reuse_sha256"):
                raise ValueError("Reused reference has unknown hash")
        elif sha(args.replay_reference)!=args.reference_sha256:
            raise ValueError("Frozen live reference needs --reference-sha256")
    args.run_inputs_sha256=fingerprint(dict(manifest=sha(out/"manifest.json"),receipt=sha(args.weight_receipt),
                                            profile={"torch":torch.__version__,"cuda":torch.version.cuda},
                                            visibility=os.environ.get("LLADA_CONF_GEN_ONLY"),device=measurement()["uuid"]))
    if args.mode=="smoke":
        candidates={t["config"]:t for t in reversed(tasks)}
        tasks=list(candidates.values())
    if args.mode!="smoke":
        for policy in {t["config"] for t in tasks}:
            passes=[read(p) for p in (out/"groups"/policy).glob("*.smoke.json")]
            if not any(p["status"]=="PASS" and p["run_inputs_sha256"]==args.run_inputs_sha256 for p in passes):
                raise ValueError(f"Run observer smoke for {policy} on this runtime/device first")
    if len({t["config"] for t in tasks})!=1:
        raise ValueError("Select exactly one config per invocation")
    import tempfile
    side_dir=Path(tempfile.mkdtemp(prefix=f"{args.mode}_",dir=out))
    config=tasks[0]["config"]
    group_output=out/"groups"/config
    group_output.mkdir(parents=True,exist_ok=True)
    with (group_output/"group.lock").open("a") as lock, (side_dir/"execution_log.jsonl").open("x",encoding="utf-8") as log:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with Admission(args.lock_root,log):
            execute(tasks,args,out,manifest,log)


def execute(tasks,args,out,manifest,log):
    tok,m,processor=setup(args,out,manifest)
    count=[0]
    def count_forward(_module,_args,kwargs):
        if kwargs.get("past_key_values") is not None or kwargs.get("attention_mask") is not None:
            raise ValueError("Unexpected KV reuse or custom mask")
        count[0]+=1
    hook=m.model.register_forward_pre_hook(count_forward,with_kwargs=True)
    try:
        for t in tasks:
            sample(t,m,tok,processor,args,out,args.mode,log,count)
    except BaseException:
        append(log,dict(event="FAILED",traceback=traceback.format_exc()))
        raise
    finally:
        hook.remove()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["smoke","run","replay"])
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--weight-receipt",type=Path,required=True)
    p.add_argument("--lock-root",type=Path,required=True)
    p.add_argument("--config",nargs="+",choices=list(MATRIX))
    p.add_argument("--image-id",type=int,nargs="+")
    p.add_argument("--images",type=Path)
    p.add_argument("--no-attention",action="store_true")
    p.add_argument("--replay-reference",type=Path)
    p.add_argument("--reference-sha256")
    p.add_argument("--query-plan",type=Path)
    main(p.parse_args())
