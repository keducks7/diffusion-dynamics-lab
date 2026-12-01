"""Read-only live observation of the sealed native ST0 generation paths."""
import hashlib
import json
import linecache
import os
import shutil
from pathlib import Path
import sys
from time import perf_counter

import torch
from runtime_st0 import load, prefill, tensor_sha

HERE=Path(__file__).resolve().parent
OUT=HERE/"run"
MASK,EOT,EOS=126336,126348,126081


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False))
    tmp.replace(path)


class NativeTrace:
    def __init__(self):
        self.forwards=0
        self.frames=[]
        self.pending=None

    def hit(self,*_):
        self.forwards+=1

    def dispatch(self,frame,event,_):
        if frame.f_code.co_name!="generate_with_embeds":
            return None
        if event!="line":
            return self.dispatch
        loc=frame.f_locals
        if self.pending is not None:
            g,L=self.pending["g0"],loc["gen_length"]
            self.pending["after"]=loc["x"][0,g:g+L].tolist()
            self.frames.append(self.pending)
            self.pending=None
        if not linecache.getline(frame.f_code.co_filename,frame.f_lineno).strip().startswith("x[transfer_index] ="):
            return self.dispatch
        g=loc["inputs_embeds"].shape[1]
        length=loc["gen_length"]
        before=loc["x"][0,g:g+length]
        top1=loc["x0"][0,g:g+length]
        mask=before==MASK
        candidates=loc["transfer_index"][0,g:g+length].nonzero().flatten()
        offsets=loc["transfer_index"][0].nonzero().flatten().tolist()
        outside=[i for i in offsets if not g<=i<g+length]
        assert all(loc["x0"][0,i]==loc["x"][0,i] and torch.equal(loc["x0_embeds"][0,i],loc["x_embeds"][0,i])
                   for i in outside)
        prob=None
        if self.forwards==1:
            assert bool(mask.all())
            logits=loc["logits"][0,g:g+length]
            columns=[]
            for part in logits.split(16):
                eot=part[:,EOT]
                rank=(part>eot[:,None]).sum(-1)+1
                p=(eot.double()-part.double().logsumexp(-1)).exp()
                columns.extend(zip(p.tolist(),rank.tolist(),strict=True))
            assert len(columns)==length
            prob=columns
        self.pending=dict(forward=self.forwards,g0=g,before=before.tolist(),
             positions=candidates.tolist(),proposed=top1[candidates].tolist(),
             confidence=loc["x0_p"][0,g:g+length][candidates].tolist(),
             eot_top1_positions=((top1==EOT)&mask).nonzero().flatten().tolist(),
             first_forward_eot_probability_rank=prob,outside_window_unchanged=outside)
        return self.dispatch


def generate(model,tok,embedding,c):
    steps,length=c["S"],c["L"]
    native=NativeTrace()
    hook=model.model.register_forward_pre_hook(native.hit)
    torch.cuda.synchronize()
    start=perf_counter()
    assert sys.gettrace() is None
    sys.settrace(native.dispatch)
    try:
        result=model.generate_with_embeds(embedding,steps=steps,gen_length=length,block_length=c["B"],
                   temperature=0.,tokenizer=tok,stopping_criteria=["<|eot_id|>"])
    finally:
        sys.settrace(None)
        hook.remove()
    torch.cuda.synchronize()
    elapsed=perf_counter()-start
    previous=[MASK]*length
    assert 0<native.forwards==len(native.frames)<=steps
    for i,f in enumerate(native.frames,1):
        assert f["forward"]==i and f["before"]==previous
        assert len(f["positions"])+len(f["outside_window_unchanged"])==length//steps
        replay=previous.copy()
        assert len(f["positions"])==len(set(f["positions"]))
        for j,t in zip(f["positions"],f["proposed"],strict=True):
            assert replay[j] in (MASK,t)
            replay[j]=t
        assert replay==f["after"]
        previous=replay
    cutoff=next((i for i,t in enumerate(previous) if t==EOT),length)
    ids=result[0].tolist()
    assert ids==previous[:cutoff] and MASK not in ids and EOS not in ids
    assert all(j in native.frames[0]["eot_top1_positions"] for j,t in
              zip(native.frames[0]["positions"],native.frames[0]["proposed"],strict=True) if t==EOT)
    return dict(**c,nfe=native.forwards,seconds=elapsed,raw_ids=previous,ids=ids,trace=native.frames,
                text=tok.decode(ids,skip_special_tokens=True),final_stop_position=cutoff if cutoff<length else None,
                peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)



@torch.inference_mode()
def main():
    OUT.mkdir(exist_ok=False)
    plan=json.loads((HERE/"plan.json").read_text())
    seal=json.loads((HERE/"seal.json").read_text())
    assert hash_file(HERE/"plan.json")==seal["plan_sha256"]
    refs=HERE/"st0_prompt_and_fact_inventory.jsonl"
    assert hash_file(refs)==plan["inventory_sha256"]
    panel=[json.loads(s) for s in refs.read_text().splitlines()]
    carry=json.loads((HERE/"carry.json").read_text())
    for name, checksum in carry.items():
        assert hash_file(HERE/"accepted"/name)==checksum
    tok,model,processor=load(plan)
    assert tok.encode("<|eot_id|>",add_special_tokens=False)==[EOT]
    assert tok.convert_tokens_to_ids("<|endoftext|>")==EOS
    assert tok.convert_tokens_to_ids("<|mdm_mask|>")==MASK
    model_dev=next(model.parameters()).device
    prepared={}
    nvision=0
    for row in panel:
        i=row["panel_index"]
        for p in ("P1","P2"):
            if all(f"{i:02}_L{cfg['L']}_{p}.json" in carry for cfg in plan["configs"]):
                continue
            t=perf_counter()
            prompt=row["prompts"][p]
            assert tok.encode(prompt["text"],add_special_tokens=False)==prompt["raw_prompt_token_ids"]
            e,g=prefill(model,tok,processor,dict(row,prompt=prompt["text"]))
            torch.cuda.synchronize()
            stored=e.cpu()
            assert tensor_sha(stored)==g["prompt_embedding_sha256"]
            del e
            torch.cuda.empty_cache()
            prepared[i,p]=(stored,g,perf_counter()-t)
            nvision+=1
        print("native prefill buffered",i,flush=True)
    # Neither the native language encoder nor generate_with_embeds uses this
    # module after receiving already-prepared visual embeddings.
    tower=model.get_vision_tower()
    num_bytes=sum(p.numel()*p.element_size() for p in tower.parameters() if p.is_cuda)
    assert num_bytes>0
    before=torch.cuda.memory_allocated()
    tower.to("cpu")
    assert all(not p.is_cuda for p in tower.parameters())
    torch.cuda.empty_cache()
    def unexpected_vision_call(*_):
        raise AssertionError("Language decode unexpectedly triggered offloaded visual module")
    hook=tower.register_forward_pre_hook(unexpected_vision_call)
    save(HERE/"native_cpu_offload.json",dict(before_allocated_bytes=before,
         post_offload_allocated_bytes=torch.cuda.memory_allocated(),vision_parameter_bytes=num_bytes,
         additional_language_diagnostic_forward=0,native_language_generate_unchanged=True))
    count=nfe=0
    for row in panel:
        i=row["panel_index"]
        p1,p2=(prepared.get((i,p)) for p in ("P1","P2"))
        if p1 and p2:
            g1,g2=p1[1],p2[1]
            assert all(g1[k]==g2[k] for k in ("g0","vision_start","vision_end","image_sha256"))
            assert len(g1["raw_input_ids"])==len(g2["raw_input_ids"])
        for c in plan["configs"]:
            order=("P1","P2") if i%2==0 else ("P2","P1")
            for p in order:
                name=f"{i:02}_L{c['L']}_{p}.json"
                if name in carry:
                    shutil.copyfile(HERE/"accepted"/name,OUT/name)
                    continue
                emb,g,seconds=prepared[i,p]
                device_embed=emb.to(model_dev)
                assert tensor_sha(device_embed)==g["prompt_embedding_sha256"]
                r=generate(model,tok,device_embed,c)
                r.update(image_id=row["image_id"],panel_index=i,prompt_key=p,
                         geometry=g,visual_prefill_seconds=seconds,gate="PASS_NATIVE_COMMIT_CHAIN",
                         GPU=os.environ["CUDA_VISIBLE_DEVICES"])
                save(OUT/name,r)
                count+=1
                nfe+=r["nfe"]
                print(i,c["L"],p,r["nfe"],len(r["ids"]),f"{r['seconds']:.2f}",flush=True)
                del device_embed
    hook.remove()
    assert count+len(carry)==32
    archived=sum(json.loads((OUT/name).read_text())["nfe"] for name in carry)
    save(OUT/"complete.json",dict(native_paths=32,actual_language_forwards=archived+nfe,
         newly_executed_nfe=nfe,archived_carry_nfe=archived,vision_preparations_new=nvision,
         additional_diagnostic_forwards=0,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20))


if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        if OUT.is_dir():
            save(OUT/"failed.json",dict(error=repr(exc)))
        raise
