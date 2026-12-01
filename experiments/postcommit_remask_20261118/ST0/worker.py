"""Read-only live observation of the sealed native ST0 generation paths."""
import hashlib
import json
import linecache
import os
from pathlib import Path
import sys
from time import perf_counter

import torch
from runtime_st0 import load, prefill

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
    assert len(panel)==len({z["image_id"] for z in panel})==8
    tok,model,processor=load(plan)
    assert tok.encode("<|eot_id|>",add_special_tokens=False)==[EOT]
    assert tok.convert_tokens_to_ids("<|endoftext|>")==EOS
    assert tok.convert_tokens_to_ids("<|mdm_mask|>")==MASK
    count=nfe=0
    for row in panel:
        embeddings={}
        for p in ("P1","P2"):
            prompt=row["prompts"][p]
            assert tok.encode(prompt["text"],add_special_tokens=False)==prompt["raw_prompt_token_ids"]
            t=perf_counter()
            e,g=prefill(model,tok,processor,dict(row,prompt=prompt["text"]))
            torch.cuda.synchronize()
            embeddings[p]=(e,g,perf_counter()-t)
        p1,p2=(embeddings[p][1] for p in ("P1","P2"))
        assert all(p1[k]==p2[k] for k in ("g0","vision_start","vision_end","size","processed_shapes","image_sha256"))
        assert len(p1["raw_input_ids"])==len(p2["raw_input_ids"]) and p1["raw_input_ids"]!=p2["raw_input_ids"]
        for c in plan["configs"]:
            order=("P1","P2") if row["panel_index"]%2==0 else ("P2","P1")
            for p in order:
                prefill_embeds,geometry,seconds=embeddings[p]
                r=generate(model,tok,prefill_embeds,c)
                r.update(image_id=row["image_id"],panel_index=row["panel_index"],prompt_key=p,
                         geometry=geometry,visual_prefill_seconds=seconds,gate="PASS_NATIVE_COMMIT_CHAIN",
                         GPU=os.environ["CUDA_VISIBLE_DEVICES"])
                save(OUT/f"{row['panel_index']:02}_L{c['L']}_{p}.json",r)
                count+=1
                nfe+=r["nfe"]
                print(row["panel_index"],c["L"],p,r["nfe"],len(r["ids"]),f"{r['seconds']:.2f}",flush=True)
        del embeddings
    assert count==32
    save(OUT/"complete.json",dict(native_paths=count,actual_language_forwards=nfe,visual_preparations=16,
              additional_diagnostic_forwards=0,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20))


if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        if OUT.is_dir():
            save(OUT/"failed.json",dict(error=repr(exc)))
        raise
