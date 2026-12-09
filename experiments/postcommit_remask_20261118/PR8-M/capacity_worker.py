"""Native capacity runs. Only read states at the original write site."""
import inspect,json,sys
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from textwrap import dedent

import torch

import runtime_e8
from runtime_e8 import load,prefill
from pr2_native_helpers import EOT,MASK,write

ROOT=Path(__file__).resolve().parent
MANIFEST=ROOT/"pr8m_independent_panel.json"


def observe(model,fn):
    native=inspect.unwrap(model.generate_with_embeds)
    s=inspect.getsource(native)
    site="x_embeds[transfer_index] = x0_embeds[transfer_index]"
    assert s.count(site)==1
    s=s.replace(site,"record(x, x0, logits, confidence, transfer_index, inputs_embeds.shape[1], gen_length, mask_index, x_embeds, x0_embeds)\n                    "+site)
    env=dict(native.__globals__,record=fn)
    exec(compile(dedent(s),"<PR8-M independent native observer>","exec"),env)
    return env[native.__name__].__get__(model)


@torch.inference_mode()
def main():
    runtime_e8.IMAGES=ROOT/"images"
    assert sha256(MANIFEST.read_bytes()).hexdigest()==MANIFEST.with_suffix(".sha256").read_text().strip()
    plan=json.loads(MANIFEST.read_text())
    split=int(sys.argv[1])
    scope=sys.argv[2]
    arms=plan["initial_priority"] if scope=="priority" else ["A1","A4"]
    out=ROOT/f"capacity_{scope}_{split}"
    out.mkdir(exist_ok=False)
    tok,mdl,proc=load(plan)
    panel=plan["images"] if split==-1 else plan["images"][split::2]
    for img in panel:
        start=perf_counter()
        prompt,geo=prefill(mdl,tok,proc,img)
        torch.cuda.synchronize()
        vision=perf_counter()-start
        for arm in arms:
            length,steps=plan["configs"][arm]
            frames=[]
            observer_s=0.0
            def record(x,x0,logits,confidence,transfer,g,L,masks,embedded,proposed_embedded):
                nonlocal observer_s
                t=perf_counter()
                prefix=transfer[0,:g].nonzero().flatten()
                if prefix.numel():
                    assert torch.isneginf(confidence[0,prefix]).all() and not masks[0,prefix].any()
                    assert torch.equal(x[0,prefix],x0[0,prefix])
                    assert torch.equal(embedded[0,prefix],proposed_embedded[0,prefix])
                before,virtual=x[0,g:g+L].tolist(),x0[0,g:g+L].tolist()
                selected=transfer[0,g:g+L].nonzero().flatten().tolist()
                after=before.copy()
                for j in selected:
                    after[j]=virtual[j]
                actual=[j for j in selected if before[j]==MASK and after[j]!=MASK]
                r=dict(forward=len(frames)+1,before=before,virtual=virtual,after=after,actual_writes=actual,selected=selected)
                if not frames:
                    raw=logits[0,g:g+L].float()
                    p=raw.log_softmax(-1)
                    r.update(eot_p=p[:,EOT].exp().tolist(), eot_rank=(1+(raw>raw[:,EOT,None]).sum(-1)).tolist())
                frames.append(r)
                observer_s+=perf_counter()-t
            calls=[]
            def watch(_model,_args,kw):
                assert kw.get("past_key_values") is None and kw.get("attention_mask") is None
                calls.append(True)
            hook=mdl.model.register_forward_pre_hook(watch,with_kwargs=True)
            start=perf_counter()
            torch.cuda.reset_peak_memory_stats()
            try:
                answer=observe(mdl,record)(prompt,steps=steps,gen_length=length,block_length=length,temperature=0.0,
                                           tokenizer=tok,stopping_criteria=["<|eot_id|>"])
            finally:
                hook.remove()
            torch.cuda.synchronize()
            assert 0<len(calls)==len(frames)<=steps
            assert frames[0]["before"]==[MASK]*length
            assert all(a["after"]==b["before"] for a,b in zip(frames,frames[1:]))
            if length==steps:
                assert all(len(f["actual_writes"])==1 for f in frames)
            raw=frames[-1]["after"]
            ids=answer[0].tolist()
            assert ids==(raw[:raw.index(EOT)] if EOT in raw else raw) and MASK not in ids
            eot=next(([f["forward"],f["after"].index(EOT)] for f in frames if EOT in f["after"]),None)
            write(out/f"{img['image_id']}_{arm}.json.gz",dict(status="COMPLETE",image_id=img["image_id"],arm=arm,L=length,B=length,
                  S=steps,nfe=len(calls),first_eot=eot,ids=ids,text=tok.decode(ids,skip_special_tokens=True),
                  geometry=geo,trace=frames,seconds=perf_counter()-start,vision_seconds_shared=vision,
                  observer_seconds=observer_s,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20))
            print(img["image_id"],arm,len(calls),flush=True)
    write(out/"complete.json",dict(status="COMPLETE",split=split,scope=scope,paths=len(arms)*len(panel)))


if __name__=="__main__":
    main()
