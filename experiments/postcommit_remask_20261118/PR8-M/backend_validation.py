"""Audit explicit all-zero SDPA masks on the same four selected layers."""
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
import json
import torch
import runtime_e8
from runtime_e8 import load,prefill
from pr2_native_helpers import MASK,write
from region_worker import BEngine,LAYERS

ROOT=Path(__file__).resolve().parent


@contextmanager
def explicit_zero():
    original=torch.nn.functional.scaled_dot_product_attention
    index=0
    def apply(q,k,v,attn_mask=None,dropout_p=0.,is_causal=False,*,scale=None,enable_gqa=False):
        nonlocal index
        layer=index
        index+=1
        if layer in LAYERS:
            zero=torch.zeros((1,1,q.shape[-2],k.shape[-2]),dtype=q.dtype,device=q.device)
            if attn_mask is not None:
                zero=zero.masked_fill(~attn_mask,-torch.inf) if attn_mask.dtype==torch.bool else zero+attn_mask
            attn_mask=zero
        kw=dict(attn_mask=attn_mask,dropout_p=dropout_p,is_causal=is_causal)
        if scale is not None:kw["scale"]=scale
        if enable_gqa:kw["enable_gqa"]=True
        return original(q,k,v,**kw)
    torch.nn.functional.scaled_dot_product_attention=apply
    try:
        yield
        assert index==32
    finally:
        torch.nn.functional.scaled_dot_product_attention=original


@torch.inference_mode()
def main():
    plan=json.loads((ROOT/"pr8m_state_panel.json").read_text())
    runtime_e8.IMAGES=ROOT.parent/"PR6/images"
    out=ROOT/"backend_validation"
    out.mkdir(exist_ok=False)
    tok,m,proc=load(plan)
    result=[]
    for case in plan["cases"]:
        prompt,geo=prefill(m,tok,proc,case["image"])
        assert geo["prompt_embedding_sha256"]==case["prefill_sha"]
        engine=BEngine(m,prompt)
        torch.cuda.synchronize()
        then=perf_counter()
        a=engine.predict(case["before"],"NATIVE_NO_EXPLICIT_BIAS")
        torch.cuda.synchronize()
        native_seconds=perf_counter()-then
        torch.cuda.reset_peak_memory_stats()
        then=perf_counter()
        with explicit_zero():
            b=engine.predict(case["before"],"ALL_ZERO_EXPLICIT_BIAS")
        torch.cuda.synchronize()
        explicit_seconds=perf_counter()-then
        positions=[i for i,t in enumerate(case["before"]) if t==MASK]
        risk=case["select"]
        r=dict(case=case["case"],nfe=2,authority="diagnostic zero mask only",
               all_mask_top1_flips=int((a[0][positions]!=b[0][positions]).sum()),
               risk_top1_flips=int((a[0][risk]!=b[0][risk]).sum()),
               all_mask_max_abs_probability_error=float((a[1][positions]-b[1][positions]).abs().max()),
               risk_max_abs_probability_error=float((a[1][risk]-b[1][risk]).abs().max()),
               native_seconds=native_seconds,explicit_seconds=explicit_seconds,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
        result.append(r)
        print(r,flush=True)
    write(out/"validation.json",result)
    write(out/"complete.json",dict(status="COMPLETE",nfe=sum(r["nfe"] for r in result)))


if __name__=="__main__":
    main()
