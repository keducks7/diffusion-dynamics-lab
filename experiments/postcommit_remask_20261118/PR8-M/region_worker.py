"""PR8-M native replay and localized visual attention diagnostics."""
from contextlib import contextmanager
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import torch
from llava.mm_utils import select_best_resolution
from llava.model.llava_arch import unpad_image
from runtime_e8 import load,prefill,IMAGES
from pr2_native_helpers import MASK,EOT,write

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"PR5"))
from worker import key_regions,read_rows
from pr3_worker import BEngine

LAYERS=(8,16,24,31)


def maps(model,tok,processor,case):
    captures=[]
    old=model.encode_images
    def capture(x):
        value=old(x)
        captures.append(value)
        return value
    model.encode_images=capture
    try:
        prompt,geo=prefill(model,tok,processor,case["image"])
    finally:
        model.encode_images=old
    assert geo["prompt_embedding_sha256"]==case["prefill_sha"]
    features,=captures
    n=model.get_vision_tower().num_patches_per_side
    patch_size=model.get_vision_tower().config.patch_size
    size=model.get_vision_tower().image_size
    if isinstance(size,dict): size=size["height"]
    assert (int(n),int(patch_size),int(size))==(27,14,384)
    assert tuple(getattr(processor,"crop_size",{}).values()) in ((384,384),())
    iw,ih=geo["size"]
    tw,th=select_best_resolution((iw,ih),model.config.image_grid_pinpoints)
    assert (tw//size)*(th//size)+1==features.shape[0]
    tiles=features[1:].view(th//size,tw//size,n,n,-1).permute(4,0,2,1,3).contiguous().flatten(1,2).flatten(2,3)
    channels,h0,w0=tiles.shape
    tiles=unpad_image(tiles,(iw,ih))
    _,h,w=tiles.shape
    times=math.sqrt(h*w/(4*n*n))
    if times>1.1:
        return prompt,geo,dict(status="NOT_RUN_RESAMPLED_GRID_NEEDS_SPATIAL_FOOTPRINT_VALIDATION",ratio=times)
    sep=model.model.image_newline[:,None,None].expand(channels,h,1).to(tiles.device)
    merged=torch.cat((features[0],torch.cat((tiles,sep),dim=-1).flatten(1,2).transpose(0,1)),dim=0)
    start,end=geo["vision_start"],geo["vision_end"]
    assert torch.equal(merged,prompt[0,start:end])
    # Convert processor pixel padding into patch centers and extents. All compared cells exclude border padding.
    sw,sh=tw/iw,th/ih
    nw,nh=(tw,min(math.ceil(ih*sw),th)) if sw<sh else (min(math.ceil(iw*sh),tw),th)
    px,py=(tw-nw)//2,(th-nh)//2
    oy=(h0-h)//2; ox=(w0-w)//2
    cells=[]
    for r in range(h):
        for c in range(w):
            ar,ac=r+oy,c+ox
            sx=ac//n*size+ac%n*patch_size
            sy=ar//n*size+ar%n*patch_size
            center_x=(sx+patch_size/2-px)*iw/nw
            center_y=(sy+patch_size/2-py)*ih/nh
            if not (0<=center_x<iw and 0<=center_y<ih):
                continue
            box=[max(0,(sx-px)*iw/nw),max(0,(sy-py)*ih/nh),
                 min(iw,(sx+patch_size-px)*iw/nw),min(ih,(sy+patch_size-py)*ih/nh)]
            cells.append(dict(index=start+n*n+r*(w+1)+c,center=[center_x,center_y],pixel_box=box,
                              resized_patch_box=[sx,sy,sx+patch_size,sy+patch_size],grid=[ar,ac]))
    newline=[start+n*n+r*(w+1)+w for r in range(h)]
    all_visual=sorted(set(range(start,end))-set(newline))
    return prompt,geo,dict(status="PASS_BITWISE_FEATURE_LAYOUT",visual_keys_all=all_visual,local_cells=cells,
        newline=newline,global_base=[start,start+n*n],process_target=[tw,th],resize_content=[nw,nh],
        padding=[px,py],post_unpad_grid=[h,w],vision_patch_size=patch_size,base_grid=[n,n],
        local_patch_order="tile rows, tile cols, patch rows and cols interleaved, native unpad, row newline",
        footnote="Spatial footprint is not a semantic isolation guarantee. Local guidance excludes the base image and newline separators.")


def bounded(cells,box):
    x0,y0,x1,y1=box
    distance=lambda q: (q["center"][0]-(x0+x1)/2)**2+(q["center"][1]-(y0+y1)/2)**2
    return sorted((q for q in cells if x0<=q["center"][0]<=x1 and y0<=q["center"][1]<=y1),key=distance)


@contextmanager
def observed_attention(labels,watch,selected,masses,native_keys=False):
    fn=torch.nn.functional.scaled_dot_product_attention
    count=0
    def bridge(q,k,v,attn_mask=None,dropout_p=0.,is_causal=False,*,scale=None,enable_gqa=False):
        nonlocal count
        layer=count
        count+=1
        mask=attn_mask
        assert not is_causal and dropout_p==0.0 and q.shape[-2]==k.shape[-2]==len(labels)
        if watch and layer in LAYERS:
            if selected:
                gate=torch.zeros((1,1,len(labels),len(labels)),device=q.device,dtype=q.dtype)
                qi=torch.tensor(watch,device=q.device)
                keys=torch.tensor(selected,device=q.device)
                gate[0,0,qi[:,None],keys]=1.0
                if mask is not None:
                    gate=gate.masked_fill(~mask,-torch.inf) if mask.dtype==torch.bool else gate+mask
                mask=gate
            raw,_=read_rows(q,k,attn_mask,watch,scale,enable_gqa)
            active=read_rows(q,k,mask,watch,scale,enable_gqa)[0] if selected else raw
            columns={}
            for lab in ("VISION","USER_PROMPT","REFERENCE","ORDINARY_COMMITTED","MASK","VISION_SEPARATOR","TEMPLATE_SPECIAL","GEN_SPECIAL","FORMING"):
                found=[j for j,x in enumerate(labels) if x==lab]
                columns[lab]=active[:,:,found].sum(-1).cpu().tolist()
            masses.append(dict(layer=layer,mass=columns,watch=watch,selected_count=len(selected),
                selected_before=raw[:,:,selected].sum(-1).cpu().tolist() if selected else None,
                selected_after=active[:,:,selected].sum(-1).cpu().tolist() if selected else None,
                native_per_key=raw.mean((0,1)).cpu().tolist() if native_keys else None))
        kw=dict(attn_mask=mask,dropout_p=dropout_p,is_causal=is_causal)
        if scale is not None:kw["scale"]=scale
        if enable_gqa:kw["enable_gqa"]=True
        return fn(q,k,v,**kw)
    torch.nn.functional.scaled_dot_product_attention=bridge
    try:
        yield
        assert count==32
    finally:
        torch.nn.functional.scaled_dot_product_attention=fn


def match_region(cells,covered,uncovered,base,case,k):
    excluded={r["index"] for r in covered+uncovered}
    others=[r for r in cells if r["index"] not in excluded]
    measure=lambda cell:base[cell["index"]]
    target=sum(measure(c) for c in uncovered)
    center=tuple(sum(r["center"][dim] for r in uncovered)/k for dim in (0,1))
    pool=[]
    for origin in others[::4]:
        x,y=origin["center"]
        block=sorted(others,key=lambda c:(c["center"][0]-x)**2+(c["center"][1]-y)**2)[:k]
        if len(block)!=k:continue
        mk=sum(measure(c) for c in block)
        relative=abs(mk-target)/max(1e-9,target)
        distance=math.dist(center,(x,y))/max(1,math.hypot(*case["image_size"]))
        pool.append((relative+0.05*distance,origin["index"],relative,block))
    if not pool:return [],{"status":"NOT_RUN_NO_MATCH"}
    _,_,gap,block=min(pool)
    if gap>.50:return [],{"status":"NOT_RUN_ATTENTION_MASS_GAP_GT_50_PERCENT","mass_relative_gap":gap}
    return block,{"status":"WEAK_MATCH" if gap>.15 else "MASS_WITHIN_15_PERCENT","mass_relative_gap":gap}


def describe(out,native,x,tok,case,queries):
    top,p,lp,c=out
    _,p0,lp0,_=native
    virtual=[int(top[j]) if z==MASK else z for j,z in enumerate(x)]
    stop=x.index(EOT) if EOT in x else len(x)
    stats=[]
    for j in queries:
        a,b=lp0[j],lp[j]
        aa,bb=p0[j],p[j]
        m=torch.logaddexp(a,b)-math.log(2)
        js=0.5*(aa*(a-m).nan_to_num()).sum()+0.5*(bb*(b-m).nan_to_num()).sum()
        def topinfo(z):
            v,i=z.topk(10)
            return [i.tolist(),v.exp().tolist(),[tok.decode([a]) for a in i.tolist()]]
        old=case["virtual"][j]
        stats.append(dict(index=j,risk_id=old,original_probability=float(aa[old]),guided_probability=float(bb[old]),
               top1=int(top[j]),native_top1=int(native[0][j]),ranking_confidence=float(c[j]),top10=topinfo(b),native_top10=topinfo(a),
               entropy=float(-(bb*b.nan_to_num(neginf=-1e30)).sum()),native_entropy=float(-(aa*a.nan_to_num(neginf=-1e30)).sum()),
               margin=float(b.topk(2).values.diff().abs()[0]),js=float(js)))
    return dict(virtual_ids=virtual,virtual_text=tok.decode(virtual[:stop],skip_special_tokens=False),queries=stats)


@torch.inference_mode()
def main():
    global IMAGES
    plan_path=HERE/"pr8m_state_panel.json"
    assert sha256(plan_path.read_bytes()).hexdigest()==plan_path.with_suffix(".sha256").read_text().strip()
    plan=json.loads(plan_path.read_text())
    import runtime_e8
    runtime_e8.IMAGES=HERE.parent/"PR6/images"
    out=HERE/"fixed_results"
    out.mkdir(exist_ok=False)
    tok,model,proc=load(plan)
    for case in plan["cases"]:
        t=perf_counter()
        prompt,geo,mapping=maps(model,tok,proc,case)
        torch.cuda.synchronize()
        vision_s=perf_counter()-t
        case["image_size"]=geo["size"]
        x=case["before"]
        if not mapping["status"].startswith("PASS"):
            write(out/f'{case["case"]}.json.gz',dict(status="NOT_RUN_MAPPING",mapping=mapping,nfe=0))
            continue
        engine=BEngine(model,prompt)
        q=[engine.g+j for j in case["select"]]
        labels=key_regions(model,prompt,geo,tok,case["image"],x)
        for j in case["reference"]:
            if x[j]!=MASK: labels[engine.g+j]="REFERENCE"
        torch.cuda.reset_peak_memory_stats()
        native=engine.predict(x,"D0_NATIVE")
        v=[int(native[0][j]) if z==MASK else z for j,z in enumerate(x)]
        assert v==case["virtual"],case["case"]
        got=engine.choose(x,native,len(case["plan"]))
        assert got and got[0]==case["plan"] and got[3]==case["native_after"],case["case"]
        a=[]
        with observed_attention(labels,q,[],a,native_keys=True):
            witness=engine.predict(x,"D0_OBSERVER_REPLAY")
        assert all(torch.equal(z,b) for z,b in zip(native,witness))
        del witness
        mapkeys=[r["index"] for r in mapping["local_cells"]]
        assert all(labels[j]=="VISION" for j in mapkeys)
        assert all(labels[j]=="VISION_SEPARATOR" for j in mapping["newline"])
        base=[sum(m["native_per_key"][j] for m in a)/len(a) for j in range(len(labels))]
        cov=bounded(mapping["local_cells"],case["covered"]["box"])
        unc=bounded(mapping["local_cells"],case["uncovered"]["box"])
        k=min(len(cov),len(unc))
        if k<2:
            write(out/f'{case["case"]}.json.gz',dict(status="NOT_RUN_TOO_FEW_REGION_TOKENS",mapping=mapping,nfe=sum(engine.calls.values())))
            continue
        cov,unc=cov[:k],unc[:k]
        d4,match=match_region(mapping["local_cells"],cov,unc,base,case,k)
        regions={"D1":mapping["visual_keys_all"],"D2":[c["index"] for c in cov],"D3":[c["index"] for c in unc],"D4":[c["index"] for c in d4]}
        region_boxes={"D2":cov,"D3":unc,"D4":d4}
        arms={"D0":dict(status="COMPLETE",**describe(native,native,x,tok,case,case["select"]),attention=a)}
        for arm,sel in regions.items():
            if not sel:
                arms[arm]=dict(status="NOT_RUN_NO_MATCH")
                continue
            t=perf_counter()
            measures=[]
            with observed_attention(labels,q,sel,measures):
                guided=engine.predict(x,arm)
            torch.cuda.synchronize()
            arms[arm]=dict(status="COMPLETE",seconds=perf_counter()-t,
                 **describe(guided,native,x,tok,case,case["select"]),attention=measures)
            del guided
        write(out/f'{case["case"]}.json.gz',dict(status="MEASURED",case=case["case"],geometry=geo,mapping=mapping,
            source_state_sha256=case["state_sha256"],observer_native_bitwise_equal=True,native_archive_parity=True,regions=regions,
            match=match,region_boxes=region_boxes,arms=arms,vision_seconds=vision_s,forward_counts=dict(engine.calls),
            nfe=sum(engine.calls.values()),peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20))
        print(case["case"],"MEASURED",dict(engine.calls),flush=True)
    write(out/"complete.json",dict(status="COMPLETE",cases=len(plan["cases"])))


if __name__=="__main__":
    main()
