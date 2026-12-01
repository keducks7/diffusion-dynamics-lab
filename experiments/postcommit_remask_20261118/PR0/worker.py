"""Observe native LLaDA-V without replacing its sampler or its SDPA output."""
from contextlib import ExitStack, contextmanager
from hashlib import sha256
import gzip
import json
import linecache
from pathlib import Path
import os
import sys
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from runtime_e8 import load, prefill

HERE = Path(__file__).resolve().parent
RUN = HERE / "run"
MASK, EOT = 126336, 126348


def write(name, data):
    p = RUN / name
    tmp = p.with_suffix(".tmp")
    if p.suffix == ".gz":
        with gzip.open(tmp, "wt", compresslevel=2) as f:
            json.dump(data, f, allow_nan=False, separators=(",", ":"))
    else:
        tmp.write_text(json.dumps(data, allow_nan=False, indent=2)+"\n")
    tmp.replace(p)


def js(a, b):
    mix = torch.logaddexp(a, b) - 0.6931471805599453
    return (((a-mix)*a.exp()).sum(dim=-1)+((b-mix)*b.exp()).sum(dim=-1)).mul(.5).clamp_min(0)


def pairs_for(ids, updated, mask):
    live = set(mask)
    length = len(ids)
    pairs = {(j, j+lag) for lag in (1,2,4,8,16) for j in range(length-lag) if j in live or j+lag in live}
    for j in mask:
        if updated[j] in (EOT, MASK, 126081, 126080, 126346, 126347):
            continue
        matching = (q for q in range(max(0, j-16), min(length, j+17)) if j!=q and updated[j]==updated[q])
        for q in sorted(matching, key=lambda q:(abs(q-j),q))[:2]:
            pairs.add(tuple(sorted((j,q))))
    return sorted(pairs)


def geometry(m, emb, info):
    lo, hi = info["vision_start"], info["vision_end"]
    newline = getattr(m.model, "image_newline", None)
    merge = m.config.mm_patch_merge_type
    assert "spatial" in merge and "unpad" in merge and newline is not None, merge
    newlines = (emb[0,lo:hi]==newline.to(device=emb.device,dtype=emb.dtype)).all(-1).nonzero().flatten().tolist()
    assert newlines and newlines[-1] == hi-lo-1
    shape = None
    base = 0
    if len(newlines)>1:
        widths = {b-a for a,b in zip(newlines,newlines[1:])}
        assert len(widths)==1
        stride = widths.pop()
        base = newlines[0]-stride+1
        shape = [len(newlines),stride-1]
        assert base >= 0 and base+shape[0]*stride==hi-lo
    else:
        base=hi-lo-1
    info.update(visual_separator_positions=[lo+j for j in newlines],
                visual_valid_positions=[lo+j for j in range(hi-lo) if j not in set(newlines)],
                grid_geometry=dict(base_patches=base,unpadded_rows_columns=shape,serialization="base then row-major tiled map with trailing separator per row",patch_merge_type=merge))
    return info


class Observer:
    def __init__(self, m, info, length, layers, plan, hidden_file, check_logits=False):
        self.g = info["g0"]
        self.length = length
        self.m = m
        self.info = info
        self.layers = tuple(layers)
        self.floor = plan["low_visual_mass"]
        self.topk = plan["attention_topk"]
        self.hidden_file = hidden_file
        self.check_logits = check_logits
        self.frames = []
        self.hidden = {}
        self.visual = {}
        self.previous = None
        self.steps = 0
        self.calls = []
        self.observe_seconds = 0.0
        self.pending = None
        self.sample_geometry = None
        self.probe_hashes = []
        self.visual_pos = None

    def before_model(self, module, args):
        assert not self.hidden and not self.visual and not self.calls
        self.steps += 1

    @contextmanager
    def installed(self):
        original = F.scaled_dot_product_attention
        def passthrough(q, k, v, *args, **kwargs):
            result = original(q,k,v,*args,**kwargs)
            layer = len(self.calls)
            self.calls.append(layer)
            if layer in self.layers:
                then = perf_counter()
                self.visual[layer] = self.attention(q,k,args,kwargs)
                self.observe_seconds += perf_counter()-then
            return result

        def hidden(layer):
            def collect(module, args, result):
                self.hidden[layer] = result[0][0,self.g:self.g+self.length].detach().clone()
            return collect

        with ExitStack() as stack:
            stack.callback(setattr,F,"scaled_dot_product_attention",original)
            if self.layers:
                F.scaled_dot_product_attention = passthrough
                for layer in self.layers:
                    assert self.m.model.layers[layer].self_attn.layer_idx == layer
                    stack.callback(self.m.model.layers[layer].register_forward_hook(hidden(layer)).remove)
            stack.callback(self.m.model.register_forward_pre_hook(self.before_model).remove)
            assert sys.gettrace() is None
            stack.callback(sys.settrace,None)
            sys.settrace(self.dispatch)
            yield

    def attention(self, q, k, args, kw):
        mask = kw.get("attn_mask", args[0] if args else None)
        dropout = kw.get("dropout_p", args[1] if len(args)>1 else 0)
        causal = kw.get("is_causal", args[2] if len(args)>2 else False)
        assert not causal and dropout == 0
        assert q.shape[-2]==k.shape[-2]==self.g+self.length and q.shape[:2]==k.shape[:2] and q.shape[0]==1
        if mask is not None:
            assert bool(mask.all()) if mask.dtype==torch.bool else not bool(torch.count_nonzero(mask))
        if self.sample_geometry is None:
            self.sample_geometry = dict(key_rows=int(k.shape[-2]),query_rows=int(q.shape[-2]),heads=int(q.shape[1]),
                                        bias="none" if mask is None else "all_accessible",causal=False)
        if self.visual_pos is None:
            self.visual_pos = torch.tensor(self.info["visual_valid_positions"],device=q.device)
        heads,n,_ = q[0].shape
        final = torch.empty((heads,self.length,len(self.visual_pos)),device=q.device,dtype=torch.float32)
        mass = torch.empty((heads,self.length),device=q.device,dtype=torch.float32)
        with torch.autocast(device_type=q.device.type,enabled=False):
            kt = k[0].float().transpose(-2,-1)
            scale=kw.get("scale") or q.shape[-1]**-.5
            for j in range(0,self.length,16):
                stop = min(j+16,self.length)
                logits = q[0,:,self.g+j:self.g+stop].float()
                scores = (logits @ kt)*scale
                selected = scores.index_select(-1,self.visual_pos)
                mass[:,j:stop] = (selected.logsumexp(-1)-scores.logsumexp(-1)).exp()
                final[:,j:stop] = selected.softmax(-1)
        return final,mass

    def predictions(self, logits, positions, pairs, pred):
        valid = torch.tensor(positions,device=logits.device)
        rows = logits.index_select(0,valid).float().log_softmax(-1).nan_to_num(neginf=-1e30)
        tops, ids = rows.topk(5,dim=-1)
        probs = tops.exp()
        entropy = -(rows.exp()*rows).sum(-1)
        values = [dict(pos=j,top_ids=ii,top_probs=pp,entropy=h,margin_logit=lm,margin_probability=pm,native_top1=pred[j])
                  for j,ii,pp,h,lm,pm in zip(positions,ids.tolist(),probs.tolist(),entropy.tolist(),
                    (tops[:,0]-tops[:,1]).tolist(),(probs[:,0]-probs[:,1]).tolist(),strict=True)]
        index = {j:i for i,j in enumerate(positions)}
        pair_js = {}
        both = [(a,b) for a,b in pairs if a in index and b in index]
        for start in range(0,len(both),24):
            group = both[start:start+24]
            value = js(rows[[index[a] for a,b in group]],rows[[index[b] for a,b in group]])
            pair_js.update(zip(group,value.tolist(),strict=True))
        if self.previous is not None:
            prev,index_prev,meta=self.previous
            prev_curr=[z for z in values if z["pos"] in index_prev]
            for start in range(0,len(prev_curr),24):
                group=prev_curr[start:start+24]
                loc=[z["pos"] for z in group]
                value=js(prev[[index_prev[j] for j in loc]],rows[[index[j] for j in loc]])
                for z,d in zip(group,value.tolist(),strict=True):
                    old=meta[z["pos"]]
                    z.update(delta_entropy=z["entropy"]-old["entropy"],delta_conf=z["top_probs"][0]-old["top_probs"][0],
                             top1_changed=z["native_top1"]!=old["native_top1"],temporal_js=d)
        self.previous=(rows,index,{z["pos"]:z for z in values})
        return values,pair_js

    def layer_metrics(self, positions, pairs):
        ai=[]; si=[]
        for layer in self.layers:
            visual,mass=self.visual[layer]
            vectors=self.hidden[layer]
            assert bool(torch.isfinite(vectors).all()) and bool(torch.isfinite(mass).all())
            selected=visual[:,positions]
            denom=float(np.log(selected.shape[-1]))
            ent=-(selected*selected.clamp_min(1e-30).log()).sum(-1)/denom
            top=selected.topk(min(self.topk,selected.shape[-1]),dim=-1).values.sum(-1)
            for i,p in enumerate(positions):
                mm=mass[:,p]
                good=mm>=self.floor
                ai.append([layer,p,mm.tolist(),ent[:,i][good].tolist(),top[:,i][good].tolist(),good.tolist()])
            if self.hidden_file is not None:
                np.save(self.hidden_file,vectors[positions].cpu().numpy(),allow_pickle=False)
            for start in range(0,len(pairs),16):
                group=pairs[start:start+16]
                a,b=zip(*group)
                cosine=F.cosine_similarity(vectors[list(a)].float(),vectors[list(b)].float()).tolist()
                vc=F.cosine_similarity(visual[:,list(a)],visual[:,list(b)],dim=-1)
                ok=(mass[:,list(a)]>=self.floor)&(mass[:,list(b)]>=self.floor)
                sums=(vc*ok).sum(dim=0)
                heads=ok.sum(dim=0)
                for (p,q),cs,x,n in zip(group,cosine,sums.tolist(),heads.tolist(),strict=True):
                    si.append([layer,p,q,cs,x/n if n else None,n])
        self.hidden.clear()
        self.visual.clear()
        return ai,si

    def dispatch(self, frame, event, arg):
        if frame.f_code.co_name!="generate_with_embeds":
            return None
        if event!="line":
            return self.dispatch
        f=frame.f_locals
        g,l=self.g,self.length
        if self.pending is not None:
            self.pending["after"]=f["x"][0,g:g+l].tolist()
            self.frames.append(self.pending)
            self.pending=None
        if not linecache.getline(frame.f_code.co_filename,frame.f_lineno).strip().startswith("x[transfer_index] ="):
            return self.dispatch
        then=perf_counter()
        before=f["x"][0,g:g+l].tolist()
        proposed=f["x0"][0,g:g+l].tolist()
        positions=f["transfer_index"][0,g:g+l].nonzero().flatten().tolist()
        current=[i for i,t in enumerate(before) if t==MASK]
        logits=f["logits"][0,g:g+l]
        if self.check_logits:
            data=logits.contiguous().view(torch.uint8).cpu().numpy()
            self.probe_hashes.append(sha256(data).hexdigest())
        preds=[]; att=[]; similarities=[]; js_values=[]
        if self.layers:
            assert len(self.calls)==len(self.m.model.layers) and tuple(sorted(self.visual))==self.layers
            oracle_free=[proposed[i] if i in current else token for i,token in enumerate(before)]
            pairs=pairs_for(before,oracle_free,current)
            preds,both=self.predictions(logits,current,pairs,proposed)
            att,similarities=self.layer_metrics(current,pairs)
            js_values=[[a,b,v] for (a,b),v in both.items()]
        self.calls.clear()
        self.pending=dict(forward=self.steps,before=before,positions=positions,proposed=[proposed[i] for i in positions],
                          native_candidates=[[i,proposed[i]] for i in current], predictions=preds,
                          visual_rows=att,pair_layers=similarities,pair_js=js_values,
                          native_committed_confidence=f["x0_p"][0,g:g+l][positions].tolist())
        self.observe_seconds+=perf_counter()-then
        return self.dispatch


def compact(r):
    return dict(ids=r["ids"],raw_ids=r["raw_ids"],nfe=r["nfe"],trace=[
        {k:f[k] for k in ("before","after","positions","proposed")} for f in r["trace"]])


def generate(m,tok,embed,geo,config,plan,layers,stream=None,probe=False):
    l,b,s=(config[k] for k in ("L","B","S"))
    ob=Observer(m,geo,l,layers,plan,stream,probe)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    then=perf_counter()
    with ob.installed():
        output=m.generate_with_embeds(embed,steps=s,gen_length=l,block_length=b,
                  temperature=0.,tokenizer=tok,stopping_criteria=["<|eot_id|>"])
    torch.cuda.synchronize()
    assert ob.steps==len(ob.frames) and 0<ob.steps<=s
    raw=ob.frames[-1]["after"]
    ids=output[0].tolist()
    assert ids==(raw[:raw.index(EOT)] if EOT in raw else raw) and MASK not in ids
    a=[MASK]*l
    for t,f in enumerate(ob.frames,1):
        assert f["before"]==a and t==f["forward"] and len(set(f["positions"]))==len(f["positions"])
        for j,z in zip(f["positions"],f["proposed"],strict=True):
            assert a[j] in (z,MASK)
            a[j]=z
        assert a==f["after"]
    return dict(**config,nfe=ob.steps,trace=ob.frames,text=tok.decode(ids,skip_special_tokens=True),ids=ids,raw_ids=raw,
                probe_logits_sha256=ob.probe_hashes,kernel_geometry=ob.sample_geometry,seconds=perf_counter()-then,
                observer_host_seconds=ob.observe_seconds,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)


@torch.inference_mode()
def main():
    RUN.mkdir(exist_ok=False)
    plan_path=HERE/"plan.json"
    plan=json.loads(plan_path.read_text())
    assert sha256(plan_path.read_bytes()).hexdigest()==json.loads((HERE/"seal.json").read_bytes())["plan_sha256"]
    refs_file=HERE/"references.json"
    assert sha256(refs_file.read_bytes()).hexdigest()==plan["source_sha256"]["references"]
    refs=json.loads(refs_file.read_bytes())
    tok,m,proc=load(plan)
    layers=plan["layers"]
    versions=dict(gpu=torch.cuda.get_device_name(),gpu_uuid=os.environ["CUDA_VISIBLE_DEVICES"],
                  runtime=torch.__version__,cuda=torch.version.cuda,dtype=str(next(m.parameters()).dtype),layers=layers)
    last_write=0
    for row_index, row in enumerate(plan["panel"]):
        ts=perf_counter()
        emb,g=prefill(m,tok,proc,row)
        g=geometry(m,emb,g)
        g["seconds"]=perf_counter()-ts
        assert g["g0"]==row["expanded_prompt_tokens"]
        configs = sorted(plan["configs"], key=lambda c: c["S"]!=16) if row_index==0 else plan["configs"]
        for c in configs:
            key=f'{row["panel_index"]:02}_L{c["L"]}_S{c["S"]}'
            probe=row_index==0 and c["L"]==128 and c["S"]==16
            clean = generate(m,tok,emb,g,c,plan,[],probe=True) if probe else None
            hidden_path=RUN/f"{key}.hidden.npyseq"
            with hidden_path.open("xb") as stream:
                r=generate(m,tok,emb,g,c,plan,layers,stream,probe=probe)
            r.update(image_id=row["image_id"],panel_index=row["panel_index"],split=row["split"],geometry=g,versions=versions)
            if clean is not None:
                equal=compact(clean)==compact(r)
                logit_equal=clean["probe_logits_sha256"]==r["probe_logits_sha256"]
                write("instrumentation_equivalence.json",dict(path=key,trace_exact=equal,logit_bytes_exact=logit_equal,
                    plain_logit_sha256=clean["probe_logits_sha256"],observed_logit_sha256=r["probe_logits_sha256"],
                    diagnostic_forward=clean["nfe"],plain_seconds=clean["seconds"],observed_seconds=r["seconds"],
                    plain_peak_reserved_mib=clean["peak_reserved_mib"],observed_peak_reserved_mib=r["peak_reserved_mib"]))
                assert equal and logit_equal, "diagnostic trajectory differs from native SDPA"
            if key in refs:
                r["reference_validation"] = "EXACT" if refs[key]==compact(r) else "DIFF_PRESERVED_REJECTED"
            else:
                r["reference_validation"] = "PROBE_EXACT" if probe else "NO_EXTERNAL_REFERENCE_NATIVE_OBSERVER_VALIDATED"
            r["hidden_file"] = dict(name=hidden_path.name,size=hidden_path.stat().st_size,
                encoding="consecutive numpy .npy arrays in forward then selected layer order, with masked prediction positions in row order")
            write(f"{key}.json.gz",r)
            last_write+=1
            print(key,r["nfe"],r["reference_validation"],f"{r['seconds']:.2f}",flush=True)
    write("complete.json",dict(paths=last_write,versions=versions))
    assert last_write==40

if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        if RUN.is_dir():
            write("failed.json",dict(error=repr(exc)))
        raise
