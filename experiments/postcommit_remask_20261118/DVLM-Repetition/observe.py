"""Side-channel statistics computed without changing native logits or SDPA outputs."""
from collections import defaultdict
from contextlib import contextmanager
import math
import torch

from records import MASK, PROTOCOL, append


def js_log(a, b):
    middle = torch.logaddexp(a,b)-math.log(2)
    return ((a.exp()*(a-middle)).nan_to_num().sum(-1)
            +(b.exp()*(b-middle)).nan_to_num().sum(-1))*0.5


class Predictions:
    def __init__(self):
        self.previous={}
        self.stability=defaultdict(list)

    def measure(self, logits, predicted, before, planned_positions):
        active=[i for i,t in enumerate(before) if t==MASK]
        result=[]
        current={}
        for start in range(0,len(active),16):
            group=active[start:start+16]
            raw=logits[group]
            lp=raw.float().log_softmax(-1)
            p=lp.exp()
            entropy=-(p*lp).nan_to_num().sum(-1)
            val, ids=lp.topk(5,dim=-1)
            val64=raw.double()
            exact=(val64.max(-1).values-val64.logsumexp(-1)).exp().tolist()
            present=[(k,i) for k,i in enumerate(group) if i in self.previous]
            shifts={}
            if present:
                indices,positions=zip(*present)
                previous=torch.stack([self.previous[j] for j in positions]).to(lp.device)
                shifts=dict(zip(positions,js_log(lp[list(indices)],previous).clamp_min(0).tolist(),strict=True))
            saved=lp.cpu()
            for k,(j,c,h,t,probs,gap) in enumerate(zip(
                      group,exact,entropy.tolist(),ids.tolist(),val.exp().tolist(),
                      (val[:,0]-val[:,1]).tolist(),strict=True)):
                pred=int(predicted[j])
                history=self.stability[j]
                history.append(pred)
                stable={}
                for width in (2,4,8):
                    win=history[-width:]
                    stable[f"observed_{width}"]=len(win)
                    stable[f"stable_{width}"]=win.count(pred)/len(win)
                    stable[f"switches_{width}"]=sum(a!=b for a,b in zip(win,win[1:]))
                run=0
                for token in reversed(history):
                    if token!=pred:break
                    run+=1
                result.append(dict(pos=j,native_top1=pred,p_max=c,top_ids=t,top_probs=probs,
                                   entropy=h,margin_logit=gap,margin_probability=probs[0]-probs[1],
                                   temporal_js=shifts.get(j),consecutive=run,**stable))
                if j not in planned_positions:
                    current[j]=saved[k].clone()
        self.previous=current
        return result


class Attention:
    def __init__(self, model, embeds, geo, tokenizer, row, stream, query_plan=None):
        self.stream=stream
        self.g=geo["g0"]
        self.layers=set(PROTOCOL["attention_layers_zero_based"])
        self.previous={}
        self.next={}
        self.forward=0
        self.before=[]
        self.query_plan=query_plan
        self.vision_start,self.vision_end=geo["vision_start"],geo["vision_end"]
        sep=set()
        if hasattr(model.model,"image_newline"):
            newline=model.model.image_newline.to(device=embeds.device,dtype=embeds.dtype)
            sep={self.vision_start+j for j in
                 (embeds[0,self.vision_start:self.vision_end]==newline).all(-1).nonzero().flatten().tolist()}
        self.visual=[i for i in range(self.vision_start,self.vision_end) if i not in sep]
        phrase=tokenizer(row["prompt"],add_special_tokens=False).input_ids
        raw=geo["raw_input_ids"]
        starts=[s for s in range(len(raw)) if raw[s:s+len(phrase)]==phrase]
        if len(starts)!=1 or starts[0]<=self.vision_start or len(self.visual)<2:
            raise ValueError("Unverified visual or prompt indices")
        start=starts[0]+self.vision_end-self.vision_start-1
        self.prompt=list(range(start,start+len(phrase)))

    def begin(self, before, block_start, block_end):
        self.layer=0
        self.forward+=1
        self.before=before
        self.block=range(block_start,block_end)
        self.next={}

    def finish(self):
        if self.layer!=32:
            raise ValueError(f"Expected 32 native SDPA calls, observed {self.layer}")
        self.previous=self.next

    @contextmanager
    def installed(self):
        original=torch.nn.functional.scaled_dot_product_attention
        def bridge(q,k,v,attn_mask=None,dropout_p=0.,is_causal=False,*,scale=None,enable_gqa=False):
            layer=self.layer
            self.layer+=1
            if layer in self.layers:
                if is_causal or dropout_p or q.shape[-2]!=k.shape[-2] or q.shape[-2]!=self.g+len(self.before):
                    raise ValueError("Attention geometry no longer matches full-window protocol")
                self.measure(layer,q,k,attn_mask,scale,enable_gqa)
            kwargs=dict(attn_mask=attn_mask,dropout_p=dropout_p,is_causal=is_causal)
            if scale is not None:kwargs["scale"]=scale
            if enable_gqa:kwargs["enable_gqa"]=True
            return original(q,k,v,**kwargs)
        torch.nn.functional.scaled_dot_product_attention=bridge
        try:
            yield
        finally:
            torch.nn.functional.scaled_dot_product_attention=original

    def measure(self, layer, q, k, mask, scale, gqa):
        if q.shape[1]!=k.shape[1]:
            if not gqa or q.shape[1]%k.shape[1]:
                raise ValueError("Unsupported head mapping")
            k=k.repeat_interleave(q.shape[1]//k.shape[1],dim=1)
        if self.query_plan is None:
            # Deterministic on-policy sample, shared across layers. Exact event
            # windows not covered here use explicit parity-checked replay.
            masked, committed = [], []
            for j in self.block:
                (masked if self.before[j]==MASK else committed).append(j)
            def spread(seq,num):
                return [seq[(k*len(seq))//num] for k in range(num)] if len(seq)>num else seq
            watch={i:[] for i in spread(masked,8)+spread(committed,4)}
        else:
            watch=self.query_plan.get(self.forward,{})
        visual=torch.tensor(self.visual,device=q.device)
        committed=[self.g+i for i,t in enumerate(self.before) if t not in (MASK,126348,126080,126081,126346,126347)]
        masked=[self.g+i for i,t in enumerate(self.before) if t==MASK]
        with torch.autocast("cuda",enabled=False):
            keys=k[0].float().transpose(-1,-2)
            coords=sorted(watch)
            for offset in range(0,len(coords),16):
                chunk=coords[offset:offset+16]
                qi=torch.tensor([self.g+j for j in chunk],device=q.device)
                score=(q[0].index_select(1,qi).float()@keys)*(scale if scale is not None else q.shape[-1]**-.5)
                if mask is not None:
                    bias=mask.expand(1,q.shape[1],q.shape[-2],k.shape[-2])[0].index_select(1,qi)
                    if bias.dtype==torch.bool:
                        score.masked_fill_(~bias,-torch.inf)
                    else:
                        score+=bias.float()
                weights=score.softmax(-1)
                visual_weights=weights.index_select(-1,visual)
                mass=visual_weights.sum(-1)
                good=mass>PROTOCOL["visual_mass_minimum"]
                norm=visual_weights/mass.clamp_min(PROTOCOL["visual_mass_minimum"])[...,None]
                log_norm=norm.clamp_min(1e-30).log()
                entropy=-(norm*log_norm).sum(-1)
                concentration=torch.sort(norm,descending=True).values.cumsum(-1)
                norm_cpu=norm.cpu()
                scalar_pack=torch.stack([mass,entropy/math.log(len(self.visual)),entropy.exp(),
                    *(concentration[...,max(0, math.ceil(len(self.visual)*fraction)-1)] for fraction in (.01,.05,.1))])
                all_scalars=scalar_pack.cpu().tolist()
                valid=good.cpu().tolist()
                for c,j in enumerate(chunk):
                    cur=norm_cpu[:,c].contiguous()
                    key=(layer,j)
                    prior=self.previous.get(key)
                    self.next[key]=(cur,[v[c] for v in valid])
                    drift=[]
                    names=("mass","visual_entropy","effective_visual_tokens","top01","top05","top10")
                    vals={n:[ls[c] if h==0 or valid[m][c] else None for m,ls in enumerate(hv)]
                          for h,(n,hv) in enumerate(zip(names,all_scalars,strict=True))}
                    if prior is not None:
                        value=js_log(cur.clamp_min(1e-30).log(),prior[0].clamp_min(1e-30).log()).clamp_min(0).tolist()
                        drift=[v if prior[1][h] and valid[h][c] else None for h,v in enumerate(value)]
                    ref=[self.g+i for i in watch[j] if self.g+i in committed and i!=j]
                    local=[i for i in range(max(self.g,self.g+j-8),min(self.g+len(self.before),self.g+j+9))
                           if i!=self.g+j]
                    regions={"committed": [i for i in committed if i!=self.g+j],
                             "reference": ref, "ordinary": [i for i in committed if i not in ref and i!=self.g+j],
                             "mask": [i for i in masked if i!=self.g+j], "prompt": self.prompt, "local": local}
                    # Ordinary without a reference annotation means all other committed tokens.
                    counts={name:len(keys_) for name,keys_ in regions.items()}
                    region_matrix=torch.stack([weights[:,c,ix].sum(-1) for ix in regions.values()])
                    region_mass={n:v for n,v in zip(regions,region_matrix.cpu().tolist(),strict=True)}
                    append(self.stream,dict(forward=self.forward,query=j,layer=layer,
                        state="MASK" if self.before[j]==MASK else "COMMITTED",
                        visual_tokens=len(self.visual),visual_region_indices_hash=self.visual_hash,
                        reference_annotation=self.query_plan is not None,region_count=counts,region_mass=region_mass,
                        region_density={n:[w/counts[n] for w in region_mass[n]] if counts[n] else None for n in regions},
                        drift=drift,**vals))

    @property
    def visual_hash(self):
        if not hasattr(self,"_visual_hash"):
            from records import fingerprint
            self._visual_hash=fingerprint(self.visual)
        return self._visual_hash
