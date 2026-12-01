"""Replay frozen B32 states and measure visibility and historical KV separately."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import time

import torch
import torch.nn.functional as F
from transformers import __version__ as transformers_version
from llava.model.builder import load_pretrained_model

from attention import probability_rows
from block_worker import image_inputs
from dual_cache import DualCache
from e1 import Tokenizer, MASK, EOS
from prediction import detect, signature
from prefix_sampler import PrefixSampler

HERE=Path(__file__).resolve().parent
VIEW=Path(os.environ.get('DYNAMICS_MODEL_VIEW', '/root/likeda/runtime_20261108/lladav_runview/paper_model'))
LAYERS=(0,8,16,24,31)
BANNED=(126081,126080,126346,126347)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path,value):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False)+'\n')
    temp.replace(path)


class Observer:
    def __init__(self,positions,offset,g0,end,block_start,image,view,enabled):
        self.positions=positions
        self.offset=offset
        self.g0=g0
        self.end=end
        self.block_start=block_start
        self.image=image
        self.view=view
        self.enabled=enabled
        self.layer=0
        self.rows={}

    @contextmanager
    def installed(self):
        original=F.scaled_dot_product_attention

        def sdpa(q,k,v,attn_mask=None,dropout_p=0.,is_causal=False,**kw):
            layer=self.layer
            self.layer+=1
            assert not is_causal and not dropout_p
            assert k.shape[-2]==self.g0+128
            expected_queries={'V0':self.g0+128,'V1':self.g0+128,
                              'V2':self.g0+128-self.offset,
                              'V3':32 if self.offset else self.g0+128}
            assert q.shape[-2]==expected_queries[self.view]
            if self.view=='V1':
                assert self.offset==0 and q.shape[-2]==k.shape[-2]
                if attn_mask is None:
                    attn_mask=q.new_zeros(1,1,q.shape[-2],k.shape[-2])
                else:
                    attn_mask=attn_mask.clone()
                if attn_mask.dtype==torch.bool:
                    attn_mask[:,:,self.block_start:self.end,self.end:]=False
                else:
                    attn_mask[:,:,self.block_start:self.end,self.end:]=-torch.inf
            out=original(q,k,v,attn_mask=attn_mask,dropout_p=dropout_p,is_causal=is_causal,**kw)
            if self.enabled and layer in LAYERS:
                ix=[self.g0+p-self.offset for p in self.positions]
                assert all(0<=i<q.shape[-2] for i in ix)
                probs,allowed=probability_rows(torch,q,k,attn_mask,ix,kw.get('scale'),kw.get('enable_gqa',False))
                if self.view=='V1':
                    assert not allowed[...,self.end:].any() and allowed[...,:self.end].all()
                else:
                    assert allowed.all()
                self.rows[layer]=(probs,allowed,q.shape[-2],k.shape[-2])
            return out

        F.scaled_dot_product_attention=sdpa
        try:
            yield
        finally:
            F.scaled_dot_product_attention=original
        assert self.layer==32
        assert not self.enabled or tuple(self.rows)==LAYERS

    def summarize(self,risk,before):
        result=[]
        for layer,(probs,allowed,nq,nk) in self.rows.items():
            for index,pos in enumerate(self.positions):
                other=sorted({self.g0+i for event in risk.get(pos,[]) for i in
                              (event['second'] if pos in event['first'] else event['first'])
                              if before[i]!=MASK and before[i]!=EOS})
                for head in range(probs.shape[0]):
                    row=probs[head,index]
                    visible=allowed[head,index]
                    count=int(visible.sum())
                    future_keys=int(visible[self.end:].sum())
                    future=float(row[self.end:].sum()) if future_keys else None
                    copied=[p for p in other if bool(visible[p])]
                    cross=float(row[copied].sum()) if copied else None
                    result.append(dict(view=self.view,pos=pos,layer=layer,head=head,query_rows=nq,key_rows=nk,
                        visible_keys=count,future_keys=future_keys,future_mass=future,
                        future_density=future/future_keys if future_keys else None,
                        future_enrichment=future*count/future_keys if future_keys else None,
                        cross_copy_keys=len(copied),cross_copy_mass=cross,
                        cross_copy_enrichment=cross*count/len(copied) if copied else None,
                        image_mass=float(row[self.image[0]:self.image[1]].sum())))
        return result


def event_map(tokenizer,special,before,after,top,eligible):
    forecast=before.copy()
    for pos,val in top.items():
        if before[pos]==MASK and val not in special:
            forecast[pos]=val
    old,invalid_old=detect(tokenizer,before,special)
    pred,invalid_pred=detect(tokenizer,forecast,special)
    commit,invalid_commit=detect(tokenizer,after,special)
    known={signature(e) for e in old}
    predicted=[e for e in pred if signature(e) not in known]
    planned=[e for e in commit if signature(e) not in known]
    risk={p:[e for e in predicted+planned if p in e['first'] or p in e['second']] for p in eligible}
    return dict(D0=old,D1=predicted,D2=planned,roundtrip_invalid=[invalid_old,invalid_pred,invalid_commit]),risk


def js(a,b):
    m=(a+b)/2
    a_on=a>0
    b_on=b>0
    return float(((a[a_on]*(a[a_on].log()-m[a_on].log())).sum()
                  +(b[b_on]*(b[b_on].log()-m[b_on].log())).sum())/2)


def p_metrics(logits,probs,candidate,old):
    top=torch.topk(probs,2)
    positive=probs>0
    return dict(v0_candidate_id=candidate,v0_candidate_probability=float(probs[candidate]),
                raw_candidate_logit=float(logits[candidate]),v0_candidate_rank=1+int((probs>probs[candidate]).sum()),
                original_token_id=old if old!=MASK else None,
                p_original_token=float(probs[old]) if old!=MASK else None,
                top1=int(probs.argmax()),p_top1=float(top.values[0]),margin=float(top.values[0]-top.values[1]),
                entropy_nats=-float((probs[positive]*probs[positive].log()).sum()))


def forward(model,embeds,position_ids,observer):
    with torch.autocast('cuda',dtype=torch.float16):
        with observer.installed():
            hidden=model.model(inputs_embeds=embeds,position_ids=position_ids,use_cache=False).last_hidden_state
        suffix=observer.g0+128-observer.offset-hidden.shape[1]
        assert suffix>=0
        if observer.offset or suffix:
            hidden=F.pad(hidden,(0,0,observer.offset,suffix))
        start=observer.block_start
        return model.lm_head(hidden)[0,start:start+32].float()


def execute(model,inputs,image,trace,case_id,tok,special,audit):
    device=inputs.device
    g0=inputs.shape[1]
    absolute=torch.arange(g0+128,device=device)[None]
    dual=DualCache(model,True,32,128,'full_suffix')
    prefix=PrefixSampler(model,True,32,128,'full_suffix')
    counts={v:0 for v in ('V0','V1','V2','V3','shared_cache_build','V0_gate_plain')}
    output=[]
    eos_extra=[]
    elapsed={key:0. for key in counts}
    for frame in trace:
        n=frame['forward']
        block,step=divmod(n-1,8)
        emits_eos=EOS in frame['proposed']
        measured=step in (0,7)
        if not measured and not emits_eos:
            continue
        lo,hi=block*32,(block+1)*32
        start,end=g0+lo,g0+hi
        before=frame['before']
        positions=frame['positions']
        assert all(before[p]==MASK and lo<=p<hi for p in positions)
        embeds=torch.cat((inputs,model.model.embed_tokens(torch.tensor([before],device=device))),1)
        obs={}
        logits={}

        def run(view,cache=None,enabled=True,count_as=None):
            count=count_as or view
            counts[count]+=1
            off=cache.offset if cache else 0
            end_input=end if cache is dual and not dual.build else g0+128
            recorder=Observer(positions,off,g0,end,start,image,view,enabled)
            obs[view]=recorder
            torch.cuda.synchronize()
            started=time.perf_counter()
            result=forward(model,embeds[:,off:end_input],absolute[:,off:end_input],recorder)
            torch.cuda.synchronize()
            elapsed[count]+=time.perf_counter()-started
            return result

        logits['V0']=run('V0',enabled=measured)
        if not audit:
            full_obs=obs['V0']
            bare=run('V0',enabled=False,count_as='V0_gate_plain')
            assert torch.equal(bare,logits['V0'])
            obs['V0']=full_obs
            audit.update(v0_exact_logits=True,torch=torch.__version__,gpu=torch.cuda.get_device_name(),
                         absolute_position_ids=True,restricted_scope='all 32 layers, current-block queries only')
        score_logits=logits['V0'].clone()
        score_logits[:,list(BANNED)]=-torch.inf
        probs0=score_logits.double().softmax(-1)
        c0,top0=probs0.max(-1)
        selectable=torch.tensor(before[lo:hi],device=device).eq(MASK)
        actual=sorted(lo+i for i in torch.topk(c0.masked_fill(~selectable,-torch.inf),4).indices.tolist())
        assert actual==positions,(case_id,n,'expected commits',positions,actual)
        ids=[int(top0[p-lo]) for p in positions]
        assert ids==frame['proposed'],(case_id,n,'token IDs',ids,frame['proposed'])
        delta=max(abs(float(c0[p-lo])-old) for p,old in zip(positions,frame['confidence'],strict=True))
        assert delta<.003,(case_id,n,'archive confidence',delta)
        for p,t in zip(positions,ids,strict=True):
            if t==EOS:
                eos_extra.append(dict(forward=n,pos=p,probability=float(c0[p-lo]),raw_logit=float(logits['V0'][p-lo,EOS]),rank=1))
        if not measured:
            continue

        logits['V1']=run('V1')
        if step==0:
            dual.prefix_length=start
            dual.offset=0
            dual.build=True
            with dual.installed():
                dual.events.append({})
                logits['V3']=run('V3',dual,count_as='shared_cache_build')
                # This executed build is the true block-start state for both
                # caches. Same full projections and RoPE, identical build path.
                past={layer:(k[:,:,:start].clone(),v[:,:,:start].clone()) for layer,(k,v) in dual.kv.items()}
                historical=dict(dual.kv)
            obs['V2']=obs['V3']
            logits['V2']=logits['V3']
            build_sha=hashlib.sha256(json.dumps(before,separators=(',',':')).encode()).hexdigest()
            build_forward=n
        else:
            assert build_forward==n-step and len(historical)==len(past)==32
            for view,cache,stored in (('V2',prefix,past),('V3',dual,historical)):
                cache.prefix_length=cache.offset=start
                cache.build=False
                with cache.installed():
                    cache.kv.update(stored)
                    cache.events.append({})
                    logits[view]=run(view,cache)

        events,risk=event_map(tok,special,before,frame['after'],
                              {lo+i:int(t) for i,t in enumerate(top0.tolist())},positions)
        stats=[]
        for p in positions:
            local=p-lo
            baseline=probs0[local]
            candidate=int(top0[local])
            views={}
            for view,matrix in logits.items():
                raw=matrix[local]
                masked=raw.clone()
                masked[list(BANNED)]=-torch.inf
                probs=masked.double().softmax(-1)
                row=p_metrics(raw,probs,candidate,before[p])
                row['js_vs_v0']=js(baseline,probs)
                support=baseline>0
                row['kl_v0_to_view']=float((baseline[support]*(baseline[support].log()-probs[support].log())).sum())
                row['top1_flip']=row['top1']!=candidate
                views[view]=row
            repeat_delta=(torch.log_softmax(score_logits[local].double(),0)[candidate]
                          -torch.log_softmax(logits['V1'][local].double().masked_fill(
                              torch.isin(torch.arange(logits['V1'].shape[-1],device=device),torch.tensor(BANNED,device=device)), -torch.inf),0)[candidate])
            stats.append(dict(pos=p,risk_kinds=sorted({e['kind'] for e in risk[p]}),
                              delta_repeat=float(repeat_delta) if risk[p] else None,views=views))
        attention=[]
        for view,rec in obs.items():
            attention.extend([dict(row,view=view) for row in rec.summarize(risk,before)])
        output.append(dict(forward=n,block=block+1,confidence_delta=delta,pre_state=before,
                           active_top1=top0.tolist(),history_forward=build_forward,history_state_sha256=build_sha,
                           events=events,positions=positions,scores=stats,attention=attention))
    return dict(case=case_id,states=output,eos_v0=eos_extra,forwards=counts,forward_seconds=elapsed)


@torch.inference_mode()
def main():
    cfg=json.loads((HERE/'input.json').read_bytes())
    assert digest(HERE/'input.json')==json.loads((HERE/'seal.json').read_bytes())['input_sha256']
    assert (torch.__version__,transformers_version,torch.version.cuda)==('2.4.1+cu121','4.39.3','12.1')
    assert torch.cuda.device_count()==1
    torch.manual_seed(0)
    tokenizer,model,image_processor,_=load_pretrained_model(str(VIEW),None,'llava_llada',device_map='cuda:0',attn_implementation='sdpa')
    model.eval()
    assert model.model.config._attn_implementation=='sdpa'
    assert next(model.parameters()).dtype==torch.float16
    from inspect import getfile, unwrap
    assert digest(Path(getfile(unwrap(model.generate_with_embeds))))==cfg['source_lock']['live_original_sampler_sha256']
    assert digest(Path(getfile(type(model.model))))==cfg['source_lock']['live_original_forward_sha256']
    assert tokenizer.convert_tokens_to_ids('<|eot_id|>')==EOS
    os.environ['LLADA_CONF_GEN_ONLY']='1'
    tok=Tokenizer.from_file(str(VIEW/'tokenizer.json'))
    special={i for i,t in tok.get_added_tokens_decoder().items() if t.special}|{MASK,EOS,*BANNED}
    out=HERE/'run'
    out.mkdir(exist_ok=True)
    audit={}
    counts={}
    for case,state in cfg['states'].items():
        s=dict(state,expanded_prompt_tokens=state['g0'])
        embeddings,vision=image_inputs(model,tokenizer,image_processor,s)
        result=execute(model,embeddings,vision,state['trace'],case,tok,special,audit)
        assert len(result['states'])==8
        save(out/(case+'.json'), result)
        counts[case]=result['forwards']
        save(out/'attention_validation.json',audit)
        print(case,result['forwards'],flush=True)
    save(out/'complete.json',dict(cases=counts,validation=audit,device=os.environ['CUDA_VISIBLE_DEVICES'],
                                  peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20))


if __name__=='__main__':
    main()
