"""Run E7 matched-K continuation after a live native D2 gate."""
import inspect
import json
import os
import time
from pathlib import Path

import torch
from transformers import __version__ as transformers_version

from block_worker import image_inputs
from ebr_runtime import BANNED, COUNTS, EOS, MASK, VIEW, Tokenizer, canonical_sha, digest, load_pretrained_model, save, tensor_sha
from prediction import detect, signature
from repair_core_executed import full_forward_isolation
from e5f_worker import Runner, filled, new_events

HERE=Path(__file__).resolve().parent
OUT=HERE/'run'


class SpanRunner(Runner):
    def probabilities(self,logits,masked):
        top=logits.argmax(-1)
        distribution=logits.double().softmax(-1)
        p=distribution.gather(1,top[:,None]).squeeze(1)
        positions=[i for i in self.watched if bool(masked[i])]
        self.original_probabilities={i:float(distribution[i,self.row['after'][i]]) for i in positions}
        return top,p

    def predict(self,ids,quota,arm,extra_filter=False):
        outcome=super().predict(ids,quota,arm,extra_filter)
        outcome['watched_original_id_probabilities']=self.original_probabilities
        return outcome

    def run(self,meta):
        s=self.row
        planned=s['e7']
        self.watched=sorted({p for row in (planned['structured'],planned['normal']) if row for p in row['positions']})
        before=s['before']
        t=s['forward']
        assert canonical_sha(before)==s['before_sha256']
        live=self.predict(before,4,'A_native')
        first=self.trace_step(t,before,live,live['unmodified_positions'])
        events,_=new_events(self.tok,self.detector_special,before,first['after'])
        candidates=[]
        for e in events:
            if e['kind']!='Partial_R3':
                continue
            ready=[all(before[p] not in self.detector_special for p in e[side]) for side in ('first','second')]
            if sum(ready)==1:
                reference,forming=(e['first'],e['second']) if ready[0] else (e['second'],e['first'])
                candidates.append((e,reference,forming))
        event,reference,forming=min(candidates,key=lambda row:(-len(row[0]['words']),row[0]['first'],row[0]['second']))
        assert signature(event)==signature(planned['d2']) and reference==planned['reference'] and forming==planned['forming']
        assert first['positions']==s['archived_step']['positions'] and first['proposed']==s['archived_step']['proposed']
        assert first['after']==s['after'] and canonical_sha(first['after'])==s['after_sha256']
        start=time.perf_counter()
        native=self.continuation([first],first['after'],'A_native',t+1)
        native['continuation_wall_seconds']=time.perf_counter()-start
        comparisons=[]
        for fresh,old in zip(native['trace'],s['trace'],strict=True):
            field_diff=[k for k in ('forward','before','after','positions','proposed') if fresh[k]!=old[k]]
            gap=max(abs(a-b) for a,b in zip(fresh['confidence'],old['confidence'],strict=True))
            comparisons.append(dict(forward=fresh['forward'],mismatch=field_diff,probability_abs_gap=gap))
        valid=not any(v['mismatch'] for v in comparisons) and native['final_ids']==s['original_ids']
        save(OUT/'A_native.json',native)
        save(OUT/'validation.json',dict(meta,native_exact=valid,live_d2=event,
            same_native_commit=True,comparisons=comparisons,shared_initial_forward=t,
            reference=reference,forming=forming))
        assert valid
        print(s['case'],'native continuation and live D2 passed',flush=True)
        for name,key in (('B_structured_t2m','structured'),('C_normal_t2m','normal')):
            arm=planned[key]
            if arm is None:
                continue
            positions=arm['positions']
            assert len(positions)==len(set(positions))==planned['structured']['k']
            post=first['after'].copy()
            for p in positions:
                assert p<127 and post[p]==before[p] and post[p] not in self.continuation_special
                post[p]=MASK
            assert post.count(MASK)==planned['post_remask_masks']
            alloc=self.model.get_num_transfer_tokens(torch.tensor([post],device=self.prompt.device).eq(MASK),
                                                       planned['remaining_nfe'])[0].tolist()
            assert alloc==planned['quota']
            altered,_=new_events(self.tok,self.detector_special,before,post)
            shared=dict(first,after=post,remask_positions=positions,mask_remaining=post.count(MASK),
                        d2_retained_state=altered,i_is_mask=post[self.i]==MASK,j_is_mask=post[self.j]==MASK)
            start=time.perf_counter()
            branch=self.continuation([shared],post,name,t+1,True)
            branch['continuation_wall_seconds']=time.perf_counter()-start
            branch['shared_first_forward']=True
            branch['new_diagnostic_forwards']=0
            branch['remask_positions']=positions
            assert [r['quota'] for r in branch['trace'][1:]]==planned['quota']
            assert branch['logical_generation_nfe']==32 and branch['new_model_forwards']==planned['remaining_nfe']
            save(OUT/(name+'.json'),branch)
            print(s['case'],name,'complete',flush=True)
        return dict(case=s['case'],counts=dict(COUNTS),gpu_forwards=sum(COUNTS.values()),
                    diagnostic_forwards=0,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                    peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)


@torch.inference_mode()
def main():
    OUT.mkdir(exist_ok=False)
    plan=json.loads((HERE/'plan.json').read_bytes())
    assert json.loads((HERE/'seal.json').read_bytes())['plan_sha256']==digest(HERE/'plan.json')
    assert plan['protocol_sha256']==digest(HERE/'protocol.json')
    chosen=(HERE/'case.txt').read_text().strip()
    row=next(s for s in plan['states'] if s['case']==chosen)
    assert torch.cuda.device_count()==1
    torch.manual_seed(plan['policy']['seed'])
    os.environ['LLADA_CONF_GEN_ONLY']='1'
    tok,model,processor,_=load_pretrained_model(str(VIEW),None,'llava_llada',device_map='cuda:0',attn_implementation='sdpa')
    model.eval()
    assert next(model.parameters()).dtype==torch.float16 and model.model.config._attn_implementation=='sdpa'
    assert digest(VIEW/'tokenizer.json')==plan['tokenizer_sha256']
    for name,source in [('live_original_sampler_sha256',inspect.unwrap(model.generate_with_embeds)),
                        ('live_original_forward_sha256',type(model.model))]:
        assert digest(Path(inspect.getfile(source)))==plan['source_lock'][name]
    detector=Tokenizer.from_file(str(VIEW/'tokenizer.json'))
    special={i for i,z in detector.get_added_tokens_decoder().items() if z.special}|{MASK,EOS,*BANNED}
    assert special==set(plan['policy']['risk_detector_special_ids'])
    t2m_special=set(tok.all_special_ids)|{MASK,EOS,*BANNED}
    assert sorted(t2m_special)==row['e5e_validation']['continuation_special_ids']
    prompt,span=image_inputs(model,tok,processor,dict(row,expanded_prompt_tokens=row['g0']))
    previous=row['e5e_validation']
    absolute=tensor_sha(torch.arange(row['g0']+128,device=prompt.device)[None])
    assert previous['absolute_position_ids_sha256']==absolute
    assert previous['prompt_image_embedding_sha256']==tensor_sha(prompt)
    meta=dict(case=chosen,gpu=os.environ['CUDA_VISIBLE_DEVICES'],gpu_name=torch.cuda.get_device_name(),
          torch=torch.__version__,cuda=torch.version.cuda,transformers=transformers_version,
          image_sha256=row['image_sha256'],embedding_sha256=tensor_sha(prompt),absolute_positions_sha256=absolute,
          state_sha256=row['before_sha256'],vision_span=span)
    with full_forward_isolation(model):
        result=SpanRunner(model,prompt,row,detector,special,t2m_special).run(meta)
    save(OUT/'complete.json',result)


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        if OUT.is_dir():
            save(OUT/'failed.json',dict(error=repr(exc),inference_counts=dict(COUNTS)))
        raise
