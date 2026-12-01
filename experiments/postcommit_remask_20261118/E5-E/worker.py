"""One sealed E5-E case, with native replay and fixed-K1 continuations."""
from contextlib import nullcontext
import inspect
import json
import os
from pathlib import Path
import time

import torch
from transformers import __version__ as transformers_version

from block_worker import image_inputs
from ebr_runtime import (BANNED, COUNTS, EOS, MASK, VIEW, Tokenizer, canonical_sha, digest,
                         event_map, load_pretrained_model, save, tensor_sha)
from repair_core_executed import full_forward_isolation

HERE=Path(__file__).resolve().parent
OUT=HERE/'run'


def state_inputs(model,prompt,ids):
    ts=torch.tensor([ids],device=prompt.device)
    return ts,torch.cat((prompt,model.model.embed_tokens(ts)),dim=1)


def continue_from(model,prompt,s,special,arm,start_kind,region_j=None):
    """Apply the E3/E4 quota and pre-EOS protection to immutable saved input."""
    prefix_forward=s['forward']-1 if start_kind=='before' else s['forward']
    ids=s[start_kind].copy()
    assert canonical_sha(ids)==s[start_kind+'_sha256']
    assert ids.index(EOS)==127 and ids.count(MASK)==4*(32-prefix_forward)
    if region_j is not None:
        assert region_j<127 and ids[region_j] not in special
        ids[region_j]=MASK
    initial=ids.copy()
    pinned={p:y for p,y in enumerate(initial) if y!=MASK}
    g0=s['g0']
    steps=32-prefix_forward
    cuda_rng=torch.cuda.get_rng_state()
    cpu_rng=torch.random.get_rng_state()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started=time.perf_counter()
    frames=[]
    with full_forward_isolation(model),torch.cuda.amp.autocast(enabled=True):
        input_tensor,x=state_inputs(model,prompt,ids)
        mask_embedding=model.model.embed_tokens(torch.tensor([MASK],device=prompt.device))
        quotas=model.get_num_transfer_tokens(input_tensor.eq(MASK),steps)[0].tolist()
        assert quotas==[4+int(region_j is not None)]+[4]*(steps-1)
        assert sum(quotas)==initial.count(MASK) and min(quotas)>0
        for t,quota in enumerate(quotas,prefix_forward+1):
            masked=torch.all(torch.abs(x-mask_embedding)<1e-5,dim=-1)
            assert torch.equal(masked[0,g0:],input_tensor[0].eq(MASK)) and not masked[0,g0+127:].any()
            h=model.model(inputs_embeds=x,output_hidden_states=False)[0]
            raw=model.lm_head(h).float()
            COUNTS[arm]+=1
            del h
            for token in BANNED:
                raw[:,:,token]=torch.where(masked,-torch.inf,raw[:,:,token])
            target_id=s['original_ids'][s['i']]
            target_logits=raw[0,g0+s['i']].double()
            native_p=torch.softmax(target_logits,-1)
            if region_j is not None:
                for token in sorted(special-set(BANNED)):
                    raw[:,:,token]=torch.where(masked,-torch.inf,raw[:,:,token])
            tokens=model.add_gumbel_noise(raw,temperature=0.).argmax(-1)
            prob=raw[0,g0:].double().softmax(-1)
            confidence=prob.gather(1,tokens[0,g0:,None]).squeeze(1)
            scores=torch.zeros_like(tokens[0],dtype=torch.float64)
            scores[g0:]=confidence
            scores[g0+127:]=-torch.inf
            scores.masked_fill_(~masked[0],-torch.inf)
            chosen=torch.topk(scores,k=quota).indices.sort().values
            positions=(chosen-g0).tolist()
            candidate=tokens[0,chosen].tolist()
            assert len(set(positions))==quota
            assert all(0<=p<127 and ids[p]==MASK for p in positions)
            before=ids.copy()
            for p,token in zip(positions,candidate,strict=True):
                assert token not in special,(t,p,token)
                ids[p]=token
            update=model.model.embed_tokens(tokens)
            x[0,chosen]=update[0,chosen]
            parts=dict(forward=t,before=before,after=ids.copy(),positions=positions,proposed=candidate,
                       confidence=scores[chosen].tolist(),quota=quota,masks_remaining=ids.count(MASK),
                       target_i_native_four_filter_p=float(native_p[target_id]),
                       target_i_sampling_p=float(prob[s['i'],target_id]),
                       target_i_predicted=int(tokens[0,g0+s['i']]),
                       remask_j_predicted=int(tokens[0,g0+region_j]) if region_j is not None else None,
                       remask_j_original_p=float(prob[region_j,s[start_kind][region_j]]) if region_j is not None else None)
            if t==prefix_forward+1 and region_j is None:
                parts['full_generation_argmax']=tokens[0,g0:].tolist()
            frames.append(parts)
            input_tensor=torch.tensor([ids],device=prompt.device)
            del raw,prob,update
    torch.cuda.synchronize()
    assert torch.equal(cuda_rng,torch.cuda.get_rng_state()) and torch.equal(cpu_rng,torch.random.get_rng_state())
    assert len(frames)==steps and prefix_forward+steps==32 and MASK not in ids
    assert ids.index(EOS)==127 and all(ids[p]==y for p,y in pinned.items())
    return dict(case=s['case'],arm=arm,source='new_gpu',timing=start_kind,j=region_j,
                initial_ids=initial,prefix_forward=prefix_forward,quota=quotas,
                remaining_nfe=steps,total_generation_nfe=32,final_ids=ids,trace=frames,
                latency_seconds=time.perf_counter()-started,valid=True,
                peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)


def recover_branch(s,start,j,archive):
    previous=archive['result']
    n=32-s['forward']+int(start=='before')
    assert previous['actual_remaining_forward']==n and previous['actual_total_trajectory_forward']==32
    assert previous['initial_ids_before_remask']==s[start] and previous['positions']==[j]
    assert previous['quota']==[5]+[4]*(n-1)
    return dict(case=s['case'],arm='archived',timing=start,j=j,source='reused_exact_archive',
                archive_path=archive['path'],archive_sha256=archive['sha256'],
                initial_ids=previous['initial_ids_after_remask'],prefix_forward=32-n,
                quota=previous['quota'],remaining_nfe=n,total_generation_nfe=32,
                final_ids=previous['raw_ids_after'],trace=previous['trace'],latency_seconds=previous['latency_seconds'],
                valid=previous['valid_completion'],peak_reserved_mib=previous['peak_reserved_MiB'])


def selector_after(tok,special,s,native):
    step=native['trace'][0]
    assert step['before']==s['before'] and step['after']==s['after']
    current=step['full_generation_argmax']
    i=s['i']
    future={p:current[p] for p,y in enumerate(step['before']) if y==MASK}
    events,_=event_map(tok,special,step['before'],step['after'],future,[i])
    copy=set()
    target_events=[]
    for event in events['D2']:
        if i in event['first']+event['second']:
            target_events.append(event)
            copy.update(event['second'] if i in event['first'] else event['first'])
    pos=sorted({x['j'] for x in s['candidates'] if x['j'] in copy and
                step['before'][x['j']] not in special and step['after'][x['j']] not in special},
               key=lambda j:(abs(j-i),j))
    return dict(target_events=target_events,other_copy_positions=sorted(copy),eligible=pos,picked=pos[0] if pos else None)


@torch.inference_mode()
def main():
    OUT.mkdir(exist_ok=True)
    plan=json.loads((HERE/'plan.json').read_bytes())
    assert json.loads((HERE/'seal.json').read_bytes())['plan_sha256']==digest(HERE/'plan.json')
    chosen=(HERE/'case.txt').read_text().strip()
    s=next(x for x in plan['states'] if x['case']==chosen)
    assert torch.cuda.device_count()==1
    torch.manual_seed(plan['policy']['seed'])
    os.environ['LLADA_CONF_GEN_ONLY']='1'
    tok,model,processor,_=load_pretrained_model(str(VIEW),None,'llava_llada',device_map='cuda:0',attn_implementation='sdpa')
    model.eval()
    assert next(model.parameters()).dtype==torch.float16 and model.model.config._attn_implementation=='sdpa'
    assert digest(VIEW/'tokenizer.json')==plan['tokenizer_sha256']
    assert tok.convert_tokens_to_ids('<|eot_id|>')==EOS
    for name,source in [('live_original_sampler_sha256',inspect.unwrap(model.generate_with_embeds)),
                        ('live_original_forward_sha256',type(model.model))]:
        assert digest(Path(inspect.getfile(source)))==plan['source_lock'][name]
    tokenizer=Tokenizer.from_file(str(VIEW/'tokenizer.json'))
    detector_special=set(plan['specials'])
    assert {i for i,t in tokenizer.get_added_tokens_decoder().items() if t.special}|{MASK,EOS,*BANNED}==detector_special
    # E3/E4 generation used the HF tokenizer's registered special IDs.
    # The repetition detector separately uses the backend serialization.
    special=set(tok.all_special_ids)|{MASK,EOS,*BANNED}
    prompt,span=image_inputs(model,tok,processor,dict(s,expanded_prompt_tokens=s['g0']))
    meta=dict(case=chosen,gpu_name=torch.cuda.get_device_name(),uuid=os.environ['CUDA_VISIBLE_DEVICES'],
        torch=torch.__version__,transformers=transformers_version,cuda=torch.version.cuda,
        image_sha256=s['image_sha256'],expanded_prompt_tokens=s['g0'],vision_span=span,vision_preparations=1,
        prompt_image_embedding_sha256=tensor_sha(prompt),
        absolute_position_ids_sha256=tensor_sha(torch.arange(s['g0']+128,device=prompt.device)[None]),
        before_sha256=s['before_sha256'],after_sha256=s['after_sha256'],
        prompt_input_ids_match_archive=True,rope_theta=getattr(model.model.config,'rope_theta',None),
        continuation_special_ids=sorted(special),detector_special_count=len(detector_special),
        only_continuation_special_ids=sorted(special-detector_special),only_detector_special_count=len(detector_special-special))
    save(OUT/'environment.json',meta)
    baseline=continue_from(model,prompt,s,special,'Native','before')
    replay=[]
    for actual,expected in zip(baseline['trace'],s['trace'],strict=True):
        equal=[k for k in ('forward','before','after','positions','proposed') if actual[k]!=expected[k]]
        d=max(abs(a-b) for a,b in zip(actual['confidence'],expected['confidence'],strict=True))
        replay.append(dict(forward=actual['forward'],mismatched_fields=equal,confidence_delta_max=d))
    passed=not any(r['mismatched_fields'] for r in replay) and baseline['final_ids']==s['original_ids']
    save(OUT/'native.json',baseline)
    save(OUT/'validation.json',dict(**meta,passed=passed,nfe=len(replay),replay=replay,
                                  native_timing_split=dict(before=s['forward']-1,after=s['forward'])))
    assert passed,'Native pre-state continuation did not reproduce archive IDs/commits'
    print('Native exact',chosen,len(replay),flush=True)
    for row in s['candidates']:
        p=row['j']
        archived=s['reuse']['before'].get(str(p))
        result=(recover_branch(s,'before',p,archived) if archived else
                continue_from(model,prompt,s,special,'offline_K1','before',p))
        save(OUT/(f'offline_{p}.json'),result)
        print('Offline',chosen,p,result['remaining_nfe'],flush=True)
    online=selector_after(tokenizer,detector_special,s,baseline)
    p=online['picked']
    if p is None:
        online.update(status='NOT_RUN',reason='No frozen committed other-copy position in live D2 event')
    elif s['after'].count(MASK)==0 or s['forward']>=32:
        online.update(status='NOT_RUN',reason='No remaining native Forward')
    else:
        n=32-s['forward']
        assert s['after'].count(MASK)==4*n and s['after'][p] not in special
        online.update(status='MEASURED',remaining_nfe=n,existing_masks=4*n,post_remask_masks=4*n+1,
                      prior_signal_cost=0,support_probe_cost=0,rerun_current_forward=False,
                      selection_source='first live native Forward, its actual post-commit state, and frozen j eligibility')
        archive=s['reuse']['after'].get(str(p))
        result=(recover_branch(s,'after',p,archive) if archive else continue_from(model,prompt,s,special,'online_K1','after',p))
        save(OUT/'online_selected.json',result)
        print('Online',chosen,p,result['source'],flush=True)
    save(OUT/'online_policy.json',online)
    save(OUT/'complete.json',dict(case=chosen,forwards=dict(COUNTS),actual_language_model_forwards=sum(COUNTS.values()),
              archived_support_probe_forwards=s['prior_probe_count'],offline_arms=len(s['candidates']),
              online_status=online['status']))


if __name__=='__main__':
    try:
        main()
    except Exception as e:
        if OUT.is_dir():save(OUT/'failed.json',dict(error=repr(e),forwards=dict(COUNTS)))
        raise
