"""Continue the archived Vanilla state with the original model and commit math."""
import copy
import hashlib
import inspect
import json
import os
from pathlib import Path
import platform
import socket
import sys
import time
import traceback

import repair_core_executed as core
from audit_trajectory import read, write
from judgment import assess

HERE = Path(__file__).resolve().parent
ROOT = Path('/root/likeda')
RUNTIME = ROOT/'runtime_20261108'
VIEW = RUNTIME/'lladav_runview/paper_model'
OUT = HERE/'run'
IMAGES = RUNTIME/'lladav_runtime_source/images100'
sys.path[:0] = [str(RUNTIME/p) for p in (
    'lladav_runview/runtime/train','lladav_runtime_source/eval','lladav_runtime_source/p2p3','p4')]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mask_statistics(torch, logits, positions, original_ids):
    rows = {}
    for idx in positions:
        values = logits[idx].double()
        log_p = torch.log_softmax(values, dim=0)
        prob = log_p.exp()
        top = torch.topk(prob, 2)
        old = original_ids[idx]
        finite = torch.isfinite(log_p)
        rows[str(idx)] = dict(
            p_old_masked=float(prob[old]),
            old_token_rank=1+int((values>values[old]).sum()),
            top1_token_id=int(top.indices[0]),
            top1_probability=float(top.values[0]),
            top2_probability=float(top.values[1]),
            top1_top2_margin=float(top.values[0]-top.values[1]),
            entropy=-float((prob[finite]*log_p[finite]).sum()),
            argmax_equals_old=int(top.indices[0])==old,
        )
    return rows


def main():
    import torch
    import transformers
    from PIL import Image
    from llava.model.builder import load_pretrained_model
    from llava.conversation import conv_templates
    from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
    from llava.mm_utils import process_images, tokenizer_image_token
    from common import seed

    plan=read(HERE/'input.json')
    lock=read(HERE/'source_lock.json')
    gate0=read(HERE/'gate0.json')
    reuse=read(HERE/'reuse.json')
    assert gate0['passed'] and sha(HERE/'gate0.json')==lock['gate0_sha256']
    assert sha(HERE/'input.json')==lock['frozen_input_sha256']
    assert sha(HERE/'reuse.json')==lock['reused_branches_sha256']
    assert sha(HERE/'repair_core_executed.py')==lock['core_sha256']
    old_env=gate0['old_environment']
    assert (torch.__version__,transformers.__version__,torch.version.cuda)==tuple(
        old_env[k] for k in ('torch','transformers','cuda'))
    assert sha(VIEW/'config.json')==read(HERE/'weight_verification.json')['model_view_config_sha256']
    assert torch.cuda.device_count()==1
    seed(plan['seed'])
    started=time.perf_counter()
    tok,model,processor,_=load_pretrained_model(str(VIEW),None,'llava_llada',
                             device_map='cuda:0',attn_implementation='sdpa')
    model.eval()
    torch.cuda.synchronize()
    load_seconds=time.perf_counter()-started
    device=next(model.parameters()).device
    assert device.type=='cuda'
    special=set(tok.all_special_ids)|set(core.BANNED)
    assert tok.convert_tokens_to_ids('<|eot_id|>')==core.EOS
    assert tok.pad_token_id is None or isinstance(tok.pad_token_id,int)
    base=model.model
    assert base.config._attn_implementation=='sdpa'
    assert not model.training
    gen_code=inspect.getfile(type(base))
    assert sha(Path(gen_code))==lock['live_original_forward_sha256']
    assert str(next(model.parameters()).dtype)==old_env['hidden_dtype']
    write(OUT/'environment.json',dict(host=socket.gethostname(),pid=os.getpid(),python=platform.python_version(),
        torch=torch.__version__,transformers=transformers.__version__,cuda=torch.version.cuda,
        gpu_uuid=os.environ['CUDA_VISIBLE_DEVICES'],gpu_name=torch.cuda.get_device_name(),
        model_view=str(VIEW),model_class=type(model).__name__,forward_type=type(base).__name__,
        forward_source=gen_code,forward_source_sha256=sha(Path(gen_code)),
        hidden_dtype=str(next(model.parameters()).dtype),core_sha256=sha(HERE/'repair_core_executed.py'),
        model_load_seconds=load_seconds,extra_gpu_original_generations=0))

    def prepare_state(state):
        t0=time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        raw=state['raw_ids']
        end=core.body_end(raw)
        assert len(raw)==128 and core.MASK not in raw and raw[:end]==state['effective_ids']
        assert state['eos_position']==(end if end<128 else None)
        text=tok.decode(raw[:end],skip_special_tokens=True)
        assert text==state['original_text']
        assert tok(text,add_special_tokens=False).input_ids==raw[:end]
        path=IMAGES/state['image']
        assert sha(path)==state['image_sha256']
        with Image.open(path) as loaded:
            picture=loaded.convert('RGB')
        conv=copy.deepcopy(conv_templates[state['conv_template']])
        conv.append_message(conv.roles[0],DEFAULT_IMAGE_TOKEN+'\n'+state['prompt'])
        conv.append_message(conv.roles[1],None)
        prompt=conv.get_prompt()
        input_ids=tokenizer_image_token(prompt,tok,IMAGE_TOKEN_INDEX,return_tensors='pt').unsqueeze(0).to(device)
        assert (input_ids==IMAGE_TOKEN_INDEX).sum().item()==1
        images=process_images([picture],processor,model.config)
        images=[item.to(dtype=torch.float16,device=device) for item in images]
        with torch.inference_mode():
            prepared=model.prepare_inputs_labels_for_multimodal(
                input_ids,None,None,None,None,images,['image'],image_sizes=[picture.size])
        embeds=prepared[4].detach()
        expanded=int(embeds.shape[1])
        visual=state['source_vision']
        assert list(picture.size)==visual['image_size']
        assert expanded==state['expanded_prompt_tokens']==visual['expanded_prompt_tokens']
        meta=dict(case_id=state['case_id'],image=state['image'],image_sha256=state['image_sha256'],
            image_size=list(picture.size),image_preparations=1,expanded_prompt_tokens=expanded,
            vision_tokens=expanded-(input_ids.numel()-1),prompt=prompt,
            prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),input_ids=input_ids[0].tolist(),
            processor_class=type(processor).__name__,eos_position=state['eos_position'],
            input_state_matches_p2=True,attention_implementation=base.config._attn_implementation,
            rope_theta=getattr(base.config,'rope_theta',None))
        source=state['source_vision']
        for key in ('prompt','prompt_sha256','input_ids','processor_class','expanded_prompt_tokens','vision_tokens',
                    'attention_implementation','rope_theta','image_sha256','image_size'):
            assert meta[key]==source[key],(state['case_id'],key)
        torch.cuda.synchronize()
        meta['vision_seconds']=time.perf_counter()-t0
        meta['peak_allocated_MiB']=torch.cuda.max_memory_allocated()/2**20
        meta['peak_reserved_MiB']=torch.cuda.max_memory_reserved()/2**20
        write(OUT/'vision'/f"{state['case_id']}.json",meta)
        return embeds

    native_generate=model.generate_with_embeds
    source=inspect.getfile(inspect.unwrap(native_generate))
    canonical=read(HERE/'source_lock.json')
    assert sha(Path(source))==canonical['live_original_sampler_sha256']
    write(OUT/'sampler.json',dict(source=source,source_sha256=sha(Path(source)),
        native_method=native_generate.__qualname__,steps=plan['steps'],temperature=0,block=128,
        softmax_dtype='float64',head_scope='full sequence',cfg_scale=0,
        reallocation='native get_num_transfer_tokens on remaining mask count and remaining budget',
        prompt_attention='native class, no explicit mask or position ids and no past keys/values input'))

    def continue_from(state,choice,prompt,positions,tag,probe_only=False):
        """Never read future archive IDs while constructing a branch."""
        step=choice['step_index']
        remaining=choice['remaining']
        t=state['trace'][step-1]['after'].copy()
        t_sha=hashlib.sha256(json.dumps(t,separators=(',',':')).encode()).hexdigest()
        assert t_sha==choice['state_sha256']
        assert step+remaining==plan['steps']
        eos=t.index(core.EOS)
        assert eos==127 and all(0<=p<eos and t[p] not in special for p in positions)
        raw=t.copy()
        for p in positions:t[p]=core.MASK
        initial=t.copy()
        frozen={i:tid for i,tid in enumerate(raw) if i not in positions and tid!=core.MASK}
        g0=prompt.shape[1]
        trace=[]
        masked_probe=None
        probs_at_recommit={}
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        seed(plan['seed'])
        torch_state=torch.get_rng_state()
        cuda_state=torch.cuda.get_rng_state()
        with core.full_forward_isolation(model),torch.inference_mode(),torch.cuda.amp.autocast(enabled=True):
            tokens=torch.tensor([t],dtype=torch.long,device=device)
            mask_emb=model.model.embed_tokens(torch.tensor([core.MASK],device=device))
            embeds=torch.cat((prompt,model.model.embed_tokens(tokens)),dim=1)
            quota=model.get_num_transfer_tokens(tokens.eq(core.MASK),remaining)[0].tolist()
            assert len(quota)==remaining and sum(quota)==t.count(core.MASK) and min(quota)>0
            for n,quota_now in enumerate(quota,1):
                masked=torch.all(torch.abs(embeds-mask_emb)<1e-5,dim=2)
                assert torch.equal(masked[0,g0:],tokens[0].eq(core.MASK))
                hidden=model.model(inputs_embeds=embeds,output_hidden_states=False)[0]
                logits=model.lm_head(hidden).float()
                del hidden
                if positions and n==1:
                    masked_probe = {'raw_model':mask_statistics(torch,logits[0,g0:],positions,raw)}
                for forbidden in (126081,126080,126346,126347):
                    logits[:,:,forbidden]=torch.where(masked,-float('inf'),logits[:,:,forbidden])
                if positions:
                    # Preserve the original EOS and forbid creating an earlier stop.
                    # Never renormalize the corresponding Native control.
                    for forbidden in special:
                        if forbidden not in (126081,126080,126346,126347):
                            logits[:,:,forbidden]=torch.where(masked,-float('inf'),logits[:,:,forbidden])
                if masked_probe is not None and n==1:
                    masked_probe['sampler_constrained'] = mask_statistics(torch,logits[0,g0:],positions,raw)
                prediction=torch.argmax(model.add_gumbel_noise(logits,temperature=0),dim=-1)
                p=torch.softmax(logits[:,g0:].to(torch.float64),dim=-1)
                chosen_score=torch.gather(p,dim=-1,index=prediction[:,g0:].unsqueeze(-1)).squeeze(-1)
                compact=torch.zeros(prediction.shape,dtype=torch.float64,device=device)
                compact[:,g0:]=chosen_score
                compact[:,g0+eos:]=-torch.inf
                confidence=torch.where(masked,compact,-torch.inf)
                indices=torch.topk(confidence[0],k=quota_now).indices
                active=sorted(int(i)-g0 for i in indices.tolist())
                assert len(active)==quota_now and not any(i<0 or i>=eos or t[i]!=core.MASK for i in active)
                proposals=[int(prediction[0,g0+i]) for i in active]
                prior=t.copy()
                for idx,new in zip(active,proposals,strict=True):
                    assert new not in special and new!=core.MASK
                    t[idx]=new
                editable_predictions=[]
                for idx in positions:
                    entry=dict(position=idx,old_id=raw[idx],top1=int(prediction[0,g0+idx]),
                               old_id_probability=float(p[0,idx,raw[idx]]),committed=idx in active)
                    editable_predictions.append(entry)
                    if idx in active:probs_at_recommit[str(idx)]=entry
                scores=[float(confidence[0,g0+i]) for i in active]
                all_predictions=prediction[0,g0:].tolist()
                del logits,p,confidence,compact,chosen_score
                x0_embeds=model.model.embed_tokens(prediction)
                embeds[0,indices]=x0_embeds[0,indices]
                del x0_embeds,prediction
                tokens=torch.tensor([t],dtype=torch.long,device=device)
                trace.append(dict(forward=step+n,before=prior,after=t.copy(),positions=active,proposed=proposals,
                    confidence=scores,quota=quota_now,masks_remaining=t.count(core.MASK),
                    full_generation_argmax=all_predictions,editable_predictions=editable_predictions))
                if probe_only:
                    break
        assert torch.equal(torch.get_rng_state(),torch_state) and torch.equal(torch.cuda.get_rng_state(),cuda_state)
        torch.cuda.synchronize()
        if probe_only:
            assert len(trace)==1 and masked_probe is not None
            return dict(initial_ids_after_remask=initial,masked_probe=masked_probe,
                       first_frame=trace[0],latency_seconds=time.perf_counter()-start,
                       peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
                       peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,
                       extra_probe_forward=1)
        assert len(trace)==remaining and core.MASK not in t and t.index(core.EOS)==eos
        assert all(t[i]==v for i,v in frozen.items())
        text=tok.decode(t[:eos],skip_special_tokens=True)
        row=dict(case_id=state['case_id'],timing='T1',step=step,branch=tag,
            positions=positions,initial_ids_before_remask=raw,initial_ids_after_remask=initial,
            remasked_original_ids=[raw[p] for p in positions],
            remasked_final_ids=[t[p] for p in positions],
            original_token_restored_count=sum(raw[p]==t[p] for p in positions),
            masked_probe=masked_probe,
            remasked_site_recommit=probs_at_recommit,
            raw_ids_after=t,initial_masks=initial.count(core.MASK),quota=quota,
            native_context_budget=plan['steps'],actual_remaining_forward=len(trace),
            actual_total_trajectory_forward=step+len(trace),extra_forward=0,
            valid_completion=True,visual_quality='pending_review',
            eos_position=eos,latency_seconds=time.perf_counter()-start,
            peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
            peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,trace=trace)
        row.update(assess(tok.backend_tokenizer,state,dict(raw_ids_after=t,metrics_after={'text':text})),
            final_text=text,final_body_token_count=eos,final_ids_equal_historical=t==state['raw_ids'])
        return row

    def replay_check(state,choice,row):
        native=state['trace'][choice['step_index']:]
        assert row['actual_remaining_forward']==choice['remaining']
        desc=[]
        max_error=0.0
        for now,old in zip(row['trace'],native,strict=True):
            mismatch=[k for k in ('forward','before','after','positions','proposed') if now[k]!=old[k]]
            errors=[abs(x-y) for x,y in zip(now['confidence'],old['confidence'],strict=True)]
            max_error=max(max_error,*errors)
            desc.append(dict(forward=now['forward'],match=not mismatch,mismatch=mismatch,
                max_commit_confidence_abs_delta=max(errors)))
        matching=row['raw_ids_after']==state['raw_ids'] and all(x['match'] for x in desc)
        return dict(case_id=state['case_id'],step_index=choice['step_index'],passed=matching,
                    exact_final_ids=row['raw_ids_after']==state['raw_ids'],
                    exact_all_commit_positions_tokens_and_states=all(x['match'] for x in desc),
                    max_commit_confidence_abs_delta=max_error,per_step=desc)

    replay={}
    prompts={}
    states=plan['states']
    for case,state in states.items():
        choice=plan['candidates'][case]
        prompts[case]=prepare_state(state)
        baseline=continue_from(state,choice,prompts[case],[],'A0')
        write(OUT/'branches'/f'{case}_A0.json',baseline)
        replay[case]=replay_check(state,choice,baseline)
        write(OUT/'native_replay.json',dict(rows=replay))
        print('E4_NATIVE',case,replay[case]['passed'],flush=True)
    assert all(row['passed'] for row in replay.values()), replay

    finished = []
    reuse_checks = {}
    extra_probes = 0
    live_continuation = 0
    for case,state in states.items():
        choice=plan['candidates'][case]
        for arm,positions in choice['positions_by_arm'].items():
            key=f'{case}_{arm}'
            if key in reuse:
                old=reuse[key]
                probe=continue_from(state,choice,prompts[case],positions,arm,probe_only=True)
                extra_probes+=probe['extra_probe_forward']
                first=probe['first_frame']
                old_first=old['trace'][0]
                exact_keys=('forward','before','after','positions','proposed','quota','masks_remaining','full_generation_argmax')
                frame_match=all(first[k]==old_first[k] for k in exact_keys)
                sampler=probe['masked_probe']['sampler_constrained']
                max_delta=max(abs(sampler[str(p['position'])]['p_old_masked']-p['old_id_probability'])
                              for p in old_first['editable_predictions'])
                check=dict(passed=frame_match and max_delta<=1e-6,
                           exact_first_frame=frame_match,max_old_id_probability_abs_delta=max_delta,
                           archived_source=gate0['reuse'][case][arm])
                reuse_checks[key]=check
                write(OUT/'reuse_checks.json',reuse_checks)
                write(OUT/'probes'/f'{key}.json',probe)
                assert check['passed'],(key,check)
                result=dict(old,masked_probe=probe['masked_probe'],source='archived_E3',e4_arm=arm,
                            probe_only_cost={k:probe[k] for k in ('latency_seconds','peak_allocated_MiB',
                                                                  'peak_reserved_MiB','extra_probe_forward')})
            else:
                result=continue_from(state,choice,prompts[case],positions,arm)
                result.update(source='fresh_E4',e4_arm=arm,probe_only_cost=None)
                live_continuation+=result['actual_remaining_forward']
            write(OUT/'branches'/f'{key}.json',result)
            finished.append(key)
            print('E4_T2M',key,result['source'],result['original_token_restored_count'],
                  result['target_sentence_repeat_eliminated'],flush=True)
    native_count=sum(plan['candidates'][case]['remaining'] for case in states)
    assert len(finished)==8 and len(reuse_checks)==extra_probes==4
    write(OUT/'complete.json',dict(branches=finished,native_validation_forward=native_count,
        fresh_intervention_forward=live_continuation,probe_only_forward=extra_probes,
        actual_new_text_forward=native_count+live_continuation+extra_probes,vision_preparations=len(states),
        reused_continuations=len(reuse_checks),generation_requests_rerun_from_all_mask=0,
        wall_seconds=time.perf_counter()-started))
    print('E4_COMPLETE',flush=True)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    for name in ('vision','branches','probes'):
        (OUT/name).mkdir(exist_ok=True)
    try:
        main()
    except Exception as exc:
        write(OUT/'failed.json',dict(error=repr(exc),traceback=traceback.format_exc()))
        raise
