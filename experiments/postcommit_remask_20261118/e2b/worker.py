"""Run frozen E2-B counterfactuals with the P5-V forward path and E2-A instrumentation."""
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
from prepare import read, write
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


def verify_branch(row, raw, positions, special):
    end = core.body_end(raw)
    assert row['extra_nfe']==row['full_forward_nfe']==4
    assert row['positions']==positions and row['selected_count']==len(positions) and len(positions) in (0,1,2,4)
    assert row['raw_ids_before']==raw
    assert row['initial_remasked_ids']==[core.MASK if i in positions else x for i,x in enumerate(raw)]
    final = row['raw_ids_after']
    assert len(final)==128 and core.MASK not in final
    assert core.body_end(final)==end and final[end:]==raw[end:]
    assert all(a==b for i,(a,b) in enumerate(zip(raw,final)) if i not in positions)
    assert all(raw[i] not in special and final[i] not in special for i in positions)
    assert row['eos_frozen'] and row['cache_bypassed'] and row['state_restoration_passed']
    assert [x['forward'] for x in row['trace']]==[2,3]
    state = row['initial_remasked_ids'].copy()
    for step in row['trace']:
        for edit in step['commits']:
            assert edit['position'] in positions and state[edit['position']]==core.MASK==edit['old']
            assert edit['new'] not in special
            state[edit['position']]=edit['new']
        assert state==step['ids']
    assert state==final
    expected=[core.commits_left(len(positions),2),len(positions)//2]
    assert [len(step['commits']) for step in row['trace']]==expected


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
    assert sha(HERE/'repair_core_executed.py')==plan['core_sha256']
    assert sha(VIEW/'config.json')==read(HERE/'weight_verification.json')['model_view_config_sha256']
    assert torch.cuda.device_count()==1
    seed(plan['model_seed'])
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

    def branch(state, prompt, positions, tag):
        raw=state['raw_ids']
        assert positions==sorted(set(positions))
        assert set(positions)<=set(state['legal'])
        assert len(positions) in (0,1,2,4)
        seed(plan['model_seed'])
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0=time.perf_counter()
        # Observation only. No extra model invocation is made by either hook.
        calls=[]
        forward_states=[]
        def inspect_call(_module, args, kwargs):
            embeds=kwargs['inputs_embeds']
            detail=dict(shape=list(embeds.shape),use_cache=kwargs.get('use_cache'),
                attention_mask=kwargs.get('attention_mask') is not None,
                position_ids=kwargs.get('position_ids') is not None,
                past_key_values=kwargs.get('past_key_values') is not None)
            calls.append(detail)
            assert detail['shape'][:2]==[1,int(prompt.shape[1])+128]
            assert detail['use_cache'] is False
            assert not (detail['attention_mask'] or detail['position_ids'] or detail['past_key_values'])
        evaluator=core.evaluator
        def observe(*args):
            forward,counter=evaluator(*args)
            def instrument(ids):
                logits=forward(ids)
                forward_states.append(dict(forward=counter['n'],input_ids=list(ids),
                    unfiltered_argmax_ids=logits.argmax(-1).tolist()))
                return logits
            return instrument,counter

        hook=base.register_forward_pre_hook(inspect_call,with_kwargs=True)
        core.evaluator=observe
        try:
            row=core.run_branch(model,prompt,raw,
                  'No Repair' if not positions else 'Repetition-aware Remask',
                  4,positions,tok,state['original_nfe'],selection_seed=plan['model_seed'])
        except Exception as exc:
            write(OUT/'branch_failures'/f'{tag}.json',dict(case_id=state['case_id'],positions=positions,
                  actual_forward=len(calls),native_forward_calls=calls,forward_states=forward_states,
                  error=repr(exc),traceback=traceback.format_exc()))
            raise
        finally:
            core.evaluator=evaluator
            hook.remove()
        torch.cuda.synchronize()
        assert len(calls)==len(forward_states)==4
        verify_branch(row,raw,positions,special)
        assert forward_states[0]['input_ids']==raw and forward_states[1]['input_ids']==row['initial_remasked_ids']
        assert forward_states[2]['input_ids']==row['trace'][0]['ids']
        assert forward_states[3]['input_ids']==row['raw_ids_after']
        row.update(case_id=state['case_id'],image_condition='Real Image',image=state['image'],
            saved_state_trace_sha256=state['trace_sha256'],mask_k=len(positions), reconstruction_forward=2,
            branch_id=tag,actual_forward=len(calls),forward_states=forward_states,
            native_forward_calls=calls,latency_seconds=time.perf_counter()-t0,
            peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
            peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20)
        return row

    states=plan['states']
    prepared={}
    for case_id,state in states.items():
        prompt=prepare_state(state)
        prepared[case_id]=prompt

    def measure(case_id,positions,ident,stage):
        past=OUT/'branches'/f'{ident}.json'
        state=states[case_id]
        if past.exists():
            result=read(past)
            assert result['positions']==positions and result['case_id']==case_id
            verify_branch(result,state['raw_ids'],positions,special)
            return result
        result=branch(state,prepared[case_id],positions,ident)
        result.update(phase=stage,outcome=assess(tok.backend_tokenizer,state,result))
        write(past,result)
        print('E2B_BRANCH',stage,ident,result['unchanged_selected_tokens'],
              result['outcome']['target_sentence_repeat_eliminated'],flush=True)
        return result

    # The first new single is the deterministic Gate1 replay and later counts once.
    legal_singles=[r for r in plan['singles'] if r['legal_T2M']]
    first=next(r for r in legal_singles if not r['e2a_reuse'])
    first_case=first['case_id']
    first_pos=[first['position']]
    control1=measure(first_case,[],f'{first_case}_control','Gate1')
    for key in ('all_old_token_probabilities_before','native_forward_calls','forward_states'):
        assert control1[key]==states[first_case]['source_probe'][key],key
    # Audit joint mask semantics against the unchanged scheduler before scoring joints.
    # Four-position live executions are gated separately.
    mask_schedule={}
    for k in (1,2,4):
        selected=states[first_case]['legal'][:k]
        masked=[i for i in range(128) if i in selected]
        restored=copy.deepcopy(states[first_case]['raw_ids'])
        assert all(restored[i] not in special for i in masked)
        trial=[core.MASK if i in masked else x for i,x in enumerate(restored)]
        assert [i for i,x in enumerate(trial) if x==core.MASK]==masked
        counts=[]
        for remaining in (2,1):
            count=core.commits_left(len(masked),remaining)
            counts.append(count)
            for p in masked[:count]:
                trial[p]=restored[p]
            masked=masked[count:]
        assert trial==restored and not masked
        mask_schedule[str(k)]=counts
    first_ident=f"{first_case}_k1_{first_pos[0]}"
    tested=measure(first_case,first_pos,first_ident,'Gate1')
    repeated=measure(first_case,first_pos,'gate1_repeat','Gate1_replay')
    for key in ('initial_remasked_ids','trace','raw_ids_after','forward_states',
                'native_forward_calls','all_old_token_probabilities_before','all_old_token_probabilities_after'):
        assert tested[key]==repeated[key],key
    control_case=next(i for i in states if i!=first_case)
    control2=measure(control_case,[],f'{control_case}_control','Gate2_control')
    for key in ('all_old_token_probabilities_before','native_forward_calls','forward_states'):
        assert control2[key]==states[control_case]['source_probe'][key],key
    write(OUT/'e2b_native_validation.json',dict(passed=True,case=first_case,
        repeated_position=first_pos[0],native_noedit_matches_e2a_for_both_states=True,
        exact_gate_replay=True,planned_math_mask_schedule=mask_schedule,
        probe_and_argmax_equal=True,joint_live_k2_validation='after single coverage',
        joint_live_k4_validation='conditional Gate4',native_cache_restored=False))
    print('E2B_GATE1_PASSED',flush=True)

    singles={case_id:{} for case_id in states}
    for single in legal_singles:
        case_id,pos=single['case_id'],single['position']
        if single['e2a_reuse']:
            result=plan['reused_single_branches'][single['e2a_reuse']]
            verify_branch(result,states[case_id]['raw_ids'],[pos],special)
            result.update(outcome=assess(tok.backend_tokenizer,states[case_id],result),phase='E2-A reuse')
        else:
            result=measure(case_id,[pos],f'{case_id}_k1_{pos}','Gate2')
        singles[case_id][pos]=result['outcome']['target_sentence_repeat_eliminated']
    assert all(set(singles[c])==set(states[c]['legal']) for c in states)
    write(OUT/'gate2.json',dict(passed=True,single_target_elimination=singles,reused=9,new=21))
    print('E2B_GATE2_PASSED',flush=True)

    pairs={case_id:{} for case_id in states}
    for arm in [r for r in plan['arms'] if r['k']==2]:
        case_id=arm['case_id']
        result=measure(case_id,arm['positions'],arm['arm_id'],'Gate3')
        pairs[case_id][arm['arm']]=result['outcome']['target_sentence_repeat_eliminated']
    write(OUT/'gate3.json',dict(passed=True,all_k2_branches_verified=True,pair_target_elimination=pairs))
    print('E2B_GATE3_PASSED',flush=True)

    gate4={}
    for case_id,values in pairs.items():
        resistant=all(v is False for v in singles[case_id].values())
        all_negative=all(v is False for v in values.values())
        related_beats=values['Related Pair'] is True and values['Matched Random'] is False and values['Anchor-matched Non-related'] is False
        if resistant and all_negative:
            reason='all_legal_singles_and_all_k2_leave_target_test_larger_perturbation'
        elif resistant and related_beats:
            reason='related_k2_beats_both_matched_controls_test_structure_at_larger_k'
        else:
            reason=None
        gate4[case_id]=dict(activated=reason is not None, reason=reason or 'pre_frozen_activation_rule_not_met')
    write(OUT/'gate4_decision.json',dict(rule=plan['gate4_rule'],states=gate4))
    for arm in [r for r in plan['arms'] if r['k']==4 and gate4[r['case_id']]['activated']]:
        measure(arm['case_id'],arm['positions'],arm['arm_id'],'Gate4')

    paths=list((OUT/'branches').glob('*.json'))
    rows=[read(p) for p in paths]
    k4=sum(len(row['positions'])==4 for row in rows)
    assert k4==sum(4*x['activated'] for x in gate4.values())
    assert len(rows)==21+8+k4+2+1
    write(OUT/'complete.json',dict(phase='E2-B done',preserved_singles_reused=9,
        new_singles=21,k2=8,k4=k4,
        new_total_forward=sum(row['actual_forward'] for row in rows),
        new_reconstruction_forward=sum(2 for row in rows if row['positions']),
        no_edit_forward=8,extra_gate_replay_forward=4,
        vision_preparations=len(prepared),wall_seconds=time.perf_counter()-started,
        peak_allocated_MiB=max(row['peak_allocated_MiB'] for row in rows),
        peak_reserved_MiB=max(row['peak_reserved_MiB'] for row in rows)))
    print('E2B_COMPLETE',flush=True)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    for name in ('vision','branches','branch_failures'):
        (OUT/name).mkdir(exist_ok=True)
    try:
        main()
    except Exception as exc:
        write(OUT/'failed.json',dict(error=repr(exc),traceback=traceback.format_exc()))
        raise
