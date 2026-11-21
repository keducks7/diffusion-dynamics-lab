"""Execute only the frozen single-token E2-A interventions under the P5-V forward path."""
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
    assert row['positions']==positions and row['selected_count']==len(positions)<=1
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
    assert sha(HERE/'repair_core_executed.py')==plan['archived_repair_core_sha256']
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
        visual=state['historical_vision']
        assert list(picture.size)==visual['geometry']
        assert expanded==state['expanded_prompt_tokens']==visual['expanded_prompt_tokens']
        meta=dict(case_id=state['case_id'],image=state['image'],image_sha256=state['image_sha256'],
            image_size=list(picture.size),image_preparations=1,expanded_prompt_tokens=expanded,
            vision_tokens=expanded-(input_ids.numel()-1),prompt=prompt,
            prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),input_ids=input_ids[0].tolist(),
            processor_class=type(processor).__name__,eos_position=state['eos_position'],
            input_state_matches_p2=True,attention_implementation=base.config._attn_implementation,
            rope_theta=getattr(base.config,'rope_theta',None))
        assert meta['vision_tokens']==visual['visual_tokens']
        torch.cuda.synchronize()
        meta['vision_seconds']=time.perf_counter()-t0
        meta['peak_allocated_MiB']=torch.cuda.max_memory_allocated()/2**20
        meta['peak_reserved_MiB']=torch.cuda.max_memory_reserved()/2**20
        write(OUT/'vision'/f"{state['case_id']}.json",meta)
        return embeds

    def branch(state, prompt, position, tag):
        raw=state['raw_ids']
        positions=[] if position is None else [position]
        if positions:
            assert position in state['token_mapping']['legal_positions']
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
            saved_state_trace_sha256=state['trace_sha256'],position=position,
            branch_id=tag,actual_forward=len(calls),forward_states=forward_states,
            native_forward_calls=calls,latency_seconds=time.perf_counter()-t0,
            peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
            peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20)
        return row

    states=plan['states']
    first,*remaining=plan['interventions']
    gate_id=first['state_id']
    prepared={}
    noedit={}
    def prepare(case_id):
        if case_id not in prepared:
            prepared[case_id]=prepare_state(states[case_id])
        if case_id not in noedit:
            control_path=OUT/'controls'/f'{case_id}.json'
            row=read(control_path) if control_path.exists() else branch(states[case_id],prepared[case_id],None,case_id)
            verify_branch(row,states[case_id]['raw_ids'],[],special)
            assert row['raw_ids_before']==row['raw_ids_after']
            if not control_path.exists():
                write(control_path,row)
            noedit[case_id]=row
        return prepared[case_id]

    def execute(item,stage):
        ident=item['intervention_id']
        case_id=item['state_id']
        path=OUT/'interventions'/f'{ident}.json'
        if path.exists():
            row=read(path)
            assert row['intervention_id']==ident
            verify_branch(row,states[case_id]['raw_ids'],[item['position']],special)
            return row
        prompt=prepare(case_id)
        row=branch(states[case_id],prompt,item['position'],ident)
        row.update(item, first_execution_phase=stage)
        write(path,row)
        print('E2A_POSITION',stage,ident,row['raw_ids_before'][item['position']],
              row['raw_ids_after'][item['position']],flush=True)
        return row

    gate_path=OUT/'e2a_native_validation.json'
    if not gate_path.exists():
        first_test=execute(first,'Gate1')
        prompt=prepared[gate_id]
        repeat_path=OUT/'gate1_repeated_branch.json'
        again=read(repeat_path) if repeat_path.exists() else branch(states[gate_id],prompt,first['position'],'gate1_repeat')
        for key in ('initial_remasked_ids','raw_ids_after','trace','native_forward_calls','forward_states',
                    'all_old_token_probabilities_before','all_old_token_probabilities_after'):
            assert first_test[key]==again[key], key
        if not repeat_path.exists():
            write(repeat_path,again)
        hist=states[gate_id]['historical_probe']
        new=noedit[gate_id]['all_old_token_probabilities_before']
        max_delta=max(abs(a-b) for a,b in zip(hist,new))
        assert max_delta<1e-5, f'Historical Real unmasked probe mismatch: max delta={max_delta}'
        validation=dict(passed=True,gate='Gate1',state_id=gate_id,position=first['position'],
            original_generation_calls=0,noedit_forward=4,gate_single_forward=4,repeated_single_forward=4,
            raw_before_equal_p2=True,noedit_ids_equal=True,repeated_outputs_steps_probabilities_equal=True,
            native_full_context_forward_observed=True,device_default_sequential_positions=True,
            attention_mask_default_native_no_supplied_mask=True,
            prompt_image_and_expanded_shape=read(OUT/'vision'/f'{gate_id}.json'),
            historical_real_probe_max_abs_delta=max_delta,historical_real_probe_tolerance=1e-5,
            exactly_one_legal_mask=True,no_new_special_or_unresolved_mask=True,eos_and_suffix_frozen=True,
            restored_original_native_KV=False)
        write(gate_path,validation)
        print('E2A_GATE1_PASSED',max_delta,flush=True)
    else:
        assert read(gate_path)['passed'] is True

    pilot_path=OUT/'gate2.json'
    if not pilot_path.exists():
        pilot=[remaining[0],next(r for r in remaining if r['state_id']!=gate_id)]
        for intervention in pilot:
            result=execute(intervention,'Gate2')
            observed=read(OUT/'interventions'/f"{intervention['intervention_id']}.json")
            assert result==observed
            assert result['all_old_token_probabilities_before']==noedit[result['state_id']]['all_old_token_probabilities_before']
        write(pilot_path,dict(passed=True,interventions=[r['intervention_id'] for r in pilot],
                              exact_disk_roundtrip=True,unmasked_probe_matches_state_control=True))
        print('E2A_GATE2_PASSED',flush=True)
    else:
        assert read(pilot_path)['passed'] is True

    for item in remaining:
        execute(item,'Gate3')
        # Candidate order is frozen. Release states once no later branch needs them.
        case_id=item['state_id']
        if not any(i['state_id']==case_id for i in remaining[remaining.index(item)+1:]):
            prepared.pop(case_id,None)

    interventions=list((OUT/'interventions').glob('*.json'))
    controls=list((OUT/'controls').glob('*.json'))
    vision=list((OUT/'vision').glob('*.json'))
    assert len(interventions)==len(plan['interventions'])
    assert len(controls)==len(vision)==len(states)
    write(OUT/'complete.json',dict(interventions=len(interventions),states=len(states),
        intervention_forward=sum(read(p)['actual_forward'] for p in interventions),
        control_forward=sum(read(p)['actual_forward'] for p in controls),
        repeat_gate_forward=read(OUT/'gate1_repeated_branch.json')['actual_forward'],
        vision_preparations=len(vision),wall_seconds=time.perf_counter()-started,
        peak_observed_allocated_MiB=max(read(p)['peak_allocated_MiB'] for p in [*interventions,*controls,*vision]),
        no_other_experiments=True))
    print('E2A_COMPLETE',flush=True)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    for name in ('controls','vision','interventions','branch_failures'):
        (OUT/name).mkdir(exist_ok=True)
    try:
        main()
    except Exception as exc:
        write(OUT/'failed.json',dict(error=repr(exc),traceback=traceback.format_exc()))
        raise
