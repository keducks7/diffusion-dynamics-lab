"""Recompute archived native inputs independently, with optional pass-through capture."""
from contextlib import nullcontext
import copy
import gzip
import inspect
import json
import os
from pathlib import Path
import sys
import time
import traceback

import repair_core_executed as core
from audit_trajectory import read,write,sha
from attention import capture

HERE=Path(__file__).resolve().parent
OUT=HERE/'run'
ROOT=Path('/root/likeda')
RUNTIME=ROOT/'runtime_20261108'
VIEW=RUNTIME/'lladav_runview/paper_model'
sys.path[:0]=[str(RUNTIME/p) for p in ('lladav_runview/runtime/train','lladav_runtime_source/eval',
    'lladav_runtime_source/p2p3','p4')]


def main():
    import torch
    import transformers
    from PIL import Image
    from llava.model.builder import load_pretrained_model
    from llava.conversation import conv_templates
    from llava.constants import DEFAULT_IMAGE_TOKEN,IMAGE_TOKEN_INDEX
    from llava.mm_utils import process_images,tokenizer_image_token
    from common import seed

    plan=read(HERE/'input.json')
    assert sha((HERE/'input.json').read_bytes())==read(HERE/'sealed.json')['input_sha256']
    assert plan['steps']==32 and plan['L']==plan['B']==128 and plan['temperature']==0
    old=plan['expected_environment']
    assert (torch.__version__,transformers.__version__,torch.version.cuda)==tuple(
        old[k] for k in ('torch','transformers','cuda'))
    assert torch.cuda.device_count()==1
    assert sha((HERE/'repair_core_executed.py').read_bytes())==plan['source_lock']['core_sha256']
    assert sha((VIEW/'config.json').read_bytes())==read(HERE/'weight_verification.json')['model_view_config_sha256']
    seed(plan['seed'])
    started=time.perf_counter()
    tok,model,processor,_=load_pretrained_model(str(VIEW),None,'llava_llada',
                             device_map='cuda:0',attn_implementation='sdpa')
    model.eval()
    base=model.model
    native=Path(inspect.getfile(inspect.unwrap(model.generate_with_embeds)))
    forward_source=Path(inspect.getfile(type(base)))
    assert sha(native.read_bytes())==plan['source_lock']['live_original_sampler_sha256']
    assert sha(forward_source.read_bytes())==plan['source_lock']['live_original_forward_sha256']
    device=next(model.parameters()).device
    assert str(next(model.parameters()).dtype)==old['hidden_dtype']
    attentions=[layer.self_attn for layer in base.layers]
    assert len(attentions)==32 and all(type(a).__name__=='LLaDASdpaAttention' for a in attentions)
    special=set(tok.all_special_ids)|set(core.BANNED)
    assert tk_eos(tok)==core.EOS and base.config._attn_implementation=='sdpa'

    def prepare(state):
        image_path=RUNTIME/'lladav_runtime_source/images100'/state['image']
        assert sha(image_path.read_bytes())==state['image_sha256']
        with Image.open(image_path) as input_image:
            img=input_image.convert('RGB')
        conv=copy.deepcopy(conv_templates[state['conv_template']])
        conv.tokenizer=tok
        conv.append_message(conv.roles[0],DEFAULT_IMAGE_TOKEN+'\n'+state['prompt'])
        conv.append_message(conv.roles[1],None)
        prompt=conv.get_prompt()
        ids=tokenizer_image_token(prompt,tok,IMAGE_TOKEN_INDEX,return_tensors='pt').unsqueeze(0).to(device)
        (vision_at,)=torch.where(ids[0]==IMAGE_TOKEN_INDEX)[0].tolist()
        images=[p.to(dtype=torch.float16,device=device) for p in process_images([img],processor,model.config)]
        with torch.inference_mode():
            embed=model.prepare_inputs_labels_for_multimodal(ids,None,None,None,None,images,['image'],image_sizes=[img.size])[4].detach()
        g0=embed.shape[1]
        assert g0==state['expanded_prompt_tokens']
        image_n=g0-ids.numel()+1
        recorded=dict(case=state['case_id'],image=state['image'],expanded_prompt_tokens=g0,
             image_size=list(img.size),vision_start=vision_at,vision_tokens=image_n,
             vision_end_exclusive=vision_at+image_n,prompt=prompt,input_ids=ids[0].tolist(),
             prompt_sha256=sha(prompt.encode()),processor_class=type(processor).__name__,
             attention_implementation=base.config._attn_implementation,
             rope_theta=getattr(base.config,'rope_theta',None),layers=len(attentions),
             q_heads=attentions[0].num_heads,kv_heads=attentions[0].num_key_value_heads,
             head_dimension=attentions[0].head_dim,prompt_special_ids=sorted(special))
        if 'source_vision' in state:
            for k in ('prompt','input_ids','image_size','vision_tokens','processor_class','rope_theta','prompt_sha256'):
                assert state['source_vision'][k]==recorded[k],(state['case_id'],k)
        # Verify actual embedding placement, not just the arithmetic insertion length.
        for seq_part,ids_part in [(embed[0,:vision_at],ids[0,:vision_at]),
              (embed[0,vision_at+image_n:],ids[0,vision_at+1:])]:
            with torch.inference_mode():
                assert torch.equal(seq_part,base.embed_tokens(ids_part))
        decoded=tok.decode(state['effective_ids'],skip_special_tokens=True)
        assert decoded==state['original_text']
        write(OUT/'geometry'/f"{state['case_id']}.json",recorded)
        return embed,recorded

    calls=0
    diagnostic=[]
    errors=[]
    gate=[]
    active_attention=True
    prepared={case:prepare(state) for case,state in plan['states'].items()}
    torch.cuda.reset_peak_memory_stats()

    def invoke(state,frame,prompt,geometry,with_attention):
        nonlocal calls
        before=frame['before']
        calls+=1
        g0=geometry['expanded_prompt_tokens']
        entries=state['attention'].get(str(frame['forward']),[])
        hook=capture(torch,state['case_id'],frame['forward'],frame,entries,plan['layers'],
                     geometry,diagnostic,errors) if with_attention else nullcontext()
        torch.cuda.synchronize()
        t0=time.perf_counter()
        with core.full_forward_isolation(model),torch.inference_mode(),torch.cuda.amp.autocast(enabled=True):
            ids=torch.tensor([before],dtype=torch.long,device=device)
            emb=torch.cat((prompt,base.embed_tokens(ids)),dim=1)
            mask_emb=base.embed_tokens(torch.tensor([core.MASK],device=device))
            mask=torch.all(torch.abs(emb-mask_emb)<1e-5,dim=-1)
            assert torch.equal(mask[0,g0:],ids[0].eq(core.MASK))
            with hook:
                hidden=base(inputs_embeds=emb,output_hidden_states=False)[0]
            logits=model.lm_head(hidden).float()
            del hidden
            raw=logits[0,g0:].clone()
            for tid in (126081,126080,126346,126347):
                logits[:,:,tid]=torch.where(mask,-float('inf'),logits[:,:,tid])
            predicted=torch.argmax(model.add_gumbel_noise(logits,temperature=0),dim=-1)
            probs=torch.softmax(logits[:,g0:].double(),dim=-1)
            scores=probs.gather(-1,predicted[:,g0:].unsqueeze(-1)).squeeze(-1)
            ranked=torch.zeros(predicted.shape,dtype=torch.float64,device=device)
            ranked[:,g0:]=scores
            ranked=torch.where(mask,ranked,-torch.inf)
            assert len(frame['positions'])==4
            indices=sorted(int(i)-g0 for i in torch.topk(ranked[0],k=4).indices.tolist())
            props=[int(predicted[0,g0+i]) for i in indices]
            actual=before.copy()
            for p,tid in zip(indices,props,strict=True):
                assert 0<=p<128 and before[p]==core.MASK
                actual[p]=tid
            row=dict(step=frame['forward'],predicted_ids=predicted[0,g0:].tolist(),
                confidence=scores[0].tolist(),planned_commit_positions=indices,planned_commit_ids=props,
                archived_commit_positions=frame['positions'],archived_commit_ids=frame['proposed'],
                exact_archive_match=indices==frame['positions'] and props==frame['proposed'] and actual==frame['after'],
                post_ids=actual,commit_confidence_max_delta=max(
                    abs(float(scores[0,p])-stored) for p,stored in
                    zip(frame['positions'],frame['confidence'],strict=True)))
        torch.cuda.synchronize()
        row['seconds']=time.perf_counter()-t0
        return raw.cpu(),row

    for case,steps in plan['gate_steps'].items():
        state=plan['states'][case]
        prompt,geometry=prepared[case]
        for t in steps:
            frame=state['trace'][t-1]
            size=len(errors)
            l1,a=invoke(state,frame,prompt,geometry,False)
            l2,b=invoke(state,frame,prompt,geometry,True)
            match=(torch.equal(l1,l2) and a['predicted_ids']==b['predicted_ids'] and
                   a['planned_commit_positions']==b['planned_commit_positions'] and
                   a['planned_commit_ids']==b['planned_commit_ids'] and a['exact_archive_match'] and
                   b['exact_archive_match'] and len(errors)==size)
            gate.append(dict(case=case,step=t,passed=match,exact_logits=torch.equal(l1,l2),
               max_abs_logits=float((l1-l2).abs().max()),exact_top1=a['predicted_ids']==b['predicted_ids'],
               exact_commit=a['planned_commit_positions']==b['planned_commit_positions'] and
                            a['planned_commit_ids']==b['planned_commit_ids'],
               native_archive_exact=a['exact_archive_match'],observed_archive_exact=b['exact_archive_match']))
            if not match:
                active_attention=False
    # Gate rows are excluded from formal attention aggregates.
    diagnostic.clear()
    write(OUT/'gate.json',dict(passed=active_attention,rows=gate,diagnostic_errors=errors))
    all_native={}
    for case,state in plan['states'].items():
        prompt,geometry=prepared[case]
        result=[]
        for frame in state['trace']:
            use_hook=active_attention and str(frame['forward']) in state['attention']
            before_errors=len(errors)
            _,row=invoke(state,frame,prompt,geometry,use_hook)
            if use_hook and (not row['exact_archive_match'] or len(errors)>before_errors):
                active_attention=False
                _,row=invoke(state,frame,prompt,geometry,False)
            result.append(row)
        valid=all(r['exact_archive_match'] for r in result) and result[-1]['post_ids']==state['raw_ids']
        all_native[case]=dict(native_replay_valid=valid,nfe=len(result),final_ids_exact=result[-1]['post_ids']==state['raw_ids'])
        if not valid and case in plan['attention_steps']:
            active_attention=False
        write(OUT/'probabilities'/f'{case}.json',dict(case=case,**all_native[case],steps=result))
        print(case,all_native[case],flush=True)
    if active_attention:
        with gzip.open(OUT/'attention_rows.jsonl.gz','wt') as f:
            for row in diagnostic:
                f.write(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n')
    write(OUT/'complete.json',dict(attention_valid=active_attention,attention_rows=len(diagnostic) if active_attention else 0,
        discarded_observer_rows=0 if active_attention else len(diagnostic),original_requests_regenerated=0,
        diagnostic_errors=errors,gate_forwards=2*len(gate),text_forwards=calls,vision_preparations=len(prepared),
        case_native_audit=all_native,torch=torch.__version__,transformers=transformers.__version__,
        gpu=torch.cuda.get_device_name(),gpu_uuid=os.environ['CUDA_VISIBLE_DEVICES'],
        elapsed_seconds=time.perf_counter()-started,peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20))


def tk_eos(tok):
    return tok.convert_tokens_to_ids('<|eot_id|>')


if __name__=='__main__':
    for name in ('geometry','probabilities'):
        (OUT/name).mkdir(parents=True,exist_ok=True)
    try:
        main()
    except Exception as exc:
        write(OUT/'failed.json',dict(error=repr(exc),traceback=traceback.format_exc()))
        raise
