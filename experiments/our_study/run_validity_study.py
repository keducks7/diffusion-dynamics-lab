"""Separate native length and prompt-format controls; frozen historical runs stay intact."""
import argparse
import inspect
import json
from pathlib import Path
import time

ROOT=Path(__file__).resolve().parents[2]


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--phase',choices=['mini','moe'],required=True);ap.add_argument('--out',required=True);args=ap.parse_args()
    from experiments.our_study.run_controls22938 import sha,save,reads,mask_rename,observe_forward
    from experiments.our_study.p1.runtime import gpu_guard
    from experiments.our_study.metrics import token_policy
    from experiments.our_study.text_repetition.run import seed_all,ForwardObserver
    from experiments.our_study.text_repetition.metrics import measure
    from experiments.our_study.validity_audit import output_checks
    c=json.loads((ROOT/args.config).read_text());phase=args.phase
    import os
    allowed={0:'GPU-fdf44837-ff91-0b52-3764-9ec03df03503',1:'GPU-b9e1e796-9b01-96e4-ec11-9018c28e9420'}
    assert c['gpu_uuid']==allowed[c['gpu_index']] and os.environ.get('CUDA_VISIBLE_DEVICES')==c['gpu_uuid']
    assert c['seed']==0 and c['mini_lengths']==[256,512] and c['moe_profiles']==['official_system','no_system']
    sp=ROOT/c[f'{phase}_samples'];assert sha(sp)==c[f'{phase}_samples_sha256'];samples=reads(sp)
    assert len(samples)==(64 if phase=='mini' else 32)
    gpu_guard(c);out=ROOT/args.out;out.mkdir(parents=True,exist_ok=False)
    cp=Path(c[f'{phase}_checkpoint'])
    conditions=[{'name':f'L{n}','length':n,'profile':'native'} for n in c['mini_lengths']] if phase=='mini' else [{'name':p,'length':128,'profile':p} for p in c['moe_profiles']]
    meta={'status':'loading','phase':phase,'config':c,'config_sha256':sha(ROOT/args.config),'runner_sha256':sha(Path(__file__)),
          'rows_completed':0,'conditions':{},'checkpoint_files':{p.name:sha(p) for p in cp.iterdir() if p.suffix in ['.py','.json']},
          'checkpoint_shards':{p.name:{'bytes':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns} for p in cp.glob('*.safetensors')},
          'gate_policy':'Mini: >=2 structurally readable non-refusal; MoE refusal diagnosis: >=2 structurally readable, refusals retained.',
          'verification_scope':'Direct unchanged native generator vs thin observer; not independent implementation.'}
    save(out/'run_meta.json',meta);observer=None
    try:
        import torch,transformers
        meta.update(torch=torch.__version__,transformers=transformers.__version__)
        if phase=='mini':
            from transformers import AutoConfig,AutoTokenizer,AutoModelForCausalLM
            from transformers.dynamic_module_utils import get_class_from_dynamic_module
            conf=AutoConfig.from_pretrained(cp,trust_remote_code=True,local_files_only=True)
            cls=get_class_from_dynamic_module(conf.auto_map['AutoModelForCausalLM'],str(cp),local_files_only=True);meta['keyword_adapter']=mask_rename(cls)
            tok=AutoTokenizer.from_pretrained(cp,trust_remote_code=True,local_files_only=True)
            model=AutoModelForCausalLM.from_pretrained(cp,trust_remote_code=True,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='eager',device_map={'':'cuda:0'}).eval()
            model.config.use_cache=False;original,observed,trace=observe_forward(model)
        else:
            from text_models.llada_moe import LLaDAMoEAdapter
            from experiments.our_study.text_repetition.protocol import adapter_config
            study=json.loads((ROOT/'configs/our_study/text_repetition/llada_moe_server22648_block32.json').read_text());study['input']['path']=c['moe_samples']
            g=dict(gen_length=128,block_length=32,steps=128,seed=0,temperature=0.,cfg_scale=0.,remasking='low_confidence')
            adapter=LLaDAMoEAdapter(adapter_config(study,g)).load();model=adapter.model;tok=adapter.tokenizer;canonical=adapter.messages;observer=ForwardObserver(model)
        policy=token_policy(tok);meta.update(status='running',metric_policy=policy);save(out/'run_meta.json',meta)
        verification=reads(ROOT/'configs/our_study/text_repetition/ordinary_prompts.jsonl')[:3]
        with (out/'outputs.jsonl').open('x') as stream:
            def generate(sample,cond,route,stage):
                gpu_guard(c,allow_own_process=True);seed_all(0);start=time.monotonic();length=cond['length']
                if phase=='mini':
                    messages=[{'role':'user','content':sample['prompt']}]
                    rendered=tok.apply_chat_template(messages,add_generation_prompt=True,tokenize=False)
                    enc=tok.apply_chat_template(messages,add_generation_prompt=True,tokenize=True,return_tensors='pt');ids=(enc['input_ids'] if hasattr(enc,'keys') else enc).to(model.device)
                    assert ids.shape[1]+length <= getattr(model.config,'max_position_embeddings',32768)
                    params=dict(gen_length=length,block_length=32,temperature=0.,threshold=.95,editing_threshold=.5,max_post_steps=16)
                    model.forward=original if route=='reference' else observed;trace.clear()
                    with torch.no_grad():raw=model.generate(inputs=ids,eos_early_stop=True,**params)[0].tolist()
                    nfe=None if route=='reference' else len(trace);forward=list(trace);model.forward=observed;mask=156895
                else:
                    adapter.messages=canonical if cond['profile']=='official_system' else lambda text:[{'role':'user','content':text}]
                    rendered=tok.apply_chat_template(adapter.messages(sample['prompt']),add_generation_prompt=True,tokenize=False)
                    ids=tok(rendered,add_special_tokens=False,return_tensors='pt')['input_ids'].to(model.device);observer.reset()
                    params={k:v for k,v in g.items() if k!='seed'}
                    if route=='reference':
                        with torch.no_grad():raw=adapter.generate_official(model,ids,mask_id=adapter.mask_id,**params)[0,ids.shape[1]:].tolist()
                    else:raw=adapter.generate(sample['prompt'])['raw_ids']
                    nfe=len(observer.trace);forward=list(observer.trace);mask=adapter.mask_id;assert nfe==128
                torch.cuda.synchronize();score=measure(raw,tok,policy,mask,length)
                refusal=any(s in score['text'].lower() for s in ["can't assist with that request","cannot assist with that request","can't help with that request","cannot help with that request"])
                row=dict(score,id=sample['id'],prompt=sample['prompt'],task=sample.get('task','story' if phase=='moe' else 'verification'),
                         model='llada21' if phase=='mini' else 'llada_moe',condition=cond['name'],phase=stage,route=route,generation=params,
                         prompt_profile=cond['profile'],rendered_prompt=rendered,prompt_token_ids=ids[0].tolist(),seed=0,actual_forwards=nfe,
                         forward_trace=forward,refusal_heuristic=refusal,status='complete',seconds=time.monotonic()-start)
                row['validity']=output_checks(row,length)
                stream.write(json.dumps(row,ensure_ascii=False)+'\n');stream.flush();meta['rows_completed']+=1;save(out/'run_meta.json',meta)
                print(json.dumps({k:row[k] for k in ['id','condition','phase','actual_forwards','effective_token_length','refusal_heuristic']}),flush=True);return row
            for cond in conditions:
                state={'status':'verifying','checks':[],'observation_rows':0};meta['conditions'][cond['name']]=state;readable=0
                for i,p in enumerate(verification):
                    ref=generate(p,cond,'reference','verify');obs=generate(p,cond,'adapter','verify')
                    assert ref['raw_ids']==obs['raw_ids'] and ref['prompt_token_ids']==obs['prompt_token_ids'],'Native mismatch'
                    state['checks'].append({'id':p['id'],'native_equal':True})
                    readable+=obs['content_valid'] and (phase=='moe' or not obs['refusal_heuristic'])
                    if i==0:
                        repeat=generate(p,cond,'adapter','verify');assert repeat['raw_ids']==obs['raw_ids'],'Same seed mismatch';state['same_seed_equal']=True
                if readable<2:state.update(status='verification_failed',reason='Structural quality gate');save(out/'run_meta.json',meta);continue
                state['status']='observing'
                for sample in samples:
                    generate(sample,cond,'adapter','observation');state['observation_rows']+=1;save(out/'run_meta.json',meta)
                state['status']='complete';save(out/'run_meta.json',meta)
        meta['status']='complete' if all(x['status']=='complete' for x in meta['conditions'].values()) else 'complete_with_failed_conditions'
    except BaseException as exc:
        meta.update(status='failed',error=f'{type(exc).__name__}: {exc}');raise
    finally:
        if observer:observer.close()
        save(out/'run_meta.json',meta)


if __name__=='__main__':main()
