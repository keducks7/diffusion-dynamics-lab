"""Two preregistered native-parameter controls on fixed WritingPrompts samples."""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import time

from experiments.our_study.p1.runtime import gpu_guard
from experiments.our_study.metrics import token_policy
from experiments.our_study.text_repetition.metrics import measure
from experiments.our_study.text_repetition.run import seed_all,ForwardObserver

ROOT=Path(__file__).resolve().parents[2]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def reads(p):return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]

def mask_rename(model_class):
    """Dependency keyword translation only, as validated for the previous study."""
    import sys
    module=sys.modules[model_class.__module__];native=module.create_bidirectional_mask
    params=inspect.signature(native).parameters
    if 'inputs_embeds' in params:return {'adapted':False}
    if 'input_embeds' not in params:raise RuntimeError('Unsupported mask signature')
    def compatible(*args,**kwargs):
        if 'inputs_embeds' in kwargs:
            if 'input_embeds' in kwargs:raise TypeError('Ambiguous embedding keywords')
            kwargs['input_embeds']=kwargs.pop('inputs_embeds')
        return native(*args,**kwargs)
    module.create_bidirectional_mask=compatible
    return {'adapted':True,'mapping':'inputs_embeds -> input_embeds'}

def observe_forward(model):
    original=model.forward;signature=inspect.signature(original);trace=[]
    def observed(*args,**kwargs):
        bound=signature.bind_partial(*args,**kwargs).arguments
        if bound.get('use_cache') or bound.get('past_key_values') is not None:raise RuntimeError('Unexpected cache input')
        ids=bound.get('input_ids',args[0] if args else None)
        output=original(*args,**kwargs)
        if getattr(output,'past_key_values',None) is not None:raise RuntimeError('Unexpected cache output')
        trace.append({'input_length':int(ids.shape[1]),'cache':False})
        return output
    model.forward=observed
    return original,observed,trace

def validate_config(c):
    assert c['model'] in ['llada','llada21']
    assert c['gpu_index'] in [2,3] and c['gpu_uuid'].startswith('GPU-')
    assert c['n_samples']==100 and c['seed']==0
    for cond in c['conditions']:
        assert cond['gen_length']==128 and cond['temperature']==0
        if c['model']=='llada':
            assert cond['block_length'] in [32,128] and cond['steps'] in [32,128]
            assert cond['steps']%(128//cond['block_length'])==0
        else:
            assert cond['block_length']==32 and cond['threshold']==.95
            assert cond['editing_threshold'] in [.5,1.] and cond['max_post_steps']==16
    return c

def completed_observation_ids(rows,condition,samples):
    """Resume only exact saved samples; never count verification or duplicates."""
    expected={p['id']:p['prompt'] for p in samples};done=set()
    generation={k:v for k,v in condition.items() if k!='name'}
    for row in rows:
        if row['phase']!='observation' or row['condition']!=condition['name']:continue
        if row['status']!='complete' or row['generation']!=generation:raise RuntimeError('Saved generation protocol differs')
        if row['id'] not in expected or row['prompt']!=expected[row['id']]:raise RuntimeError('Saved sample differs')
        if row['id'] in done:raise RuntimeError('Duplicate saved observation')
        done.add(row['id'])
    return done

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--out',required=True)
    ap.add_argument('--resume',action='store_true');a=ap.parse_args()
    cfg=ROOT/a.config;c=validate_config(json.loads(cfg.read_text()));cp=Path(c['checkpoint'])
    prompts_path=ROOT/c['prompts'];assert sha(prompts_path)==c['prompts_sha256']
    samples=reads(prompts_path);assert len(samples)==100 and len({p['id'] for p in samples})==100
    verification=reads(ROOT/'configs/our_study/text_repetition/ordinary_prompts.jsonl')[:3]
    gpu_guard(c)
    out=Path(a.out)
    saved_rows=[];previous=None
    if a.resume:
        previous=json.loads((out/'run_meta.json').read_text())
        if previous['status']!='failed':raise RuntimeError('Only a failed run can resume')
        if previous['config_sha256']!=sha(cfg) or previous['config']!=c:raise RuntimeError('Resume configuration changed')
        saved_rows=reads(out/'outputs.jsonl')
        for condition in c['conditions']:completed_observation_ids(saved_rows,condition,samples)
    else:out.mkdir(parents=True,exist_ok=False)
    meta={'status':'loading','config':c,'config_sha256':sha(cfg),'runner_sha256':sha(Path(__file__)),
          'rows_completed':0,'conditions':{},'checkpoint_files':{p.name:sha(p) for p in cp.iterdir() if p.is_file() and p.suffix in ['.json','.py']},
          'checkpoint_shards':{p.name:{'bytes':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns} for p in cp.glob('*.safetensors')},
          'verification_scope':'Direct call to the unchanged native sampler versus thin observed wrapper; not independent sampler implementation.',
          'reference_forward_count':'unobserved for Mini direct verification only; all observation forwards counted'}
    if previous:
        for field in ['checkpoint_files','checkpoint_shards']:
            if previous[field]!=meta[field]:raise RuntimeError('Resume checkpoint changed')
        attempt=len(previous.get('resume_history',[]))+1
        archive=out/f'run_meta_before_resume_{attempt}.json'
        if archive.exists():raise RuntimeError('Resume archive already exists')
        save(archive,previous)
        meta['rows_completed']=len(saved_rows)
        meta['conditions']=previous['conditions']
        meta['original_runner_sha256']=previous.get('original_runner_sha256',previous['runner_sha256'])
        meta['resume_history']=previous.get('resume_history',[])+[{'prior_error':previous.get('error'),
            'previous_runner_sha256':previous['runner_sha256'],'saved_rows':len(saved_rows),
            'note':'Only add resume state handling; native sampler unchanged. Reverify each unfinished condition.'}]
    save(out/'run_meta.json',meta);observer=None
    try:
        import torch,transformers
        meta.update(torch=torch.__version__,transformers=transformers.__version__)
        if previous and (previous['torch']!=torch.__version__ or previous['transformers']!=transformers.__version__):
            raise RuntimeError('Resume environment changed')
        if c['model']=='llada':
            from text_models.llada import LLaDAAdapter
            settings={k:v for k,v in c['conditions'][0].items() if k!='name'}|{'seed':0,'cfg_scale':0.,'remasking':'low_confidence'}
            adapter=LLaDAAdapter({'schema_version':1,'model':'llada','checkpoint':str(cp),
                'vanilla':{'mode':'vanilla','use_cache':False,'cota':False,'cotapp':False,'interventions':[]},
                'input':{'kind':'prompts_jsonl','path':c['prompts']},'metrics':{'layout_policy':'tokenizer_whitespace'},
                'device':'cuda:0','dtype':'bfloat16','generation':settings}).load()
            tok=adapter.tokenizer;observer=ForwardObserver(adapter.model)
        else:
            from transformers import AutoConfig,AutoTokenizer,AutoModelForCausalLM
            from transformers.dynamic_module_utils import get_class_from_dynamic_module
            conf=AutoConfig.from_pretrained(str(cp),trust_remote_code=True,local_files_only=True)
            cls=get_class_from_dynamic_module(conf.auto_map['AutoModelForCausalLM'],str(cp),local_files_only=True)
            meta['keyword_adapter']=mask_rename(cls)
            tok=AutoTokenizer.from_pretrained(str(cp),trust_remote_code=True,local_files_only=True)
            model=AutoModelForCausalLM.from_pretrained(str(cp),trust_remote_code=True,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='eager',device_map={'':'cuda:0'})
            model.config.use_cache=False;model.eval();original,observed,trace=observe_forward(model)
        policy=token_policy(tok);meta.update(status='running',metric_policy=policy);save(out/'run_meta.json',meta)
        with (out/'outputs.jsonl').open('a' if previous else 'x') as stream:
            def generate(prompt,condition,route,phase):
                gpu_guard(c,allow_own_process=True);seed_all(0);start=time.monotonic()
                params={k:v for k,v in condition.items() if k!='name'}
                if c['model']=='llada':
                    g=params|{'seed':0,'cfg_scale':0.,'remasking':'low_confidence'};adapter.config['generation']=g;observer.reset()
                    if route=='reference':
                        rendered=tok.apply_chat_template(adapter.messages(prompt['prompt']),add_generation_prompt=True,tokenize=False)
                        ids=tok(rendered,add_special_tokens=False,return_tensors='pt')['input_ids'].to(adapter.model.device)
                        with torch.no_grad():raw=adapter.generate_official(adapter.model,ids,mask_id=adapter.mask_id,**{k:v for k,v in g.items() if k!='seed'})[0,ids.shape[1]:].tolist()
                        extra={'prompt_token_ids':ids[0].tolist(),'rendered_prompt':rendered}
                    else:extra=adapter.generate(prompt['prompt']);raw=extra['raw_ids']
                    forwards=len(observer.trace);forward_trace=list(observer.trace);mask=126336
                    assert forwards==params['steps']
                else:
                    rendered=tok.apply_chat_template([{'role':'user','content':prompt['prompt']}],add_generation_prompt=True,tokenize=False)
                    encoded=tok.apply_chat_template([{'role':'user','content':prompt['prompt']}],add_generation_prompt=True,tokenize=True,return_tensors='pt')
                    ids=(encoded['input_ids'] if hasattr(encoded,'keys') else encoded).to(model.device)
                    model.forward=original if route=='reference' else observed;trace.clear()
                    with torch.no_grad():raw=model.generate(inputs=ids,eos_early_stop=True,**params)[0].tolist()
                    forwards=None if route=='reference' else len(trace);forward_trace=list(trace);mask=156895
                    extra={'prompt_token_ids':ids[0].tolist(),'rendered_prompt':rendered,
                           'native_first_active_block':int(ids.shape[1])//32,
                           'native_planned_blocks':(int(ids.shape[1])+128+31)//32-int(ids.shape[1])//32}
                    model.forward=observed
                torch.cuda.synchronize();score=measure(raw,tok,policy,mask,128)
                low=score['text'].lower();refusal=any(x in low for x in ["can't assist with that request","cannot assist with that request","can't help with that request","cannot help with that request"])
                row={**extra,**score,'model':c['model'],'id':prompt['id'],'prompt':prompt['prompt'],'phase':phase,'route':route,
                     'condition':condition['name'],'generation':params,'seed':0,'actual_forwards':forwards,'forward_trace':forward_trace,
                     'refusal_heuristic':refusal,'seconds':time.monotonic()-start,'status':'complete'}
                stream.write(json.dumps(row,ensure_ascii=False)+'\n');stream.flush();meta['rows_completed']+=1;save(out/'run_meta.json',meta)
                print(json.dumps({k:row[k] for k in ['id','condition','phase','actual_forwards','content_valid','effective_token_length']}),flush=True)
                return row
            for cond in c['conditions']:
                done=completed_observation_ids(saved_rows,cond,samples)
                if cond['name'] in meta['conditions'] and meta['conditions'][cond['name']]['status']=='complete':
                    if len(done)!=100:raise RuntimeError('Completed condition lacks 100 unique observations')
                    continue
                result={'status':'verifying','checks':[]};meta['conditions'][cond['name']]=result;save(out/'run_meta.json',meta)
                readable=0
                verification_phase='verify_resume' if previous else 'verify'
                for i,prompt in enumerate(verification):
                    ref=generate(prompt,cond,'reference',verification_phase);adapted=generate(prompt,cond,'adapter',verification_phase)
                    equal=ref['raw_ids']==adapted['raw_ids'] and ref['prompt_token_ids']==adapted['prompt_token_ids']
                    if ref['actual_forwards'] is not None:equal=equal and ref['actual_forwards']==adapted['actual_forwards']
                    if not equal:raise RuntimeError('Native equivalence failed')
                    result['checks'].append({'id':prompt['id'],'native_equal':True})
                    readable+=adapted['content_valid'] and not adapted['refusal_heuristic']
                    if i==0:
                        repeat=generate(prompt,cond,'adapter',verification_phase)
                        if repeat['raw_ids']!=adapted['raw_ids']:raise RuntimeError('Same-seed nondeterminism')
                        result['same_seed_equal']=True
                if readable<2:
                    result.update(status='verification_failed',reason='Insufficient readable non-refusal native outputs');save(out/'run_meta.json',meta);continue
                result.update(status='observing',observation_rows=len(done));save(out/'run_meta.json',meta)
                for prompt in samples:
                    if prompt['id'] in done:continue
                    generate(prompt,cond,'adapter','observation');result['observation_rows']+=1;save(out/'run_meta.json',meta)
                result['status']='complete';save(out/'run_meta.json',meta)
        meta['status']='complete' if all(v['status']=='complete' for v in meta['conditions'].values()) else 'complete_with_failed_conditions'
    except BaseException as exc:meta.update(status='failed',error=f'{type(exc).__name__}: {exc}');raise
    finally:
        if observer:observer.close()
        save(out/'run_meta.json',meta)

if __name__=='__main__':main()
