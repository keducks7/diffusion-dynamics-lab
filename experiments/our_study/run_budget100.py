"""Native budget sweep; shared samples, explicit GPU, no decoder edits."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

from experiments.our_study.metrics import token_policy
from experiments.our_study.text_repetition.metrics import measure
from experiments.our_study.text_repetition.run import seed_all,ForwardObserver
from experiments.our_study.p1.runtime import gpu_guard,NativeAdapter
from experiments.our_study.p1.run import termination_metrics

ROOT=Path(__file__).resolve().parents[2]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def reads(p):return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]

def classify(text):
    lower=text.lower()
    return any(x in lower for x in ["can't assist with that request","cannot assist with that request","can't help with that request","cannot help with that request"])

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--model',required=True);ap.add_argument('--out',required=True)
    ap.add_argument('--config',default='configs/our_study/budget100.json');args=ap.parse_args()
    config_path=ROOT/args.config
    c=json.loads(config_path.read_text());key=args.model
    if key not in c['models']:raise ValueError('Unknown preregistered model')
    gpu_guard(c)
    data=ROOT/'data/our_study/budget100';frozen=json.loads((data/'manifest.json').read_text())
    assert frozen['frozen_before_inference']
    assert sha(data/'writingprompts100.jsonl')==frozen['writingprompts_sha256']
    assert sha(data/'coco100_manifest.json')==frozen['coco_manifest_sha256']
    visual=key in ['llada_v','lavida_llada'];mini=key=='llada21'
    visual_config=json.loads((ROOT/'configs/our_study/e0_pilot.json').read_text())
    visual_config.update(gpu_index=c['gpu_index'],gpu_uuid=c['gpu_uuid'],generation_seed=c['seed'])
    if visual:
        m=json.loads((data/'coco100_manifest.json').read_text());samples=m['images']
        for row in samples:assert sha(Path(m['image_root'])/row['file_name'])==row['download']['sha256']
        adapter=NativeAdapter(key,visual_config)
        verification=samples[:3]
    else:
        samples=reads(data/'writingprompts100.jsonl')
        verification=reads(ROOT/'configs/our_study/text_repetition/ordinary_prompts.jsonl')[:3]
    assert len(samples)==100
    out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    meta={'status':'loading','model':key,'config':c,'config_path':str(config_path),'config_sha256':sha(config_path),
          'runner_sha256':sha(Path(__file__)),'data_manifest':frozen,'rows_completed':0,'verified_conditions':[],
          'failures':[],'cache':False,'extra_interventions':[]}
    save(out/'run_meta.json',meta)
    observer=None;rows=[]
    try:
        import torch,transformers
        meta['torch']=torch.__version__;meta['transformers']=transformers.__version__
        cp=Path(c['models'][key]['checkpoint'])
        meta['checkpoint_small_file_sha256']={p.name:sha(p) for p in cp.glob('*') if p.is_file() and (p.suffix in ['.py','.json'])}
        meta['checkpoint_shards']={p.name:{'bytes':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns} for p in cp.glob('*.safetensors')}
        if visual:
            adapter.load();tok=adapter.tokenizer;meta['runtime']=adapter.fingerprint()
        elif mini:
            from transformers import AutoTokenizer,AutoConfig,AutoModelForCausalLM
            from transformers.dynamic_module_utils import get_class_from_dynamic_module
            from experiments.our_study.text_repetition.run_llada21 import adapt_mask_keyword,trace_forward
            cp=c['models'][key]['checkpoint'];conf=AutoConfig.from_pretrained(cp,trust_remote_code=True,local_files_only=True)
            cls=get_class_from_dynamic_module(conf.auto_map['AutoModelForCausalLM'],cp,local_files_only=True)
            meta['keyword_adapter']=adapt_mask_keyword(cls)
            tok=AutoTokenizer.from_pretrained(cp,trust_remote_code=True,local_files_only=True)
            model=AutoModelForCausalLM.from_pretrained(cp,trust_remote_code=True,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='eager',device_map={'':'cuda:0'})
            model.config.use_cache=False;model.eval();original,trace=trace_forward(model)
        else:
            from text_models.llada import LLaDAAdapter
            from text_models.llada_moe import LLaDAMoEAdapter
            from experiments.our_study.text_repetition.protocol import adapter_config
            study=json.loads((ROOT/f'configs/our_study/text_repetition/{key}_server22648_block32.json').read_text())
            study['input']['path']='data/our_study/budget100/writingprompts100.jsonl'
            adapter=(LLaDAAdapter if key=='llada' else LLaDAMoEAdapter)(adapter_config(study,c['fixed_generation']|{'steps':128})).load()
            tok=adapter.tokenizer;observer=ForwardObserver(adapter.model)
        policy=token_policy(tok);meta['metric_policy']=policy
        meta['status']='running';save(out/'run_meta.json',meta)
        budgets=c['mini_thresholds'] if mini else c['steps']
        with (out/'outputs.jsonl').open('x') as stream:
            def generate(sample,budget,route,phase):
                nonlocal trace
                gpu_guard(c,allow_own_process=True);seed_all(c['seed']);start=time.monotonic()
                g=c['fixed_generation']|({'steps':budget} if not mini else {})
                if visual:
                    result=adapter.generate(Path(m['image_root'])/sample['file_name'],128,budget,32,'native' if route=='reference' else 'adapter')
                    raw=result['raw_ids'];nfe=result['actual_forwards'];mask_id=126336
                elif mini:
                    enc=tok.apply_chat_template([{'role':'user','content':sample['prompt']}],add_generation_prompt=True,tokenize=True,return_tensors='pt')
                    ids=(enc['input_ids'] if hasattr(enc,'keys') else enc).to(model.device)
                    params=dict(gen_length=128,block_length=32,temperature=0.,eos_early_stop=True,threshold=budget,editing_threshold=.5,max_post_steps=16)
                    if route=='reference':model.forward=original
                    else:trace.clear()
                    with torch.no_grad():raw=model.generate(inputs=ids,**params)[0].tolist()
                    if route=='reference':
                        _,trace=trace_forward(model);nfe=None;forward=[]
                    else:nfe=len(trace);forward=list(trace)
                    result={'prompt_token_ids':ids[0].tolist(),'forward_trace':forward,'native_kwargs':params};g=params;mask_id=156895
                else:
                    adapter.config['generation']=g;observer.reset()
                    if route=='reference':
                        rendered=tok.apply_chat_template(adapter.messages(sample['prompt']),add_generation_prompt=True,tokenize=False)
                        ids=tok(rendered,add_special_tokens=False,return_tensors='pt')['input_ids'].to(adapter.model.device)
                        with torch.no_grad():raw=adapter.generate_official(adapter.model,ids,mask_id=adapter.mask_id,**{k:v for k,v in g.items() if k!='seed'})[0,ids.shape[1]:].tolist()
                        result={'raw_ids':raw,'prompt_token_ids':ids[0].tolist()}
                    else:result=adapter.generate(sample['prompt']);raw=result['raw_ids']
                    nfe=len(observer.trace);result['forward_trace']=list(observer.trace);mask_id=adapter.mask_id
                    if nfe!=budget:raise RuntimeError('Fixed schedule NFE mismatch')
                torch.cuda.synchronize();score=measure(raw,tok,policy,mask_id,128)
                if visual:score.update(termination_metrics(raw,score['trimmed_ids'],128,nfe,budget))
                r={**result,**score,'id':str(sample.get('id')),'model':key,'phase':phase,'route':route,'budget':budget,
                   'generation':g,'seed':c['seed'],'actual_forwards':nfe,'seconds':time.monotonic()-start,'status':'complete',
                   'refusal_heuristic':classify(score['text'])}
                if visual:r['image_sha256']=sample['download']['sha256']
                else:r['prompt']=sample['prompt']
                stream.write(json.dumps(r,ensure_ascii=False)+'\n');stream.flush();rows.append(r);meta['rows_completed']+=1
                save(out/'run_meta.json',meta)
                print(json.dumps({k:r[k] for k in ['id','phase','budget','actual_forwards','effective_token_length','content_valid']}),flush=True)
                return r
            # Validate every budget before any ordinary samples for that budget.
            for budget in budgets:
                checks=[];valid=0
                for i,sample in enumerate(verification):
                    ref=generate(sample,budget,'reference','verify');adapted=generate(sample,budget,'adapter','verify')
                    equal=ref['raw_ids']==adapted['raw_ids']
                    checks.append({'id':adapted['id'],'raw_ids_equal':equal})
                    if not equal:raise RuntimeError('Native reference mismatch')
                    if ref['actual_forwards'] is not None and ref['actual_forwards']!=adapted['actual_forwards']:
                        raise RuntimeError('Native reference forward count mismatch')
                    valid+=adapted['content_valid'] and not adapted['refusal_heuristic']
                    if i==0:
                        repeat=generate(sample,budget,'adapter','verify')
                        if repeat['raw_ids']!=adapted['raw_ids']:raise RuntimeError('Same-seed nondeterminism')
                if valid<2:
                    meta['failures'].append({'budget':budget,'reason':'Insufficient readable non-refusal native verification outputs'});save(out/'run_meta.json',meta);continue
                meta['verified_conditions'].append({'budget':budget,'checks':checks});save(out/'run_meta.json',meta)
                for sample in samples:generate(sample,budget,'adapter','observation')
        meta['status']='complete' if not meta['failures'] else 'complete_with_failed_conditions'
    except BaseException as exc:
        meta.update(status='failed',error=f'{type(exc).__name__}: {exc}');raise
    finally:
        if observer:observer.close()
        save(out/'run_meta.json',meta)

if __name__=='__main__':main()
