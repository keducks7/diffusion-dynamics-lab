"""Observe the checkpoint's unmodified native generate; no sampler substitution."""
import argparse,hashlib,inspect,json,os,time
from pathlib import Path
from .run import seed_all
from .metrics import measure,aggregate
from experiments.our_study.metrics import token_policy
from experiments.our_study.protocol import read_prompts

def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def trace_forward(model):
    original=model.forward;trace=[];sig=inspect.signature(original)
    def observed(*args,**kwargs):
        bound=sig.bind_partial(*args,**kwargs).arguments
        if bound.get('use_cache') or bound.get('past_key_values') is not None:raise RuntimeError('Cache request')
        ids=bound.get('input_ids',args[0] if args else None)
        out=original(*args,**kwargs)
        if getattr(out,'past_key_values',None) is not None:raise RuntimeError('Cache output')
        trace.append({'input_length':int(ids.shape[1]),'cache':False})
        return out
    model.forward=observed
    return original,trace

def adapt_mask_keyword(model_class):
    """Translate one renamed dependency keyword, never change the mask or algorithm."""
    import sys
    module=sys.modules[model_class.__module__]
    native=module.create_bidirectional_mask
    parameters=inspect.signature(native).parameters
    if 'inputs_embeds' in parameters:return {'adapted':False}
    if 'input_embeds' not in parameters:raise RuntimeError('Unknown dependency mask signature')
    def compatible(*args,**kwargs):
        if 'inputs_embeds' in kwargs:
            if 'input_embeds' in kwargs:raise TypeError('Ambiguous embedding parameters')
            kwargs['input_embeds']=kwargs.pop('inputs_embeds')
        return native(*args,**kwargs)
    module.create_bidirectional_mask=compatible
    return {'adapted':True,'change':'inputs_embeds -> input_embeds only','native_signature':str(inspect.signature(native))}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--out',required=True);a=ap.parse_args()
    c=json.loads(Path(a.config).read_text());root=Path(c['checkpoint'])
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=c['gpu_uuid']:raise RuntimeError('Explicit GPU UUID required')
    from experiments.our_study.p1.runtime import gpu_guard
    gpu_guard(c)
    import torch,transformers
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from safetensors import safe_open
    index=json.loads((root/'model.safetensors.index.json').read_text())['weight_map'];shards={}
    for name in set(index.values()):
        p=root/name
        with safe_open(str(p),framework='pt',device='cpu') as sf:
            missing={k for k,v in index.items() if v==name}-set(sf.keys())
            if missing:raise RuntimeError(f'Missing tensors in {name}')
        shards[name]={'bytes':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns}
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    meta={'status':'loading','model':'llada2.1-mini','config':c,'rows_completed':0,'equivalence_passed':False,
          'checkpoint':str(root),'source_hashes':{p.name:sha(p) for p in root.glob('*.py')},'shards':shards,
          'runner_sha256':sha(Path(__file__)),'config_sha256':sha(Path(a.config)),
          'torch':torch.__version__,'transformers':transformers.__version__,
          'steps_semantics':'Native steps argument is assigned but not used by the refinement loop; actual forwards observed.',
          'block_semantics':'Native boundaries anchored at complete prompt+output sequence position zero; no padding/alignment rewrite.',
          'quality_mode':'Official recommended threshold=.7, editing_threshold=.5, max_post_steps=16; intrinsic editing preserved, no external intervention.'}
    save(out/'run_meta.json',meta)
    original=None
    try:
        tok=AutoTokenizer.from_pretrained(str(root),trust_remote_code=True,local_files_only=True)
        from transformers import AutoConfig
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        conf=AutoConfig.from_pretrained(str(root),trust_remote_code=True,local_files_only=True)
        cls=get_class_from_dynamic_module(conf.auto_map['AutoModelForCausalLM'],str(root),local_files_only=True)
        meta['dependency_keyword_adapter']=adapt_mask_keyword(cls)
        save(out/'run_meta.json',meta)
        model=AutoModelForCausalLM.from_pretrained(str(root),trust_remote_code=True,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='eager',device_map={'':'cuda:0'})
        model.config.use_cache=False;model.to('cuda:0').eval()
        original,trace=trace_forward(model);policy=token_policy(tok)
        prompts=read_prompts(c['ordinary_prompts']);anchor=read_prompts(c['paper_anchor'])
        meta['status']='running';save(out/'run_meta.json',meta)
        rows=[]
        with (out/'generations.jsonl').open('w') as stream:
            def one(prompt,b,length,route,prompt_set):
                seed_all(c['seed']);trace.clear()
                messages=[{'role':'user','content':prompt['prompt']}]
                encoded=tok.apply_chat_template(messages,add_generation_prompt=True,tokenize=True,return_tensors='pt')
                ids=(encoded['input_ids'] if hasattr(encoded,'keys') else encoded).to(model.device)
                params=dict(inputs=ids,gen_length=length,block_length=b,eos_early_stop=True,temperature=0.,threshold=.7,editing_threshold=.5,max_post_steps=16)
                started=time.monotonic()
                with torch.no_grad():raw=model.generate(**params)[0].tolist()
                torch.cuda.synchronize()
                score=measure(raw,tok,policy,156895,length)
                row={**prompt,**score,'model':'llada2.1-mini','route':route,'prompt_set':prompt_set,'seed':c['seed'],
                     'generation':{k:v for k,v in params.items() if k!='inputs'},'actual_forwards':len(trace),'forward_trace':list(trace),
                     'prompt_token_ids':ids[0].tolist(),'rendered_prompt':tok.apply_chat_template(messages,add_generation_prompt=True,tokenize=False),
                     'native_first_active_block':ids.shape[1]//b,'native_planned_blocks':(ids.shape[1]+length+b-1)//b-ids.shape[1]//b,
                     'seconds':time.monotonic()-started,'status':'complete'}
                stream.write(json.dumps(row,ensure_ascii=False)+'\n');stream.flush();rows.append(row)
                meta['rows_completed']+=1;save(out/'run_meta.json',meta)
                print(json.dumps({k:row[k] for k in ['id','route','actual_forwards','effective_token_length','content_valid']})+f' B={b}',flush=True)
                return row
            # The exact native checkpoint method is the only sampler. Compare the observed wrapper to a direct call.
            for b in c['block_lengths']:
                valid=0
                for p in prompts[:3]:
                    adapted=one(p,b,c.get('smoke_gen_length',64),'native_observed','verify')
                    seed_all(c['seed']);model.forward=original
                    ids=torch.tensor([adapted['prompt_token_ids']],device=model.device)
                    with torch.no_grad():reference=model.generate(inputs=ids,**adapted['generation'])[0].tolist()
                    # Reinstall observer without changing native forward or generate.
                    _,trace_new=trace_forward(model);trace=trace_new
                    if reference!=adapted['raw_ids']:raise RuntimeError('Observed native output differs from direct reference')
                    if p==prompts[0]:
                        repeated=one(p,b,c.get('smoke_gen_length',64),'native_repeat','verify')
                        if repeated['raw_ids']!=adapted['raw_ids']:raise RuntimeError('Same-seed nondeterminism')
                    valid+=adapted['content_valid']
                if valid<2:raise RuntimeError('Insufficient readable native outputs')
            meta['equivalence_passed']=True;save(out/'run_meta.json',meta)
            for b in c['block_lengths']:
                for label,ps in [('paper_anchor',anchor),('ordinary',prompts)]:
                    subset=[one(p,b,128,'native_observed',label) for p in ps]
                    save(out/f'summary_{label}_B{b}.json',aggregate(subset))
        meta['status']='complete'
    except BaseException as exc:
        meta.update(status='failed',error=f'{type(exc).__name__}: {exc}');raise
    finally:save(out/'run_meta.json',meta)
if __name__=='__main__':main()
