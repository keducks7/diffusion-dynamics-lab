"""Independent checkpoint entry point; mask intervention is explicitly separate."""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import random
import sys
import subprocess
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
GPU = {'gpu_index': 0, 'gpu_uuid': 'GPU-fdf44837-ff91-0b52-3764-9ec03df03503'}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    global GPU
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=['mini20','mini21'], required=True)
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--gpu-index', type=int, required=True)
    ap.add_argument('--gpu-uuid', required=True)
    ap.add_argument('--condition', choices=['native_eager', 'official_auto', 'additive_mask_diagnostic'], required=True)
    ap.add_argument('--samples', required=True)
    ap.add_argument('--samples-sha256', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--sample-count', type=int, choices=[500,400], required=True)
    ap.add_argument('--sample-set', choices=['writingprompts500','multitask400'], required=True)
    ap.add_argument('--allow-shared', action='store_true', help='Explicitly authorized memory-based co-residence; never kill or select cards')
    ap.add_argument('--no-timing', action='store_true')
    a = ap.parse_args()
    sys.dont_write_bytecode=True
    for key, value in dict(HF_HOME=str(ROOT/'.cache/huggingface'), HF_MODULES_CACHE=str(ROOT/'.cache/huggingface/modules'), TORCH_HOME=str(ROOT/'.cache/torch'), XDG_CACHE_HOME=str(ROOT/'.cache'), TMPDIR=str(ROOT/'tmp'), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1').items():
        os.environ[key]=value
    (ROOT/'tmp').mkdir(exist_ok=True)
    GPU = dict(gpu_index=a.gpu_index, gpu_uuid=a.gpu_uuid)
    if a.model == 'mini20' and a.condition == 'additive_mask_diagnostic':
        raise RuntimeError('Mini2.0 already constructs log-mask; no Mini2.1 intervention')
    from experiments.our_study.p1.runtime import gpu_guard as exclusive_guard
    resource_checks=[]
    def gpu_guard(config, allow_own_process=False):
        if not a.allow_shared:
            return exclusive_guard(config, allow_own_process=allow_own_process)
        if os.environ.get('CUDA_VISIBLE_DEVICES') != config['gpu_uuid']:
            raise RuntimeError('Explicit GPU UUID required')
        raw=subprocess.check_output(['nvidia-smi','-i',config['gpu_uuid'],
            '--query-gpu=index,uuid,memory.free,compute_mode','--format=csv,noheader,nounits'],text=True).strip()
        index,uuid,free,mode=[x.strip() for x in raw.split(',')]
        assert int(index)==config['gpu_index'] and uuid==config['gpu_uuid']
        if mode!='Default':raise RuntimeError(f'Shared use requires Default compute mode, got {mode}; never change mode')
        minimum=8192 if allow_own_process else 49152
        if int(free)<minimum:
            raise RuntimeError(f'Specified GPU has {free} MiB free; require {minimum}; no retry or card switch')
        resource_checks.append(dict(free_mib=int(free),required_mib=minimum,compute_mode=mode))
    gpu_guard(GPU)
    samples_path = ROOT / a.samples
    assert sha(samples_path) == a.samples_sha256
    samples = [json.loads(s) for s in samples_path.read_text().splitlines()]
    assert a.model=='mini20' and a.condition in ['official_auto','native_eager']
    assert len(samples)==a.sample_count and len({s['id'] for s in samples})==a.sample_count
    for sample in samples:
        sample.setdefault('task','story');sample.setdefault('sample_set',a.sample_set)
    cp = Path(a.checkpoint).resolve()
    assert cp.is_relative_to(ROOT.parent) and ROOT.parent == Path('/root/lkd')
    assert not (cp/'WEIGHTS_NOT_MIGRATED.txt').exists(), 'Weights not migrated'
    out_path = (ROOT/a.out).resolve()
    assert out_path.is_relative_to(ROOT)
    index=json.loads((cp/'model.safetensors.index.json').read_text())['weight_map']
    assert all((cp/name).is_file() for name in set(index.values())), 'Missing weight shards'
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=False)
    meta = {'status': 'loading', 'model':a.model, 'checkpoint':str(cp), 'condition': a.condition, 'rows_completed': 0, 'gpu': GPU,
            'samples_sha256': a.samples_sha256, 'runner_sha256': sha(Path(__file__)),
            'source_hashes': {p.name: sha(p) for p in cp.glob('*.py')},
            'sampler': 'unchanged checkpoint generate; no historical inference adapter imported',
            'intervention': a.condition == 'additive_mask_diagnostic',
            'shared_gpu_authorized':a.allow_shared, 'latency_measured':not a.no_timing,
            'resource_checks':resource_checks,
            'scope': 'Frozen '+a.sample_set+', separately per native backend; repeated outputs are not independent new prompts',
            'planned_observations':a.sample_count,'planned_validation_calls':7,
            'checkpoint_index_sha256':sha(cp/'model.safetensors.index.json'),
            'checkpoint_shards':{name:dict(bytes=(cp/name).stat().st_size,mtime_ns=(cp/name).stat().st_mtime_ns) for name in sorted(set(index.values()))}}
    def save():
        tmp = out / 'run_meta.json.tmp'
        tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + '\n')
        tmp.replace(out / 'run_meta.json')
    save()
    try:
        import torch
        import transformers
        import numpy as np
        if a.allow_shared:
            torch.cuda.set_per_process_memory_fraction(.60, 0)
        from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        conf = AutoConfig.from_pretrained(cp, trust_remote_code=True, local_files_only=True)
        cls = get_class_from_dynamic_module(conf.auto_map['AutoModelForCausalLM'], str(cp), local_files_only=True)
        module = sys.modules[cls.__module__]
        native_mask = getattr(module, 'create_bidirectional_mask', None)
        parameters = inspect.signature(native_mask).parameters if native_mask else {'inputs_embeds':None}
        change_keyword = 'inputs_embeds' not in parameters and 'input_embeds' in parameters
        if 'inputs_embeds' not in parameters and not change_keyword:
            raise RuntimeError('Unrecognized mask interface')
        mask_events = []
        def compatible_mask(*args, **kwargs):
            if change_keyword and 'inputs_embeds' in kwargs:
                kwargs['input_embeds'] = kwargs.pop('inputs_embeds')
            mask = kwargs.get('attention_mask')
            if a.condition == 'additive_mask_diagnostic':
                if mask is None or mask.ndim != 4 or not torch.all((mask == 0) | (mask == 1)):
                    raise RuntimeError('Diagnostic only accepts native binary 4D masks')
                kwargs['attention_mask'] = torch.zeros_like(mask).masked_fill(~mask.bool(), -torch.inf)
            result = native_mask(*args, **kwargs)
            mask_events.append({'shape': list(result.shape) if result is not None else None,
                                'hard_exclusion': a.condition == 'additive_mask_diagnostic'})
            return result
        if native_mask is not None:
            module.create_bidirectional_mask = compatible_mask
        tok = AutoTokenizer.from_pretrained(cp, trust_remote_code=True, local_files_only=True)
        load_args = dict(trust_remote_code=True, local_files_only=True, device_map={'': 'cuda:0'}, dtype=torch.bfloat16)
        if a.condition != 'official_auto':
            load_args['attn_implementation'] = 'eager'
        model = AutoModelForCausalLM.from_pretrained(cp, **load_args).eval()
        assert model.config.use_cache is False
        forward_events=[]
        original_forward=model.forward
        def observed_forward(*args, **kwargs):
            if kwargs.get('use_cache') or kwargs.get('past_key_values') is not None:raise RuntimeError('Unexpected cache')
            ids=kwargs.get('input_ids',args[0] if args else None)
            result=original_forward(*args,**kwargs)
            forward_events.append({'sequence_length':int(ids.shape[1])})
            return result
        model.forward=observed_forward
        meta.update(status='running', torch=torch.__version__, transformers=transformers.__version__,
                    attention_implementation=model.config._attn_implementation,
                    keyword_translation=change_keyword, tokenizer_container='extract input_ids if BatchEncoding',
                    dtype=str(next(model.parameters()).dtype), python=sys.version)
        from experiments.our_study.metrics import token_policy
        from experiments.our_study.text_repetition.metrics import measure
        from experiments.our_study.validity_audit import output_checks
        policy = token_policy(tok)
        meta['metric_policy'] = policy
        save()
        def one(sample, stage, params, observed=True):
            gpu_guard(GPU, allow_own_process=True)
            random.seed(0); np.random.seed(0); torch.manual_seed(0); torch.cuda.manual_seed_all(0)
            torch.backends.cudnn.benchmark = False
            torch.use_deterministic_algorithms(True, warn_only=True)
            messages = [{'role': 'user', 'content': sample['prompt']}]
            encoded = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_tensors='pt')
            ids = (encoded['input_ids'] if hasattr(encoded, 'keys') else encoded).to(model.device)
            rendered = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            assert torch.equal(tok(rendered, add_special_tokens=False, return_tensors='pt')['input_ids'], ids.cpu())
            mask_events.clear(); forward_events.clear(); torch.cuda.reset_peak_memory_stats()
            start = None if a.no_timing else time.monotonic()
            model.forward=observed_forward if observed else original_forward
            with torch.no_grad():
                raw = model.generate(inputs=ids, **params)[0].tolist()
            torch.cuda.synchronize()
            native_output=list(raw);prefix=ids[0].tolist();includes_prompt=False
            if a.model=='mini20' and raw[:len(prefix)]==prefix:
                assert params['eos_early_stop'] and raw[-1]==156892, 'Unexpected Mini2.0 output route'
                raw=raw[len(prefix):];includes_prompt=True
            model.forward=observed_forward
            row = dict(measure(raw, tok, policy, 156895, params['gen_length']), id=sample['id'],
                       prompt=sample['prompt'], task=sample['task'], sample_set=sample['sample_set'],
                       condition=a.condition, model=a.model, phase=stage, generation=params, seed=0,
                       native_output_ids=native_output, native_return_includes_prompt=includes_prompt,
                       prompt_token_ids=ids[0].tolist(), rendered_prompt=rendered,
                       actual_forwards=len(forward_events) if observed else None, forward_trace=list(forward_events), mask_events=list(mask_events),
                       seconds=None if a.no_timing else time.monotonic()-start, peak_memory_bytes=torch.cuda.max_memory_allocated(),
                       status='complete', reference=sample.get('reference'))
            row['validity'] = output_checks(row, params['gen_length'])
            stream.write(json.dumps(row, ensure_ascii=False)+'\n'); stream.flush()
            meta['rows_completed'] += 1; save()
            print(json.dumps({k: row[k] for k in ['id', 'condition', 'phase', 'actual_forwards', 'seconds', 'text']}, ensure_ascii=False), flush=True)
            return row
        quality = dict(eos_early_stop=True, gen_length=512, block_length=32, temperature=0., threshold=.7, editing_threshold=.5, max_post_steps=16)
        if a.model=='mini20':
            quality.pop('editing_threshold');quality.pop('max_post_steps');quality['steps']=32
        vp=ROOT/'data/our_study/mini_environment/samples.jsonl'
        assert sha(vp)=='f41786cb898f4479c254c89b27a8be222e4554b7f30b7f3edd49f00641baaaa3'
        meta['verification_samples_sha256']=sha(vp)
        verification=[json.loads(line) for line in vp.read_text().splitlines()][:3]
        assert len(verification)==3
        with (out/'outputs.jsonl').open('x') as stream:
            meta['native_checks']=[];readable=0
            for i,sample in enumerate(verification):
                reference=one(sample,'verification_reference',quality,observed=False)
                observed=one(sample,'verification_observed',quality)
                assert reference['native_output_ids']==observed['native_output_ids'], 'Observer changed native output'
                meta['native_checks'].append(dict(id=sample['id'],equal=True))
                readable+=observed['content_valid'] and not any(t in observed['text'].lower() for t in ["can't assist with that request","cannot assist with that request","can't help with that request","cannot help with that request"])
                if i==0:
                    repeat=one(sample,'same_seed_check',quality)
                    assert repeat['native_output_ids']==observed['native_output_ids'], 'Same seed differs'
                    meta['same_seed_equal']=True
                save()
            assert readable>=2,'Structural quality gate failed'
            meta['direct_native_equal']=True;meta['quality_gate_passed']=True;meta['observations_completed']=0;save()
            for sample in samples:
                one(sample,'observation',quality)
                meta['observations_completed']+=1;save()
        assert meta['source_hashes'] == {p.name: sha(p) for p in cp.glob('*.py')}
        meta['status'] = 'complete'
    except BaseException as exc:
        meta.update(status='failed', error=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc())
        raise
    finally:
        save()


if __name__ == '__main__':
    main()
