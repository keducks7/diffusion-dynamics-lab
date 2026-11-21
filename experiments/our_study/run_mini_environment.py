"""Independent checkpoint entry point; mask intervention is explicitly separate."""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import random
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
GPU = {'gpu_index': 0, 'gpu_uuid': 'GPU-fdf44837-ff91-0b52-3764-9ec03df03503'}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--condition', choices=['native_eager', 'official_auto', 'additive_mask_diagnostic'], required=True)
    ap.add_argument('--samples', required=True)
    ap.add_argument('--samples-sha256', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    from experiments.our_study.p1.runtime import gpu_guard
    gpu_guard(GPU)
    samples_path = ROOT / a.samples
    assert sha(samples_path) == a.samples_sha256
    samples = [json.loads(s) for s in samples_path.read_text().splitlines()]
    assert len(samples) == 16 and len({s['id'] for s in samples}) == 16
    cp = Path('/root/zhj/repo/models/inclusionAI/LLaDA2.1-mini')
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=False)
    meta = {'status': 'loading', 'condition': a.condition, 'rows_completed': 0, 'gpu': GPU,
            'samples_sha256': a.samples_sha256, 'runner_sha256': sha(Path(__file__)),
            'source_hashes': {p.name: sha(p) for p in cp.glob('*.py')},
            'sampler': 'unchanged checkpoint generate; no historical inference adapter imported',
            'intervention': a.condition == 'additive_mask_diagnostic',
            'scope': '8 simple controls plus 4 first code/4 first summary historical prompts; diagnostic, not benchmark score'}
    def save():
        tmp = out / 'run_meta.json.tmp'
        tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + '\n')
        tmp.replace(out / 'run_meta.json')
    save()
    try:
        import torch
        import transformers
        import numpy as np
        from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        conf = AutoConfig.from_pretrained(cp, trust_remote_code=True, local_files_only=True)
        cls = get_class_from_dynamic_module(conf.auto_map['AutoModelForCausalLM'], str(cp), local_files_only=True)
        module = sys.modules[cls.__module__]
        native_mask = module.create_bidirectional_mask
        parameters = inspect.signature(native_mask).parameters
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
        module.create_bidirectional_mask = compatible_mask
        tok = AutoTokenizer.from_pretrained(cp, trust_remote_code=True, local_files_only=True)
        load_args = dict(trust_remote_code=True, local_files_only=True, device_map={'': 'cuda:0'}, dtype=torch.bfloat16)
        if a.condition != 'official_auto':
            load_args['attn_implementation'] = 'eager'
        model = AutoModelForCausalLM.from_pretrained(cp, **load_args).eval()
        assert model.config.use_cache is False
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
        def one(sample, stage, params):
            gpu_guard(GPU, allow_own_process=True)
            random.seed(0); np.random.seed(0); torch.manual_seed(0); torch.cuda.manual_seed_all(0)
            torch.backends.cudnn.benchmark = False
            torch.use_deterministic_algorithms(True, warn_only=True)
            messages = [{'role': 'user', 'content': sample['prompt']}]
            encoded = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_tensors='pt')
            ids = (encoded['input_ids'] if hasattr(encoded, 'keys') else encoded).to(model.device)
            rendered = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            assert torch.equal(tok(rendered, add_special_tokens=False, return_tensors='pt')['input_ids'], ids.cpu())
            mask_events.clear(); torch.cuda.reset_peak_memory_stats(); start = time.monotonic()
            with torch.no_grad():
                raw = model.generate(inputs=ids, **params)[0].tolist()
            torch.cuda.synchronize()
            row = dict(measure(raw, tok, policy, 156895, params['gen_length']), id=sample['id'],
                       prompt=sample['prompt'], task=sample['task'], sample_set=sample['sample_set'],
                       condition=a.condition, phase=stage, generation=params, seed=0,
                       prompt_token_ids=ids[0].tolist(), rendered_prompt=rendered,
                       actual_forwards=len(mask_events), mask_events=list(mask_events),
                       seconds=time.monotonic()-start, peak_memory_bytes=torch.cuda.max_memory_allocated(),
                       status='complete', reference=sample.get('reference'))
            row['validity'] = output_checks(row, params['gen_length'])
            stream.write(json.dumps(row, ensure_ascii=False)+'\n'); stream.flush()
            meta['rows_completed'] += 1; save()
            print(json.dumps({k: row[k] for k in ['id', 'condition', 'phase', 'actual_forwards', 'seconds', 'text']}, ensure_ascii=False), flush=True)
            return row
        quality = dict(eos_early_stop=True, gen_length=512, block_length=32, temperature=0., threshold=.7, editing_threshold=.5, max_post_steps=16)
        with (out / 'outputs.jsonl').open('x') as stream:
            for i, sample in enumerate(samples):
                row = one(sample, 'diagnostic', quality)
                if i == 0:
                    repeated = one(sample, 'same_seed_check', quality)
                    if row['raw_ids'] != repeated['raw_ids']:
                        raise RuntimeError('Same-seed output differs')
                    meta['same_seed_equal'] = True; save()
            if a.condition == 'official_auto':
                one(samples[0], 'official_readme_speed_example', dict(quality, threshold=.5, editing_threshold=0.))
        assert meta['source_hashes'] == {p.name: sha(p) for p in cp.glob('*.py')}
        meta['status'] = 'complete'
    except BaseException as exc:
        meta.update(status='failed', error=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc())
        raise
    finally:
        save()


if __name__ == '__main__':
    main()
