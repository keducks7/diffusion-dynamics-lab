"""Mini cross-task observations via unchanged native generation and shared metrics."""
import argparse
import inspect
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[2]


def validate(c):
    if c['gpu_index'] not in range(4) or not c['gpu_uuid'].startswith('GPU-'):
        raise ValueError('Explicit physical GPU required')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != c['gpu_uuid']:
        raise ValueError('GPU binding must match config UUID')
    if c['n_samples'] != 128 or c['seed'] != 0:
        raise ValueError('Frozen pilot requires 128 inputs, seed0')
    if c['thresholds'] != [.7, .95]:
        raise ValueError('Only preregistered threshold pair allowed')
    expected = dict(gen_length=128, block_length=32, temperature=0., editing_threshold=.5,
                    max_post_steps=16, cache=False)
    if any(c.get(k) != v for k, v in expected.items()):
        raise ValueError('Generation protocol differs from preregistration')
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    from experiments.our_study.run_controls22938 import sha, save, reads, mask_rename, observe_forward
    from experiments.our_study.p1.runtime import gpu_guard
    from experiments.our_study.text_repetition.run import seed_all
    from experiments.our_study.metrics import token_policy
    from experiments.our_study.text_repetition.metrics import measure
    cfg = ROOT / args.config
    c = validate(json.loads(cfg.read_text()))
    samples_path = ROOT / c['samples']
    assert sha(samples_path) == c['samples_sha256']
    samples = reads(samples_path)
    assert len(samples) == len({s['id'] for s in samples}) == c['n_samples']
    assert all(sum(s['task'] == t for s in samples) == 32 for t in ['qa', 'math', 'code', 'summary'])
    gpu_guard(c)
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=False)
    cp = Path(c['checkpoint'])
    meta = {'status': 'loading', 'config': c, 'config_sha256': sha(cfg),
            'runner_sha256': sha(Path(__file__)), 'rows_completed': 0, 'conditions': {},
            'checkpoint_files': {p.name: sha(p) for p in cp.iterdir() if p.suffix in ['.json', '.py']},
            'checkpoint_shards': {p.name: {'bytes': p.stat().st_size, 'mtime_ns': p.stat().st_mtime_ns}
                                  for p in cp.glob('*.safetensors')},
            'verification_scope': 'Same native function, direct vs observed; not independent implementation'}
    save(out / 'run_meta.json', meta)
    try:
        import torch
        import transformers
        from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        conf = AutoConfig.from_pretrained(cp, trust_remote_code=True, local_files_only=True)
        cls = get_class_from_dynamic_module(conf.auto_map['AutoModelForCausalLM'], str(cp), local_files_only=True)
        meta['keyword_adapter'] = mask_rename(cls)
        tok = AutoTokenizer.from_pretrained(cp, trust_remote_code=True, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(cp, trust_remote_code=True, local_files_only=True,
                    torch_dtype=torch.bfloat16, attn_implementation='eager', device_map={'': 'cuda:0'})
        # AutoModel can reimport dynamic code; install only the same keyword compatibility.
        module = inspect.getmodule(type(model))
        if 'inputs_embeds' not in inspect.signature(module.create_bidirectional_mask).parameters:
            if 'input_embeds' in inspect.signature(module.create_bidirectional_mask).parameters:
                mask_rename(type(model))
        model.config.use_cache = False
        model.eval()
        original, observed, trace = observe_forward(model)
        policy = token_policy(tok)
        meta.update(status='running', torch=torch.__version__, transformers=transformers.__version__, metric_policy=policy)
        save(out / 'run_meta.json', meta)
        verification = reads(ROOT / 'configs/our_study/text_repetition/ordinary_prompts.jsonl')[:3]
        with (out / 'outputs.jsonl').open('x') as stream:
            def generate(sample, threshold, route, phase):
                gpu_guard(c, allow_own_process=True)
                seed_all(0)
                start = time.monotonic()
                params = dict(gen_length=128, block_length=32, temperature=0., threshold=threshold,
                              editing_threshold=.5, max_post_steps=16)
                rendered = tok.apply_chat_template([{'role': 'user', 'content': sample['prompt']}],
                                                   add_generation_prompt=True, tokenize=False)
                enc = tok.apply_chat_template([{'role': 'user', 'content': sample['prompt']}],
                                               add_generation_prompt=True, tokenize=True, return_tensors='pt')
                ids = (enc['input_ids'] if hasattr(enc, 'keys') else enc).to(model.device)
                model.forward = original if route == 'reference' else observed
                trace.clear()
                with torch.no_grad():
                    raw = model.generate(inputs=ids, eos_early_stop=True, **params)[0].tolist()
                torch.cuda.synchronize()
                forwards = None if route == 'reference' else len(trace)
                score = measure(raw, tok, policy, 156895, 128)
                refusal = any(s in score['text'].lower() for s in ["can't assist with that request", "cannot assist with that request", "can't help with that request", "cannot help with that request"])
                row = dict(score, id=sample['id'], task=sample.get('task', 'verification'),
                           prompt=sample['prompt'], prompt_token_ids=ids[0].tolist(), rendered_prompt=rendered,
                           condition=str(threshold), phase=phase, route=route, generation=params, seed=0,
                           actual_forwards=forwards, forward_trace=list(trace), refusal_heuristic=refusal,
                           seconds=time.monotonic()-start, status='complete', model='llada21')
                stream.write(json.dumps(row, ensure_ascii=False)+'\n')
                stream.flush()
                meta['rows_completed'] += 1
                save(out / 'run_meta.json', meta)
                model.forward = observed
                print(json.dumps({k: row[k] for k in ['id', 'task', 'condition', 'phase', 'actual_forwards', 'effective_token_length']}), flush=True)
                return row
            for threshold in c['thresholds']:
                state = {'status': 'verifying', 'observation_rows': 0, 'checks': []}
                meta['conditions'][str(threshold)] = state
                readable = 0
                for i, p in enumerate(verification):
                    ref = generate(p, threshold, 'reference', 'verify')
                    obs = generate(p, threshold, 'adapter', 'verify')
                    assert ref['raw_ids'] == obs['raw_ids'] and ref['prompt_token_ids'] == obs['prompt_token_ids'], 'Native equivalence failed'
                    state['checks'].append({'id': p['id'], 'native_equal': True})
                    readable += obs['content_valid'] and not obs['refusal_heuristic']
                    if i == 0:
                        repeat = generate(p, threshold, 'adapter', 'verify')
                        assert repeat['raw_ids'] == obs['raw_ids'], 'Same seed mismatch'
                        state['same_seed_equal'] = True
                if readable < 2:
                    state.update(status='verification_failed', reason='Insufficient readable native outputs')
                    save(out / 'run_meta.json', meta)
                    continue
                state['status'] = 'observing'
                for sample in samples:
                    generate(sample, threshold, 'adapter', 'observation')
                    state['observation_rows'] += 1
                    save(out / 'run_meta.json', meta)
                state['status'] = 'complete'
            meta['status'] = 'complete' if all(s['status'] == 'complete' for s in meta['conditions'].values()) else 'complete_with_failed_conditions'
    except BaseException as exc:
        meta.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        save(out / 'run_meta.json', meta)


if __name__ == '__main__':
    main()
