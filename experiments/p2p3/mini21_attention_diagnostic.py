"""Isolated IO diagnostic; never writes native gates or formal P3 results.

native-sdpa changes only the supported attention backend. flowblock-bool-sdpa
additionally changes binary-mask semantics and requires explicit user approval.
Neither mode replaces the model's generate method or edits checkpoint files.
"""
import argparse
import ast
import fcntl
import inspect
import json
import os
from pathlib import Path
import re
import sys
import time

from common import NativeTrace, seed, sha, wait_gpu, write


def binary_allow_mask(mask):
    if mask.ndim != 4 or not bool(((mask == 0) | (mask == 1)).all()):
        raise ValueError('Expected the native four-dimensional binary allow mask')
    return mask.bool()


def accepted(case, text):
    if not text.strip() or '\ufffd' in text or any(ord(c) < 32 and c not in '\n\r\t' for c in text):
        return False
    if case.get('expected'):
        numeric = bool(re.fullmatch(r'-?\d+', case['expected']))
        pattern = (r'(?<![\d.])' + re.escape(case['expected']) + r'(?![\d.])') if numeric else (r'\b' + re.escape(case['expected']) + r'\b')
        return bool(re.search(pattern, text, re.I))
    if case['id'] == 'code':
        match = re.search(r'```(?:python)?\s*\n(.*?)```', text, re.S)
        try:
            tree = ast.parse(match.group(1) if match else text.strip())
        except SyntaxError:
            return False
        return any(isinstance(n, ast.FunctionDef) and n.name == 'add' for n in ast.walk(tree))
    return bool(re.search(r'librar|books', text, re.I)) and len(text.split()) >= 5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpu', type=int, choices=[0,1,2,3], default=0)
    ap.add_argument('--mode', choices=['native-sdpa', 'flowblock-bool-sdpa'], required=True)
    ap.add_argument('--attempt', required=True)
    ap.add_argument('--profile', choices=['on-low', 'off-high', 'on-default'], default='on-low')
    ap.add_argument('--approved-mask-diagnostic', action='store_true')
    ap.add_argument('--checkpoint-rope', action='store_true', help='Restore declared checkpoint RoPE fields after dependency config migration; isolated diagnostic only')
    ap.add_argument('--length',type=int,choices=[128,512],default=128,help='Diagnostic length only; formal P3 remains128')
    a = ap.parse_args()
    if a.mode == 'flowblock-bool-sdpa' and not a.approved_mask_diagnostic:
        ap.error('Explicit user authorization is required for mask-semantic changes')
    if not re.fullmatch(r'[A-Za-z0-9_-]+', a.attempt):
        ap.error('Invalid attempt name')
    p = Path('/root/lkd/dLLM-dVLM-Phenomena')
    lockdir=p/'outputs/p3/attention_diagnostics'
    lockdir.mkdir(parents=True,exist_ok=True)
    gpu_lock=(lockdir/f'gpu{a.gpu}.lock').open('a')
    fcntl.flock(gpu_lock.fileno(),fcntl.LOCK_EX)
    root = p / 'outputs/p3/attention_diagnostics' / a.attempt
    root.mkdir(parents=True, exist_ok=False)
    wait_gpu(a.gpu)
    os.environ['CUDA_VISIBLE_DEVICES'] = str(a.gpu)
    import torch
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    cp = p / 'Models/LLaDA2.1-mini'
    config = AutoConfig.from_pretrained(str(cp), trust_remote_code=True, local_files_only=True)
    rope_before=dict(config.rope_parameters)
    raw_config=json.loads((cp/'config.json').read_text())
    if a.checkpoint_rope:
        config.rope_parameters={**config.rope_parameters,'rope_theta':raw_config['rope_theta'],
            'partial_rotary_factor':raw_config['partial_rotary_factor']}
    cls = get_class_from_dynamic_module(config.auto_map['AutoModelForCausalLM'], str(cp), local_files_only=True)
    module = sys.modules[cls.__module__]
    maskfn = module.create_bidirectional_mask
    params = inspect.signature(maskfn).parameters
    def mask_compat(*args, **kw):
        if 'inputs_embeds' in kw and 'input_embeds' in params:
            kw['input_embeds'] = kw.pop('inputs_embeds')
        if a.mode == 'flowblock-bool-sdpa' and kw.get('attention_mask') is not None:
            kw['attention_mask'] = binary_allow_mask(kw['attention_mask'])
        return maskfn(*args, **kw)
    module.create_bidirectional_mask = mask_compat
    model = AutoModelForCausalLM.from_pretrained(str(cp), config=config, trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa', device_map={'': 'cuda:0'})
    model.eval()
    model.config.use_cache = False
    tok = AutoTokenizer.from_pretrained(str(cp), trust_remote_code=True, local_files_only=True)
    sampler = inspect.unwrap(model.generate)
    write(root / 'environment.json', dict(mode=a.mode, gpu=a.gpu, python=sys.version, executable=sys.executable,
        prefix=sys.prefix, torch=torch.__version__, transformers=transformers.__version__,
        checkpoint_rope_restored=a.checkpoint_rope,rope_before=rope_before,rope_after=dict(config.rope_parameters),
        sampler_sha256=sha(inspect.getsourcefile(sampler)), diagnostic_sha256=sha(__file__),
        checkpoint_pin=json.loads((p/'outputs/p3/LLaDA2.1-mini.pin.json').read_text()),
        reference_commit='8f730a2173140792a4324736efdcba27a2bdee75',
        interpretation='Separate compatibility diagnostic, not the unmodified native P3 baseline; no formal experiments.'))
    masks = []
    def observe(mod, args, kw):
        m = kw.get('attention_mask')
        if m is not None and len(masks) < 8:
            masks.append(dict(dtype=str(m.dtype), shape=list(m.shape), minimum=float(m.min()), maximum=float(m.max()),
                disallowed=bool((~m).any()) if m.dtype == torch.bool else bool((m < -.5).any())))
    hook = model.model.layers[0].attention.register_forward_pre_hook(observe, with_kwargs=True)
    cases = [dict(id='arithmetic', prompt='Calculate 1+5-28*0.5-200. Return the numeric answer.', expected='-208'),
        dict(id='add', prompt='What is 17 plus 25? Return the number.', expected='42'),
        dict(id='multiply', prompt='What is 9 times 8? Return the number.', expected='72'),
        dict(id='qa', prompt='Name the capital city of France.', expected='Paris'),
        dict(id='code', prompt='Write only Python code defining add(a, b) which returns a + b.'),
        dict(id='summary', prompt='Summarize: A village library opened on Monday. Volunteers donated two hundred books. The library is free for residents.')]
    cond = dict(gen_length=a.length, block_length=32, temperature=0., eos_early_stop=True, threshold=.7,
        editing_threshold=.5, max_post_steps=0)
    if a.profile == 'off-high':
        cond.update(threshold=.95, editing_threshold=1., max_post_steps=16)
    elif a.profile == 'on-default':
        cond.update(max_post_steps=16)
    rows = []
    try:
        for case in cases:
            ids = tok.apply_chat_template([dict(role='user', content=case['prompt'])], add_generation_prompt=True,
                tokenize=True, return_tensors='pt')
            ids = (ids['input_ids'] if hasattr(ids, 'keys') else ids).to(model.device)
            pair = []
            for traced in [False, True]:
                state = NativeTrace('p3')
                forward = model.forward
                def counted(*args, **kw):
                    state.forward()
                    return forward(*args, **kw)
                model.forward = counted
                seed()
                start = time.perf_counter()
                try:
                    with torch.no_grad():
                        if traced:
                            with state:
                                out = model.generate(inputs=ids, **cond)
                        else:
                            out = model.generate(inputs=ids, **cond)
                    torch.cuda.synchronize()
                finally:
                    model.forward = forward
                pair.append(dict(ids=out[0].tolist(), nfe=state.nfe, seconds=time.perf_counter()-start,
                    trace=state.rows if traced else None))
            text = tok.decode(pair[0]['ids'], skip_special_tokens=True)
            row = dict(**case, prompt_ids=ids[0].tolist(), text=text, passed=accepted(case, text),
                ids_equal=pair[0]['ids']==pair[1]['ids'], nfe_equal=pair[0]['nfe']==pair[1]['nfe'], runs=pair)
            rows.append(row)
            write(root/'io_gate.json', dict(samples=rows, attention_masks=masks, generation=cond, final=False))
            print(json.dumps({k:row[k] for k in ['id','text','passed','ids_equal','nfe_equal']}, ensure_ascii=False), flush=True)
        write(root/'io_gate.json', dict(samples=rows, attention_masks=masks, generation=cond, final=True,
            passed=all(x['passed'] and x['ids_equal'] and x['nfe_equal'] for x in rows),
            limitation='Six smoke cases are not proof of reliable semantic quality; manual review and validation20 remain required.'))
    except Exception as e:
        write(root/'failed.json', dict(error=repr(e), samples_completed=len(rows), attention_masks=masks))
        raise
    finally:
        hook.remove()


if __name__ == '__main__':
    main()
