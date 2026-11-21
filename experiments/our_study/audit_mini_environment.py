"""CPU-only evidence for dependency, mask, tokenizer and checkpoint-key audits."""
import argparse
import ast
import hashlib
import importlib.metadata as md
import inspect
import json
from pathlib import Path
import platform
import sys


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--probe-only', action='store_true')
    a = ap.parse_args()
    cp, out = Path(a.checkpoint), Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    result = {'python': sys.version, 'platform': platform.platform(),
              'packages': {k: md.version(k) for k in ['torch', 'transformers', 'tokenizers', 'accelerate', 'huggingface-hub', 'safetensors']},
              'checkpoint_files': {p.name: sha(p) for p in cp.iterdir() if p.suffix in ['.json', '.py']},
              'scope': 'CPU semantic checks, not full checkpoint inference'}
    import torch
    try:
        from transformers import AutoConfig, AutoTokenizer
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        conf = AutoConfig.from_pretrained(cp, trust_remote_code=True, local_files_only=True)
        cls = get_class_from_dynamic_module(conf.auto_map['AutoModelForCausalLM'], str(cp), local_files_only=True)
        result['model_class_import'] = 'passed'
        if a.probe_only:
            return
        module = sys.modules[cls.__module__]
        native = module.create_bidirectional_mask
        result['mask_signature'] = str(inspect.signature(native))
        kwargs = dict(config=conf, attention_mask=torch.tensor([[[[1, 0], [1, 1]]]], dtype=torch.bfloat16))
        embeds = torch.zeros(1, 2, conf.hidden_size, dtype=torch.bfloat16)
        conf._attn_implementation = 'eager'
        kwargs['input_embeds' if 'input_embeds' in inspect.signature(native).parameters else 'inputs_embeds'] = embeds
        returned = native(**kwargs)
        result['four_dimensional_binary_mask_returned_unchanged'] = torch.equal(returned, kwargs['attention_mask'])
        query = torch.zeros(1, 1, 2, 2)
        key = query.clone()
        value = torch.eye(2).view(1, 1, 2, 2)
        from types import SimpleNamespace
        layer = SimpleNamespace(num_key_value_groups=1, training=False)
        _, weights = module.eager_attention_forward(layer, query, key, value, returned.float(), scaling=1.)
        additive = torch.zeros_like(returned, dtype=torch.float32).masked_fill(~returned.bool(), -torch.inf)
        _, fixed = module.eager_attention_forward(layer, query, key, value, additive, scaling=1.)
        result['mask_semantics'] = {
            'native_blocked_position_attention': float(weights[0, 0, 0, 1]),
            'explicit_additive_blocked_position_attention': float(fixed[0, 0, 0, 1]),
            'meaning': 'Synthetic blocked query/key pair; 0/1 additive bias is not hard exclusion. Not a full-model causal conclusion.'}
        tok = AutoTokenizer.from_pretrained(cp, trust_remote_code=True, local_files_only=True)
        messages = [{'role': 'user', 'content': 'Calculate 1+5-28*0.5-200=?'}]
        rendered = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        direct = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors='pt')
        ids = direct['input_ids'] if hasattr(direct, 'keys') else direct
        roundtrip = tok(rendered, add_special_tokens=False, return_tensors='pt')['input_ids']
        result['tokenizer'] = {'container_type': type(direct).__name__, 'rendered': rendered,
                               'ids': ids.tolist(), 'rendered_roundtrip_equal': torch.equal(ids, roundtrip),
                               'eos_id': tok.eos_token_id, 'mask_id': tok.mask_token_id}
        from accelerate import init_empty_weights
        with init_empty_weights():
            model = cls(conf)
        expected = {k: tuple(v.shape) for k, v in model.state_dict().items()}
        index = json.loads((cp / 'model.safetensors.index.json').read_text())['weight_map']
        from safetensors import safe_open
        actual = {}
        for shard in sorted(set(index.values())):
            with safe_open(str(cp / shard), framework='pt', device='cpu') as sf:
                for key in sf.keys():
                    actual[key] = tuple(sf.get_slice(key).get_shape())
        result['checkpoint_keys'] = {'expected': len(expected), 'actual': len(actual),
            'missing': sorted(set(expected) - set(actual)), 'unexpected': sorted(set(actual) - set(expected)),
            'shape_mismatches': {k: [expected[k], actual[k]] for k in expected.keys() & actual.keys() if expected[k] != actual[k]}}
    except Exception as exc:
        result['error'] = f'{type(exc).__name__}: {exc}'
        result.setdefault('model_class_import', 'failed')
    finally:
        result['cuda_initialized'] = torch.cuda.is_initialized()
        assert not result['cuda_initialized']
        (out / 'audit.json').write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
        print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
