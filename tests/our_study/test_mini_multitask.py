import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.our_study.prepare_mini_multitask import prepare
from experiments.our_study.run_mini_multitask import validate


class CrossTaskPreparation(unittest.TestCase):
    def test_deterministic_freeze_and_no_reference_in_prompt(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            specs = [('nq-open/nq-open-validation.jsonl', 'question'),
                     ('gsm8k/test.jsonl', 'question'), ('mbpp/mbpp.jsonl', 'text'),
                     ('Xsum/dev.jsonl', 'dialogue')]
            for relative, field in specs:
                p = base / relative
                p.parent.mkdir(parents=True, exist_ok=True)
                rows = [{field: 'Input '+str(i), 'answer': ['PRIVATE_GOLD'], 'task_id': i+11,
                         'code': 'PRIVATE_GOLD', 'test_list': [], 'summary': 'PRIVATE_GOLD'} for i in range(40)]
                rows.append({field: float('nan')})
                p.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            first = prepare(base, base/'frozen1')
            second = prepare(base, base/'frozen2')
            self.assertEqual(first, second)
            samples = [json.loads(l) for l in (base/'frozen1/samples.jsonl').read_text().splitlines()]
            self.assertEqual(len(samples), 128)
            self.assertEqual(len({s['id'] for s in samples}), 128)
            self.assertTrue(all('PRIVATE_GOLD' not in s['prompt'] for s in samples))
            self.assertEqual(hashlib.sha256((base/'frozen1/samples.jsonl').read_bytes()).hexdigest(), first['samples_sha256'])
            with self.assertRaises(FileExistsError):
                prepare(base, base/'frozen1')

    def test_binding_and_protocol_rejected_before_cuda(self):
        c = dict(gpu_index=3, gpu_uuid='GPU-test', n_samples=128, seed=0, thresholds=[.7,.95],
                 gen_length=128, block_length=32, temperature=0., editing_threshold=.5,
                 max_post_steps=16, cache=False)
        with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES':'GPU-other'}):
            with self.assertRaises(ValueError):validate(c)
        with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES':'GPU-test'}):
            self.assertEqual(validate(c), c)
            for key, value in [('cache',True), ('block_length',128), ('thresholds',[.95]), ('n_samples',100)]:
                changed = copy.deepcopy(c);changed[key] = value
                with self.assertRaises(ValueError):validate(changed)


if __name__ == '__main__':
    unittest.main()
