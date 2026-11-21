"""Freeze a small cross-task set from existing local data; no model inference."""
import argparse
import hashlib
import json
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[2]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def prepare(source, out, per_task=32, seed=20261030):
    if out.exists():
        raise FileExistsError('Refuse to replace frozen samples')
    specifications = [
        ('qa', 'nq-open/nq-open-validation.jsonl', 'question'),
        ('math', 'gsm8k/test.jsonl', 'question'),
        ('code', 'mbpp/mbpp.jsonl', 'text'),
        ('summary', 'Xsum/dev.jsonl', 'dialogue'),
    ]
    samples, selections = [], []
    for task, relative, field in specifications:
        path = source / relative
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        eligible, seen = [], set()
        for index, row in enumerate(rows):
            value = row.get(field, '')
            text = value.strip() if isinstance(value, str) else ''
            # Input-only bounds: preserve complete documents, never truncate or filter outputs.
            if not text or text in seen or (task == 'summary' and len(text) > 6000):
                continue
            if task == 'code' and not 11 <= int(row['task_id']) <= 510:
                continue
            seen.add(text)
            eligible.append((index, row, text))
        chosen = random.Random(seed).sample(eligible, per_task)
        for index, row, text in chosen:
            if task == 'qa':
                prompt = 'Answer the question and briefly explain your answer.\n\nQuestion: ' + text
                reference = row['answer']
            elif task == 'math':
                prompt = 'Solve the problem step by step and state the final numeric answer.\n\n' + text
                reference = row['answer']
            elif task == 'code':
                prompt = 'Write a Python solution for the task. Return the code.\n\n' + text
                reference = {'code': row['code'], 'tests': row['test_list']}
            else:
                prompt = 'Summarize the following article in a short paragraph.\n\n' + text
                reference = row['summary']
            samples.append({'id': f'{task}-{index:05d}', 'task': task, 'source_index': index,
                            'source_path': str(path), 'prompt': prompt, 'reference': reference})
        selections.append({'task': task, 'source': str(path), 'source_sha256': sha(path),
                           'source_rows': len(rows), 'eligible_unique_inputs': len(eligible),
                           'selected_indices': [i for i, _, _ in chosen]})
    out.mkdir(parents=True)
    p = out / 'samples.jsonl'
    p.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in samples))
    manifest = {'seed': seed, 'per_task': per_task, 'total': len(samples),
                'samples_sha256': sha(p), 'selections': selections,
                'policy': 'Inputs frozen before generation; references never passed to model. '
                          'XSum full documents <=6000 characters; MBPP task IDs 11..510. '
                          'This is a custom subset, not an official benchmark score.'}
    (out / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    return manifest


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--source', default='/root/zhj/ace-dllm/data')
    a.add_argument('--out', default='data/our_study/mini_multitask')
    args = a.parse_args()
    print(json.dumps(prepare(Path(args.source), ROOT / args.out), ensure_ascii=False))
