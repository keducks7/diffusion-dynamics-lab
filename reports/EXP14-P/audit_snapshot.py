"""Audit preserved EXP14-P stage snapshots using only recorded branch data."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('snapshot', type=Path, nargs='+')
parser.add_argument('--require-complete', action='store_true')
args = parser.parse_args()
root = Path(__file__).resolve().parent
panel = json.loads((root / 'frozen_panel.json').read_text())
cases = {case['image_id']: case for case in panel['cases']}
summary = []
for path in args.snapshot:
    data = path.read_bytes()
    if data and not data.endswith(b'\n'):
        raise ValueError(f'Unterminated line in {path}')
    counts = Counter()
    branches = set()
    d_e = {}
    for line in data.splitlines():
        row = json.loads(line)
        case = cases[row['image_id']]
        branch = (row['image_id'], row['phase'], row['arm'], row.get('condition'), row.get('seed'))
        assert branch not in branches and case['split'] == row['split']
        branches.add(branch)
        prefix = (row['phase'], row['split'], row['arm'])
        counts[prefix + (row['status'],)] += 1
        if row['phase'] == 'p1' and row['arm'] in ('D', 'E'):
            d_e.setdefault(row['image_id'], {})[row['arm']] = row
        if row['status'] == 'ARCHIVE_NATIVE':
            assert row['ids'] == case['ids'] and row['total_nfe'] == case['native_nfe']
        if row['status'] != 'MEASURED':
            continue
        trace = row['trace']
        assert row['nfe'] == len(trace) and row['mask_count'] == 0
        assert len(row['ids']) == row['visible_tokens'] == row['eot']
        assert row['exact_original'] == (row['ids'] == case['ids'])
        counts[prefix + ('Exact IDs',)] += int(row['exact_original'])
        counts[prefix + ('Actual Forward',)] += row['nfe']
        for index, event in enumerate(trace):
            writes = dict(event['writes'])
            assert len(writes) == len(event['writes'])
            assert all(j // 32 == event['block'] for j in writes)
            for sample in event['samples']:
                if sample['sampled'] != sample['native']:
                    counts[prefix + ('Sampled non-native',)] += 1
                    counts[prefix + ('Committed non-native sample',)] += int(
                        writes.get(sample['position']) == sample['sampled']
                    )
            next_ids = event['before'].copy()
            for j, token in writes.items():
                next_ids[j] = token
            if index + 1 < len(trace):
                assert trace[index + 1]['before'] == next_ids
            else:
                assert next_ids[:row['eot']] == row['ids']
    for pair in d_e.values():
        if 'D' in pair and 'E' in pair:
            assert pair['D']['prompt'] == pair['E']['prompt']
            assert pair['D']['visual_tokens'] == pair['E']['visual_tokens']
            assert pair['D']['prefill_sha'] != pair['E']['prefill_sha']
    if args.require_complete:
        phase, split, *_ = path.stem.split('_')
        expected = set()
        for ident, case in cases.items():
            if case['split'] != split or (phase == 'p2' and case['block'] is None):
                continue
            expected.add((ident, phase, 'A', None, None))
            if phase == 'p1':
                expected.update((ident, phase, arm, None, None) for arm in ('B', 'D', 'E', 'F'))
                if case['deletion'] is not None:
                    expected.add((ident, phase, 'C', None, None))
            else:
                expected.update((ident, phase, arm, 'sample', seed)
                                for arm in ('B', 'C') for seed in (14141,14143,14147))
                if split == 'dev':
                    expected.update((ident, phase, 'D', condition, 14141)
                                    for condition in ('target', 'ordinary'))
        assert branches == expected, (path, expected-branches, branches-expected)
    summary.append({
        'path': str(path),
        'sha256': hashlib.sha256(data).hexdigest(),
        'count': len(branches),
        'metrics': {'.'.join(key): value for key, value in sorted(counts.items())},
    })
print(json.dumps(summary, ensure_ascii=False, indent=2))
