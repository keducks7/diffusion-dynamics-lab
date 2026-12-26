"""Offline EXP32 re-evaluation of the frozen visual-prefix response archive."""
import csv
import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path
import re
from statistics import mean, median
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARCHIVE = ROOT / 'reports/resource_changes/visual_prefix_20261117/heartbeats/1795007131/analysis'
sys.path.insert(0, str(ROOT / 'reports/EXP24'))
from threshold500 import EOT, MASK, WORD, lexical

CONDITIONS = ['full_nocache', 'full_prefix', 'block32_nocache', 'block32_prefix']
PAIR_MODES = [(CONDITIONS[i], CONDITIONS[j]) for i, j in [(0, 1), (2, 3), (0, 2), (1, 3)]]
ANSWER = re.compile(r'^\s*(?:final\s+)?answer\s*:\s*(.+?)\s*$', re.I)
BARE = re.compile(r'^\s*\(?([A-Z])\)?[.)]?\s*$', re.I)
LETTER_AND_TEXT = re.compile(r'^\(?([A-Z])(?:[.)]|:)\s+(.+)$', re.I)
LEVELS = ('R1', 'R2', 'R3')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def csv_write(name, rows):
    with (HERE / name).open('w', newline='') as stream:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def lexical_detail(text, ids):
    result = lexical(text, ids)
    groups = []
    previous = 0
    for match in WORD.finditer(text):
        gap = text[previous:match.start()]
        if not groups or any(not ch.isspace() or ch in '\n\r' for ch in gap):
            groups.append([])
        groups[-1].append(match.group().casefold())
        previous = match.end()
    ones, twos = 0, 0
    for group in groups:
        ones += sum(a == b for a, b in zip(group, group[1:]))
        # Count all windows matching the historical rule.
        for period in range(2, min(16, len(group) // 2) + 1):
            for i in range(len(group) - 2 * period + 1):
                unit = group[i:i+period]
                twos += len(set(unit)) > 1 and unit == group[i+period:i+2*period]
    assert result['R1'] == bool(ones) and result['R2'] == bool(twos)
    return dict(result, R1_evaluable=any(len(g) >= 2 for g in groups),
                R2_evaluable=any(len(g) >= 4 for g in groups), R1_hits=ones, R2_hits=twos,
                R3_hits=sum(r['occurrences'] - 1 for r in result['repeated_sentences']))


def normalize_option(text):
    return ' '.join(text.casefold().strip(' .:*"\'').split())


def labeled_option(line, choices):
    choice = ANSWER.fullmatch(line.replace('**', '').strip())
    if not choice:
        return None
    value = choice.group(1)
    letter = BARE.fullmatch(value)
    if letter:
        return letter.group(1).upper()
    combined = LETTER_AND_TEXT.fullmatch(value)
    if combined:
        letter, tail = combined.groups()
        index = ord(letter.upper()) - ord('A')
        if index < len(choices) and normalize_option(tail) == normalize_option(choices[index]):
            return letter.upper()
        return None
    options = [chr(ord('A')+i) for i,c in enumerate(choices)
               if normalize_option(value) == normalize_option(c)]
    return options[0] if len(options) == 1 else None


def score(task, row):
    if task != 'scienceqa':
        return 'JUDGE_MISSING', None, None, None, None
    p = row['problem']
    gold = p['answer'].upper()
    assert gold in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'[:len(p['choices'])]
    last = row['scoring_text'].strip().splitlines()
    explicit = [value for line in last if (value := labeled_option(line, p['choices']))]
    terminal = labeled_option(last[-1], p['choices']) if last else None
    bare = BARE.fullmatch(last[0]) if len(last) == 1 else None
    raw = int(row['scoring_text'].strip().lower() == gold.lower())
    if len(set(explicit)) > 1:
        return 'AMBIGUOUS_EXPLICIT_LABELS', None, gold, None, raw
    prediction = terminal or (bare.group(1).upper() if bare else None)
    if not prediction:
        return 'NO_PARSEABLE_TERMINAL_ANSWER', None, gold, None, raw
    if prediction not in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'[:len(p['choices'])]:
        return 'OUT_OF_RANGE', prediction, gold, None, raw
    return 'SCORED_TERMINAL_LABEL', prediction, gold, int(prediction == gold), raw


def flag(row, level):
    return ('POS' if row[level] else 'NEG') if row[level+'_evaluable'] else 'UNEVALUABLE'


def metric_group(rows):
    out = {}
    for level in LEVELS:
        out.update({level+'_eval':sum(r[level+'_evaluable'] for r in rows),
                    level+'_pos':sum(r[level] for r in rows),
                    level+'_hits':sum(r[level+'_hits'] for r in rows)})
    return out


def evaluate():
    rows = {}
    stems = []
    for task, n in [('scienceqa',500), ('llavabench',60)]:
        for condition in CONDITIONS:
            path = ARCHIVE / f'{task}_{condition}_responses.jsonl'
            blob = path.read_bytes()
            audit = json.loads((ARCHIVE / f'{task}_{condition}_audit.json').read_text())
            assert audit['passed'] and digest(blob) == audit['response_sha256']
            objects = [json.loads(line) for line in blob.splitlines()]
            assert audit['n'] == len(objects) == len({x['pid'] for x in objects}) == n
            for r in objects:
                assert r['task'] == task and r['condition']['name'] == condition
                assert r['visibility'] == 'prefix_current' and r['extra_validation_nfe'] == 0
                assert digest(r['prompt'].encode()) == r['prompt_sha256']
                assert r['source_sha256'] == audit['sources'][r['pid']]
                assert r['nfe'] <= r['condition']['steps'] and MASK not in r['ids'] and EOT not in r['ids']
                if r['eos_found']:
                    assert r['full_ids'][:r['eos_position']] == r['ids']
                    assert r['full_ids'][r['eos_position']] == EOT
                metrics = lexical_detail(r['text'], r['ids'])
                tag, guess, gold, correct, plain = score(task, r)
                rows[task,condition,r['pid']] = dict(
                    task=task,condition=condition,pid=r['pid'],category=r['category'],
                    image_id=r['image_id'],image_sha=r['input_image_sha256'],prompt_sha=r['prompt_sha256'],
                    answer=r['text'], question=r['problem']['question'], choices=r['problem']['choices'],
                    reference=r['problem']['reference_answer'], L=r['condition']['length'],
                    B=r['condition']['block'], S=r['condition']['steps'],nfe=r['nfe'],seconds=r['seconds'],
                    effective_tokens=len(r['ids']),source_sha=r['source_sha256'],
                    archive=str(path.relative_to(ROOT)),eos_position=r['eos_position'],
                    score_status=tag,predicted_option=guess,gold_option=gold,correct=correct,
                    raw_token_arr=r['token_metrics']['arr_with_layout'],
                    content_token_arr=r['token_metrics']['arr'],
                    raw_token_max_run=r['token_metrics']['mrl_with_layout'],
                    content_token_max_run=r['token_metrics']['mrl'],
                    lmms_v033_raw_exact_match=plain,fragment_R3=r['content_metrics']['R3'], **metrics)
            stems.append((task,condition))
    return rows, stems


def groups(archived, stems):
    summary, relation = [], []
    for task, condition in stems:
        total = [r for (t,c,_),r in archived.items() if (t,c)==(task,condition)]
        populations = [('all',total)]
        if task == 'llavabench':
            populations.extend((c,[r for r in total if r['category']==c])
                               for c in ('conv','complex','detail'))
            populations.append(('conv+complex',[r for r in total if r['category']!='detail']))
        for subgroup, rows in populations:
            correct = [r['correct'] for r in rows if r['correct'] is not None]
            summary.append(dict(task=task,condition=condition,subgroup=subgroup,n=len(rows),
                distinct_images=len({r['image_sha'] for r in rows}),L=rows[0]['L'],B=rows[0]['B'],S=rows[0]['S'],
                **metric_group(rows),historical_fragment_R3=sum(r['fragment_R3'] for r in rows),
                score_n=len(correct),correct=sum(correct) if correct else None,
                raw_exact_match=sum(r['lmms_v033_raw_exact_match'] for r in rows) if task=='scienceqa' else None,
                mean_nfe=mean(r['nfe'] for r in rows),nfe_total=sum(r['nfe'] for r in rows),
                mean_seconds=mean(r['seconds'] for r in rows), median_seconds=median(r['seconds'] for r in rows),
                raw_token_ARR_pct=100*mean(r['raw_token_arr'] for r in rows),
                content_token_ARR_pct=100*mean(r['content_token_arr'] for r in rows),
                raw_token_SRR_pct=100*mean(r['raw_token_max_run']>=2 for r in rows),
                content_token_SRR_pct=100*mean(r['content_token_max_run']>=2 for r in rows),
                mean_effective_tokens=mean(r['effective_tokens'] for r in rows)))
            for level in LEVELS:
                for label in ('POS','NEG','UNEVALUABLE'):
                    subset = [r for r in rows if flag(r,level)==label]
                    outcomes = [r['correct'] for r in subset if r['correct'] is not None]
                    relation.append(dict(task=task,condition=condition,subgroup=subgroup,level=level,
                         repetition=label,total=len(subset),scored=len(outcomes),
                         correct=sum(outcomes) if outcomes else None,
                         accuracy_scored=mean(outcomes) if outcomes else None))
    return summary, relation


def pairs(archived):
    summary, details = [], []
    for task in ('scienceqa','llavabench'):
        for first, second in PAIR_MODES:
            a = {pid:r for (t,c,pid),r in archived.items() if t==task and c==first}
            b = {pid:r for (t,c,pid),r in archived.items() if t==task and c==second}
            assert a.keys()==b.keys()
            all_pairs = [(r,b[pid]) for pid,r in a.items()]
            assert all((r['image_sha'],r['prompt_sha'],r['gold_option']) ==
                       (s['image_sha'],s['prompt_sha'],s['gold_option']) for r,s in all_pairs)
            subsets = [('all',all_pairs)]
            if task=='llavabench':
                subsets.extend((cat, [(r,s) for r,s in all_pairs if r['category']==cat])
                               for cat in ('conv','complex','detail'))
                subsets.append(('conv+complex', [(r,s) for r,s in all_pairs if r['category']!='detail']))
            for tag, population in subsets:
                for level in LEVELS:
                    flags = Counter(f'{flag(r,level)}_to_{flag(s,level)}' for r,s in population)
                    scored = [(r,s) for r,s in population if r['correct'] is not None and s['correct'] is not None]
                    specific = dict()
                    for first_flag, second_flag in itertools.product(('POS','NEG'), repeat=2):
                        hits = [(r,s) for r,s in scored if (flag(r,level),flag(s,level))==(first_flag,second_flag)]
                        name = f'{first_flag}_to_{second_flag}'
                        specific[name+'_joint_scored'] = len(hits)
                        specific[name+'_correct_gain'] = sum(s['correct']>r['correct'] for r,s in hits) if hits else None
                        specific[name+'_correct_loss'] = sum(s['correct']<r['correct'] for r,s in hits) if hits else None
                    summary.append(dict(task=task,from_condition=first,to_condition=second,subgroup=tag,level=level,
                        n_pairs=len(population),joint_evaluable=sum(r[level+'_evaluable'] and s[level+'_evaluable'] for r,s in population),
                        distinct_images=len({r['image_sha'] for r,s in population}),
                        **{f'{x}_to_{y}':flags[f'{x}_to_{y}'] for x,y in itertools.product(('POS','NEG','UNEVALUABLE'), repeat=2)},
                        joint_scored=len(scored),correct_first=sum(r['correct'] for r,s in scored) if scored else None,
                        correct_second=sum(s['correct'] for r,s in scored) if scored else None,
                        correct_gain=sum(s['correct']>r['correct'] for r,s in scored) if scored else None,
                        correct_loss=sum(s['correct']<r['correct'] for r,s in scored) if scored else None,
                        mean_nfe_delta=mean(s['nfe']-r['nfe'] for r,s in population),
                        mean_seconds_delta=mean(s['seconds']-r['seconds'] for r,s in population),
                        mean_token_delta=mean(s['effective_tokens']-r['effective_tokens'] for r,s in population),**specific))
                    if tag=='all':
                        for r,s in population:
                            details.append(dict(task=task,category=r['category'],pid=r['pid'],from_condition=first,
                                to_condition=second,level=level,from_rep=flag(r,level),to_rep=flag(s,level),
                                from_correct=r['correct'],to_correct=s['correct'],from_nfe=r['nfe'],to_nfe=s['nfe'],
                                from_seconds=r['seconds'],to_seconds=s['seconds']))
    return summary, details


if __name__=='__main__':
    indexed, conditions = evaluate()
    summary, relation = groups(indexed, conditions)
    paired, pair_detail = pairs(indexed)
    csv_write('repetition_and_cost.csv', summary)
    csv_write('repetition_vs_answer_quality.csv', relation)
    csv_write('paired_decoding_and_quality.csv', paired)
    csv_write('paired_items.csv', pair_detail)
    with (HERE/'item_audit.jsonl').open('w') as stream:
        for r in indexed.values():
            stream.write(json.dumps(r,ensure_ascii=False)+'\n')
    print(f'Validated {len(indexed)} archived responses from {len(conditions)} complete conditions.')
