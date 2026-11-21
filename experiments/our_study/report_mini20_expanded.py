"""Read saved Mini2.0 large-study outputs on CPU; never generate or execute code."""
import csv
import io
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
CONDITIONS = ('official_auto', 'native_eager')
TASKS = {'writingprompts500': {'story': 500},
         'multitask400': {'qa': 100, 'math': 100, 'code': 100, 'summary': 100}}
REFUSAL_PHRASES = ("can't assist with that request", "cannot assist with that request",
                   "can't help with that request", "cannot help with that request")


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else {}


def read_rows(path):
    # A concurrent writer can leave its final line unfinished; never count it.
    if not path.exists():
        return []
    data = path.read_bytes()
    lines = data.splitlines(keepends=True)
    return [json.loads(line) for line in lines if line.endswith(b'\n') and line.strip()]


def refused(row):
    return any(p in row['text'].lower() for p in REFUSAL_PHRASES)


def analyzable(row):
    return row['content_valid'] and not refused(row)


def summarize(rows, planned):
    valid = [r for r in rows if analyzable(r)]
    result = dict(planned_n=planned, completed_n=len(rows), analyzable_n=len(valid),
                  refusal_heuristic_n=sum(refused(r) for r in rows),
                  invalid_n=sum(not r['content_valid'] for r in rows),
                  code_n=sum(r['task'] == 'code' for r in rows),
                  ast_parseable_n=sum(r['validity'].get('code', {}).get('parseable', False) for r in rows),
                  nontrivial_function_body_n=sum(r['validity'].get('code', {}).get('nontrivial_function_body', False) for r in rows),
                  cap_reached_or_exceeded_n=sum(r['validity']['cap_reached'] for r in rows),
                  native_length_overshoot_n=sum(r['effective_token_length'] > r['generation']['gen_length'] for r in rows),
                  early_eos_n=sum(r['early_eos'] for r in rows),
                  eos_present_n=sum(r['first_terminator_position'] is not None for r in rows),
                  clarification_phrase_n=sum(r['validity'].get('clarification_phrase', False) for r in rows))
    for key, field in [('length_mean', 'effective_token_length'), ('forward_mean', 'actual_forwards')]:
        result[key] = mean(r[field] for r in rows) if rows else None
    result['maximum_effective_length'] = max((r['effective_token_length'] for r in rows), default=None)
    for level in ('word', 'token'):
        for label, key in [('ARR', 'arr'), ('Distinct1', 'distinct_1'), ('Distinct2', 'distinct_2'), ('seqrep4', 'seq_rep_4')]:
            result[level + '_' + label] = mean(r[level + '_level'][key] for r in valid) if valid else None
        n = sum(r[level + '_level']['n_runs'] > 0 for r in valid)
        result[level + '_repeating_n'] = n
        result[level + '_SRR'] = n / len(valid) if valid else None
        result[level + '_MRL_max'] = max((r[level + '_level']['mrl'] for r in valid), default=None)
        result[level + '_zero_srr_upper95'] = 1 - .05 ** (1 / len(valid)) if valid and n == 0 else None
        # Completed-output denominator retained independently, including refusals.
        result[level + '_ARR_all_completed'] = mean(r[level + '_level']['arr'] for r in rows) if rows else None
        result[level + '_SRR_all_completed'] = mean(r[level + '_level']['n_runs'] > 0 for r in rows) if rows else None
    result['exact_sentence_repeat_candidates_n'] = sum(bool(r['sentence_level']['repeated_sentences']) for r in valid)
    return result


def pairing(left, right):
    ids = sorted(set(left) & set(right))
    valid_ids = [i for i in ids if analyzable(left[i]) and analyzable(right[i])]
    result = dict(shared_completed_n=len(ids), shared_analyzable_n=len(valid_ids),
                  raw_ids_equal_n=sum(left[i]['raw_ids'] == right[i]['raw_ids'] for i in ids),
                  pairs_differing_in_validity_n=sum(analyzable(left[i]) != analyzable(right[i]) for i in ids))
    for level in ('word', 'token'):
        table = {'neither': 0, 'auto_only': 0, 'eager_only': 0, 'both': 0}
        for i in valid_ids:
            a = left[i][level + '_level']['n_runs'] > 0
            b = right[i][level + '_level']['n_runs'] > 0
            table['both' if a and b else 'auto_only' if a else 'eager_only' if b else 'neither'] += 1
        result[level + '_adjacent_transitions'] = table
    result['eager_minus_auto_length_mean'] = mean(right[i]['effective_token_length'] - left[i]['effective_token_length'] for i in ids) if ids else None
    result['eager_minus_auto_forward_mean'] = mean(right[i]['actual_forwards'] - left[i]['actual_forwards'] for i in ids) if ids else None
    return result


def fmt(value, percent=False):
    return 'N/A' if value is None else f'{value:.2%}' if percent else f'{value:.2f}'


def main():
    out = ROOT / 'reports/a800_mini20_expanded_gpu3'
    out.mkdir(parents=True, exist_ok=True)
    config = read_json(ROOT / 'configs/our_study/a800_mini20_expanded_gpu3.json')
    sources = {}
    for d in config['datasets']:
        sources[d['name']] = {r['id']: r for r in read_rows(ROOT / d['samples'])}
        assert len(sources[d['name']]) == d['n_samples']
    stats = dict(status='incomplete', planned_observations=1800, completed_observations=0,
                 planned_calls=1828, completed_calls=0, latency_measured=False, datasets={})
    cases, csv_rows, states = {}, [], []
    lines = ['# Mini2.0大样本原生后端实验', '',
             '固定900个独立输入、两个原生后端，共1800观察＋28验证＝1828调用。故事500，问答/数学/代码/摘要各100。与旧诊断及不同模型环境分别报告。900输入中228与GPU4小规模实验重叠，不跨实验重复累计独立样本。', '',
             'L512/B32/steps32（每块原生预算）/threshold0.7/temp0/seed0/native EOS/Cache关闭。无editing参数、无外部遮罩干预、不测时延。', '',
             '| 数据/任务 | 后端 | 完成/计划 | 可分析n | 拒答/无效 | Word ARR | Word SRR | Token SRR | Word MRL最大 | 长度均值 | Forward均值 |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for dataset, tasks in TASKS.items():
        cases[dataset], ds = {}, {'conditions': {}, 'paired': {}}
        for condition in CONDITIONS:
            folder = ROOT / 'results/a800_mini20_expanded_gpu3' / dataset / condition
            meta = read_json(folder / 'run_meta.json')
            rows = read_rows(folder / 'outputs.jsonl')
            observed = [r for r in rows if r['phase'] == 'observation']
            assert len({r['id'] for r in observed}) == len(observed), 'Duplicate observations'
            assert all(r['seconds'] is None for r in rows), 'Unexpected latency data'
            for r in rows:
                expected = r['prompt_token_ids'] + r['raw_ids'] if r['native_return_includes_prompt'] else r['raw_ids']
                assert r['native_output_ids'] == expected, 'Native return contract mismatch'
                assert r['condition'] == condition and r['seed'] == 0
            for r in observed:
                assert r['id'] in sources[dataset] and r['prompt'] == sources[dataset][r['id']]['prompt']
                assert r['task'] == sources[dataset][r['id']].get('task', 'story')
            cases[dataset][condition] = {r['id']: r for r in observed}
            state = {k: meta.get(k) for k in ('status', 'attention_implementation', 'quality_gate_passed', 'same_seed_equal', 'direct_native_equal', 'native_checks', 'error')}
            state['status'] = state['status'] or 'not_started'
            checks = [r for r in rows if r['phase'] != 'observation']
            state.update(completed_calls=len(rows), completed_observations=len(observed), validation_calls=len(checks), tasks={})
            stats['completed_calls'] += len(rows)
            stats['completed_observations'] += len(observed)
            for task, planned in tasks.items():
                rr = [r for r in observed if r['task'] == task]
                assert len(rr) <= planned
                summary = summarize(rr, planned)
                state['tasks'][task] = summary
                csv_rows.append(dict(dataset=dataset, task=task, condition=condition, status=state['status'], **summary))
                lines.append(f"| {dataset}/{task} | {condition} | {len(rr)}/{planned} | {summary['analyzable_n']} | {summary['refusal_heuristic_n']}/{summary['invalid_n']} | {fmt(summary['word_ARR'], True)} | {fmt(summary['word_SRR'], True)} | {fmt(summary['token_SRR'], True)} | {fmt(summary['word_MRL_max'])} | {fmt(summary['length_mean'])} | {fmt(summary['forward_mean'])} |")
            ds['conditions'][condition] = state
            states.append(state)
        for task in tasks:
            ds['paired'][task] = pairing(*[{i: r for i, r in cases[dataset][c].items() if r['task'] == task} for c in CONDITIONS])
        stats['datasets'][dataset] = ds
    if (stats['completed_observations'] == 1800 and stats['completed_calls'] == 1828
            and all(s['status'] == 'complete' and s['quality_gate_passed'] and s['same_seed_equal']
                    and s['direct_native_equal'] and len(s['native_checks']) == 3 and s['validation_calls'] == 7 for s in states)):
        stats['status'] = 'complete'
    elif any(s['status'] == 'failed' for s in states):
        stats['status'] = 'failed'
    lines[2:2] = [f"状态：{stats['status']}；保存观察{stats['completed_observations']}/1800，含验证调用{stats['completed_calls']}/1828。部分数据不得当作全批结论。", '']
    lines += ['', '## 验证、配对与失败状态', '', '同id的后端配对只在共同保存样本上计算，重复转换只在共同可分析样本上计算；不是两倍独立样本，也不是模型能力排名。']
    for dataset, ds in stats['datasets'].items():
        for c, state in ds['conditions'].items():
            lines += ['', f"- {dataset}/{c}：{state['status']}；同seed={state['same_seed_equal']}，直接原生等价={state['direct_native_equal']}，质量门槛={state['quality_gate_passed']}。" + (f" 错误：{state['error']}。" if state['error'] else '')]
        for task, p in ds['paired'].items():
            lines += ['', f"- {dataset}/{task}：共同完成{p['shared_completed_n']}，共同可分析{p['shared_analyzable_n']}，raw IDs相同{p['raw_ids_equal_n']}；Word相邻重复转换{json.dumps(p['word_adjacent_transitions'], ensure_ascii=False)}。"]
    lines += ['', '## 长度、有效性及指标限制', '',
              '主要表排除结构无效与固定启发式拒答；二者独立计数，可能重叠，未自动合并为互斥类别。JSON/CSV同时保留全部完成样本上的原指标。低重复不等于任务正确，不删正常数字或代码格式以修改ARR。整句候选、seqrep4、Token/Word各指标单独保存。', '',
              '代码只作固定提取与AST/非trivial函数体代理，未执行生成代码，不报告功能通过率。问答、数学、摘要未作正式语义评分。Native EOS和长度超界保留；达到长度上限不证明完整作答。', '',
              '0/n只表示本批未检出该口径相邻重复；二项假设单侧95%上界为1−0.05^(1/n)，0/100约2.95%，0/500约0.60%。样本固定、单seed，不代表总体保证。']
    for dataset, ds in stats['datasets'].items():
        for c, state in ds['conditions'].items():
            for task, d in state['tasks'].items():
                lines += ['', f"- {dataset}/{task}/{c}：EOS {d['eos_present_n']}/{d['completed_n']}；达到/超过上限{d['cap_reached_or_exceeded_n']}，原生超长{d['native_length_overshoot_n']}，最大有效长度{d['maximum_effective_length']}；代码AST {d['ast_parseable_n']}/{d['code_n']}，非trivial函数体{d['nontrivial_function_body_n']}/{d['code_n']}；整句候选{d['exact_sentence_repeat_candidates_n']}/{d['analyzable_n']}。"]
    for p in sorted((out / 'figures').glob('*.png')):
        lines += ['', f'![Mini2.0大样本结果](figures/{p.name})']
    lines += ['', '## 可复核原文', '', '全体原文与原始指标见all_observation_cases.json。以下每任务分别选最长相邻词重复、最高seqrep4、固定顺序首条，去重展示，选择仅用于举例，不改变统计样本。']
    for dataset, tasks in TASKS.items():
        for task in tasks:
            for c in CONDITIONS:
                rr = [r for r in cases[dataset][c].values() if r['task'] == task]
                if not rr:
                    continue
                picked = [max(rr, key=lambda r: r['word_level']['mrl']), max(rr, key=lambda r: r['word_level']['seq_rep_4']), rr[0]]
                seen = set()
                for r in picked:
                    if r['id'] in seen:
                        continue
                    seen.add(r['id'])
                    lines += ['', f"### {dataset}/{task}/{c}/{r['id']}", '', f"Word MRL={r['word_level']['mrl']}；seqrep4={r['word_level']['seq_rep_4']:.4f}；有效长度={r['effective_token_length']}；Forward={r['actual_forwards']}。", '', '输出：', '', '> ' + r['text'].replace('\n', '\n> ')]
    (out / 'statistics.json').write_text(json.dumps(stats, ensure_ascii=False, indent=2) + '\n')
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
    writer.writeheader()
    writer.writerows(csv_rows)
    (out / 'statistics.csv').write_text(stream.getvalue())
    (out / 'all_observation_cases.json').write_text(json.dumps(cases, ensure_ascii=False, indent=2) + '\n')
    (out / 'MINI20_EXPANDED_REPORT.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps({k: stats[k] for k in ('status', 'completed_observations', 'completed_calls')}))


if __name__ == '__main__':
    main()
