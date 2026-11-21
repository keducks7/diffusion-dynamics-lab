"""Rebuild environment diagnostics from saved evidence, with no model loading."""
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
CONDITIONS = ['official_auto', 'native_eager', 'additive_mask_diagnostic']


def load(p):
    return json.loads(p.read_text()) if p.exists() else None


def main():
    out = ROOT / 'reports/mini_environment'
    out.mkdir(exist_ok=True, parents=True)
    pipeline = load(out / 'pipeline_status.json')
    audit = load(out / 'cpu_current_retry1/audit.json')
    declared = load(out / 'cpu_declared4571/audit.json')
    stats = {'status': 'incomplete', 'planned_diagnostic_outputs': 48, 'completed_diagnostic_outputs': 0,
             'planned_total_calls': 52, 'completed_total_calls': 0, 'conditions': {}, 'paired': {},
             'cpu_current': audit, 'cpu_declared4571': declared, 'pipeline': pipeline,
             'scope': 'Fixed diagnostic controls; separate from 2548 prior observations. No generated code execution.'}
    rows_by_condition = {}
    for condition in CONDITIONS:
        folder = ROOT / 'results/mini_environment' / condition
        meta = load(folder / 'run_meta.json')
        file = folder / 'outputs.jsonl'
        rows = [json.loads(s) for s in file.read_text().splitlines() if s.strip()] if file.exists() else []
        obs = [r for r in rows if r['phase'] == 'diagnostic']
        assert len({r['id'] for r in obs}) == len(obs)
        rows_by_condition[condition] = {r['id']: r for r in obs}
        stats['completed_diagnostic_outputs'] += len(obs)
        stats['completed_total_calls'] += len(rows)
        state = {'status': meta['status'] if meta else 'not_started', 'error': meta.get('error') if meta else None,
                 'backend': meta.get('attention_implementation') if meta else None, 'groups': {}}
        for label in ['simple_positive_control', 'historical_first4_per_task']:
            group = [r for r in obs if r['sample_set'] == label]
            if not group:
                state['groups'][label] = None
                continue
            valid = [r for r in group if r['content_valid']]
            d = {'completed_n': len(group), 'planned_n': 8, 'structurally_valid_n': len(valid),
                 'invalid_n': len(group) - len(valid), 'early_eos_n': sum(r['early_eos'] for r in group),
                 'length_mean': mean(r['effective_token_length'] for r in group),
                 'forward_mean': mean(r['actual_forwards'] for r in group),
                 'seconds_mean': mean(r['seconds'] for r in group),
                 'code_n': sum(r['task'] == 'code' for r in group),
                 'ast_parseable_n': sum(r.get('validity', {}).get('code', {}).get('parseable', False) for r in group),
                 'nontrivial_function_body_n': sum(r.get('validity', {}).get('code', {}).get('nontrivial_function_body', False) for r in group)}
            for level in ['word_level', 'token_level']:
                d[level] = None if not valid else {
                    'ARR_mean': mean(r[level]['arr'] for r in valid),
                    'SRR': mean(r[level]['n_runs'] > 0 for r in valid),
                    'MRL_max': max(r[level]['mrl'] for r in valid),
                    'distinct2_mean': mean(r[level]['distinct_2'] for r in valid),
                    'seqrep4_mean': mean(r[level]['seq_rep_4'] for r in valid)}
            state['groups'][label] = d
        stats['conditions'][condition] = state
    base = rows_by_condition['native_eager']
    for condition in ['official_auto', 'additive_mask_diagnostic']:
        other = rows_by_condition[condition]
        shared = sorted(set(base) & set(other))
        stats['paired'][condition] = {
            'shared_n': len(shared), 'raw_ids_equal_n': sum(base[k]['raw_ids'] == other[k]['raw_ids'] for k in shared),
            'prompt_ids_equal_n': sum(base[k]['prompt_token_ids'] == other[k]['prompt_token_ids'] for k in shared),
            'both_structurally_valid_n': sum(base[k]['content_valid'] and other[k]['content_valid'] for k in shared),
            'word_repeat_disappeared_n': sum(base[k]['word_level']['n_runs'] > 0 and other[k]['word_level']['n_runs'] == 0 for k in shared),
            'word_repeat_new_n': sum(base[k]['word_level']['n_runs'] == 0 and other[k]['word_level']['n_runs'] > 0 for k in shared)}
    if pipeline and pipeline['status'].startswith('finished'):
        stats['status'] = 'complete' if stats['completed_diagnostic_outputs'] == 48 and all(d['status'] == 'complete' for d in stats['conditions'].values()) else 'complete_with_failed_conditions'
    (out / 'statistics.json').write_text(json.dumps(stats, ensure_ascii=False, indent=2)+'\n')
    csv_rows = []
    for condition, state in stats['conditions'].items():
        for label, d in state['groups'].items():
            if d:
                for level in ['word_level', 'token_level']:
                    csv_rows.append(dict(condition=condition, sample_set=label, level=level,
                                         **{k: v for k, v in d.items() if k not in ['word_level', 'token_level']}, **(d[level] or {})))
    if csv_rows:
        with (out / 'statistics.csv').open('w') as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0])); writer.writeheader(); writer.writerows(csv_rows)
    lines = ['# Mini依赖、官方入口与遮罩语义核查', '',
             f"状态：{stats['status']}；固定题诊断输出{stats['completed_diagnostic_outputs']}/48，含复核/示例的总调用{stats['completed_total_calls']}/52。旧2548条原始观察保留，不能与本轮控制题混池。", '',
             '## CPU证据', '']
    if stats['status'] == 'complete':
        b = stats['conditions']['native_eager']['groups']['historical_first4_per_task']
        d = stats['conditions']['additive_mask_diagnostic']['groups']['historical_first4_per_task']
        summary = ['## 完成后的主要发现', '',
            '三组各16条固定题输出及全部52次调用已完成，三次首题同seed复核一致。默认SDPA和显式eager均有异常，故只换后端没有解决问题；4.57.1不能导入当前本地源码，因此没有该版本的完整GPU结果。', '',
            f"同为eager时，仅显式转换遮罩的历史8题诊断中，Word ARR由{b['word_level']['ARR_mean']:.2%}降至{d['word_level']['ARR_mean']:.2%}，MRL最大值由{b['word_level']['MRL_max']:.0f}降至{d['word_level']['MRL_max']:.0f}；但Word SRR仍为{b['word_level']['SRR']:.0%}→{d['word_level']['SRR']:.0%}。频率和严重度必须分开解释。平均有效长度{b['length_mean']:.2f}→{d['length_mean']:.2f}，该题组的强度下降并非伴随更短输出。", '',
            '逐题复核：简单square代码在原生两后端均无有效函数体，显式遮罩诊断产生return x * x；三道简单代码AST/函数体代理由2/3变为3/3。历史四道代码中仍仅1/4可AST解析，且语法可解析不代表功能正确（例如最长公共前缀输出含未定义变量nots）。四篇历史摘要由澄清/偏题话术转为与文章主题相关的内容，但仍有实体、数字及文本缺失风险，未评分忠实度。', '',
            '官方示例算术正确值是-208，显式遮罩诊断最终给出-28，仍然错误；不能把循环减弱当作算术能力恢复。诊断改变了模型注意力语义，不是原生基线、未经发布方确认的正式修复。', '',
            '**解释边界：本轮支持遮罩/接入语义是当前本地运行异常的一个实质影响因素；不支持“所有重复都由库版本造成”或“模型已完全修复”。旧Mini阈值、长度和编辑结果仍保留为已记录配置下的观察，但不能据此无条件推断模型内在能力或统一重复机制。**', '']
        lines[4:4] = summary
    if audit:
        lines += [f"当前包版本：`{json.dumps(audit['packages'], ensure_ascii=False)}`。", '',
                  f"权重键/形状：`{json.dumps(audit.get('checkpoint_keys'), ensure_ascii=False)}`。此检查不是与发布方权重SHA逐文件验证。", '',
                  f"遮罩合成测试：`{json.dumps(audit.get('mask_semantics'), ensure_ascii=False)}`。这是局部语义证据，尚不独立证明完整模型所有异常的原因。", '',
                  f"Tokenizer模板与ID重算一致：{audit.get('tokenizer', {}).get('rendered_roundtrip_equal')}；CPU未初始化CUDA：{not audit['cuda_initialized']}。", '']
    if declared:
        lines += [f"模型配置声明版本4.57.1的隔离环境导入检查：`{declared.get('model_class_import')}`；错误：`{declared.get('error')}`。若导入失败，不能伪称已有该版本的完整GPU对照。", '']
    else:
        lines += ['配置声明版本4.57.1的隔离导入检查尚未完成/未同步，不推断结果。', '']
    lines += ['## GPU同题对照', '',
              '三组均使用Quality参数L512/B32/threshold .7/editing .5/max_post16/seed0/temp0，只有注意力后端或显式遮罩诊断改变。自动后端由库实际选择并记录。诊断遮罩不是原生基线，也不是已确认的官方修复。', '',
              '| 条件 | 题组 | 完成/8 | 结构有效n | Word SRR | Token SRR | 平均长度 | Forward | AST可解析/代码n | 有函数体代理 |',
              '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for condition, state in stats['conditions'].items():
        for label, d in state['groups'].items():
            if d:
                w, t = d['word_level'], d['token_level']
                ws = f"{w['SRR']:.1%}" if w else 'N/A'; ts = f"{t['SRR']:.1%}" if t else 'N/A'
                lines.append(f"| {condition} ({state['backend']}) | {label} | {d['completed_n']} | {d['structurally_valid_n']} | {ws} | {ts} | {d['length_mean']:.1f} | {d['forward_mean']:.1f} | {d['ast_parseable_n']}/{d['code_n']} | {d['nontrivial_function_body_n']} |")
            else:
                lines.append(f"| {condition} | {label} | 0 | N/A | N/A | N/A | N/A | N/A | N/A | N/A |")
        if state['error']:
            lines += ['', f"{condition}未完成原因：`{state['error']}`。", '']
    lines += ['', '### 重复强度与短语复用', '',
              '| 条件 | 题组 | Word ARR | Word MRL最大 | Word seqrep4 | Token ARR | Token MRL最大 |',
              '|---|---|---:|---:|---:|---:|---:|']
    for condition, state in stats['conditions'].items():
        for label, d in state['groups'].items():
            if d and d['word_level'] and d['token_level']:
                w, t = d['word_level'], d['token_level']
                lines.append(f"| {condition} | {label} | {w['ARR_mean']:.2%} | {w['MRL_max']:.0f} | {w['seqrep4_mean']:.4f} | {t['ARR_mean']:.2%} | {t['MRL_max']:.0f} |")
    for figure in sorted((out / 'figures').glob('*.png')):
        lines += ['', f'![环境诊断](figures/{figure.name})', '']
    lines += ['', '## 配对与边界', '', '```json', json.dumps(stats['paired'], ensure_ascii=False, indent=2), '```', '',
              'AST只检查语法，不执行生成代码，不是正确率。摘要和算术按下列原文复核，结构有效不等于完成任务。0/8本批未检出的二项单侧95%上界约31.23%，不能推断普遍消失。', '',
              'Mini历史接入的遮罩语义属于必要解释限制；GPU诊断不等于发布方正式实现复现，不能把历史异常全部解释成模型内在机制，也不能直接撤销其已保存输出。', '',
              '## 全部固定题原文', '']
    samples = [json.loads(s) for s in (ROOT / 'data/our_study/mini_environment/samples.jsonl').read_text().splitlines()]
    for sample in samples:
        lines += [f"### {sample['id']}（{sample['sample_set']}）", '', '输入：', '', '> '+sample['prompt'].replace('\n', '\n> '), '']
        if sample.get('reference'):
            lines += ['参考（不输入模型）：'+str(sample['reference']), '']
        for condition in CONDITIONS:
            row = rows_by_condition[condition].get(sample['id'])
            if row:
                lines += [f"**{condition}**：", '', '> '+row['text'].replace('\n', '\n> '), '']
            else:
                lines += [f'**{condition}**：N/A（尚未保存）。', '']
    (out / 'MINI_ENVIRONMENT_REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k: stats[k] for k in ['status', 'completed_diagnostic_outputs', 'completed_total_calls']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
