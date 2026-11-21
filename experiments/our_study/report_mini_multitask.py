"""CPU-only report of saved cross-task outputs; no generated code is executed."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    from experiments.our_study.report_controls22938 import summary, pair
    a = argparse.ArgumentParser()
    a.add_argument('--results', default='results/mini_multitask')
    a.add_argument('--out', default='reports/mini_multitask')
    args = a.parse_args()
    base, out = ROOT / args.results, ROOT / args.out
    meta = json.loads((base / 'run_meta.json').read_text())
    rows = [json.loads(line) for line in (base / 'outputs.jsonl').read_text().splitlines() if line.strip()]
    obs = [r for r in rows if r['phase'] == 'observation']
    assert len({(r['task'], r['id'], r['condition']) for r in obs}) == len(obs)
    results = {'status': meta['status'], 'tasks': {}}
    lines = ['# Mini 跨任务重复现象小样本检查', '',
             '四任务各固定32条，阈值0.70/0.95；长度128、B32、seed0、temperature0，保留原生编辑与EOS，Cache及外部修复关闭。', '',
             '| 任务 | 阈值 | 完成/计划 | 可分析n | Word ARR | Word SRR | Token SRR | Word Distinct2 | 有效Token | Forward | 拒答/无效 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for task in ['qa', 'math', 'code', 'summary']:
        results['tasks'][task] = {}
        by = {}
        for threshold in ['0.7', '0.95']:
            rr = [r for r in obs if r['task'] == task and r['condition'] == threshold]
            assert len(rr) <= 32
            by[threshold] = rr
            s = summary(rr)
            s['planned_n'] = 32
            s['early_eos_n_all'] = sum(r['early_eos'] for r in rr)
            s['cap_reached_n_all'] = sum(r['effective_token_length'] >= 128 for r in rr)
            results['tasks'][task][threshold] = s
            st = s['analyzable_statistics']
            if st:
                w, t = st['word_level'], st['token_level']
                vals = f"{w['ARR_mean_pct']:.2f}% | {w['SRR']:.1%} | {t['SRR']:.1%} | {w['distinct_2_mean']:.3f} | {st['effective_token_length_mean']:.2f} | {s['actual_forwards_mean']:.2f}"
            else:
                vals = ' | '.join(['N/A'] * 6)
            lines.append(f"| {task} | {threshold} | {len(rr)}/32 | {s['analyzable_n']} | {vals} | {s['refusal_n']}/{s['invalid_n']} |")
        results['tasks'][task]['paired'] = pair(by['0.7'], by['0.95'])
    lines += ['', '## EOS、长度上限与重复段', '',
              '| 任务 | 阈值 | 提前EOS/全部完成 | 有效长度达到128/全部完成 | Word MRL最大值 | Word Distinct1 |',
              '|---|---:|---:|---:|---:|---:|']
    for task, d in results['tasks'].items():
        for b in ['0.7', '0.95']:
            s=d[b];st=s['analyzable_statistics'];w=st['word_level'] if st else None
            lines.append(f"| {task} | {b} | {s['early_eos_n_all']}/{s['completed_n']} | {s['cap_reached_n_all']}/{s['completed_n']} | "+(f"{w['MRL_max']:.0f} | {w['distinct_1_mean']:.3f} |" if w else 'N/A | N/A |'))
    lines += ['', '## 配对变化', '']
    for task, values in results['tasks'].items():
        lines.append(f"- {task}: {values['paired']}")
    lines += ['', '## 原文核查', '']
    for task in results['tasks']:
        rr = [r for r in obs if r['task'] == task and r['content_valid'] and not r['refusal_heuristic']]
        for r in sorted(rr, key=lambda x: x['word_level']['seq_rep_4'], reverse=True)[:2]:
            lines.append(f"- {task}/{r['condition']}/{r['id']}: {r['text']!r}")
        repeated=sorted([r for r in rr if r['word_level']['arr']>0],key=lambda r:r['word_level']['arr'],reverse=True)
        if repeated:
            r=repeated[0]
            lines.append(f"- 相邻重复最高案例 {task}/{r['condition']}/{r['id']}，Word ARR={r['word_level']['arr']:.2%}: {r['text']!r}")
        contrast=sorted([r for r in rr if r['word_level']['arr']==0 and r['word_level']['seq_rep_4']==0 and r['effective_token_length']>=16],key=lambda r:(r['condition'],r['id']))
        if contrast:
            r=contrast[0]
            lines.append(f"- 未检出相邻/四元组重复的对照（不代表答案正确） {task}/{r['condition']}/{r['id']}: {r['text']!r}")
    if meta['status']=='complete':
        lines += ['', '## 本批结果解释', '',
                  '问答Word SRR为3/32→2/32，数学5/32→5/32，代码4/32→13/32，摘要5/30→6/30（每档2条结构性无效另计）。四类均检出原始指标信号，但正常格式复用与可见退化必须区分，不能直接作为语义退化率。', '',
                  '原文核查到问答的Golden Golden、数学的格式符号/空行堆积、代码中的长串#或return/docstring循环，以及摘要中的长串感叹号。代码阈值升高时既有3条相邻重复消失，也有12条新增；本批不支持提高阈值总会减少重复。', '',
                  '代码两档分别26/32和25/32条有效长度达到128，存在明显长度上限影响。数学两档3/32和6/32条达到上限。摘要两档同样的2个输入仅返回EOS；部分其余输出在澄清“message got cut off”等，偏离正常摘要。结构性可读不等于任务有效，不能称30条均为合格摘要。', '',
                  '上述是这批单seed小样本的描述，没有作显著性或普遍因果结论。阈值改变不代表迭代已充分，也不能排除原生模型/依赖环境/任务提示适配等其他影响。']
    lines += ['', '## 解释限制', '',
              '仅为本地数据固定子集，不是完整官方benchmark分数。短回答和提前EOS会减少重复的观察机会；长度128也可能截断数学推导或代码，不把较低重复率当作正确性或完整性提升。', '',
              'Word相邻重复为零不排除短语、整句循环。代码中的缩进、括号、标识符和数学中的数字/运算符可合理复用，Token/Word指标保留原值，结合原文解释；不执行模型生成的代码。', '',
              '本轮不提供完整答案正确率、代码通过率或摘要忠实度评价；不将未重复输出直接称为正常或正确。拒答检测为启发式。', '',
              '0/32只表示本批未检出；在二项抽样假设下单侧95%上界约8.94%。单seed、每任务32条不能证明总体重复消失或比较模型能力。', '',
              f"运行状态：{meta['status']}；错误：{meta.get('error')}。参考答案未进入模型提示。"]
    out.mkdir(parents=True, exist_ok=True)
    (out / 'statistics.json').write_text(json.dumps(results, ensure_ascii=False, indent=2)+'\n')
    with (out/'statistics.csv').open('w', newline='') as f:
        fields=['task','threshold','level','completed_n','analyzable_n','ARR_pct','SRR','MRL_max','Distinct1','Distinct2','seq_rep4','effective_tokens','NFE_mean_all','early_eos_n_all','cap_reached_n_all','refusal_n','invalid_n']
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for task,d in results['tasks'].items():
            for b in ['0.7','0.95']:
                s=d[b];a=s['analyzable_statistics']
                for level in ['token_level','word_level']:
                    m=a[level] if a else {}
                    writer.writerow(dict(task=task,threshold=b,level=level,completed_n=s['completed_n'],analyzable_n=s['analyzable_n'],ARR_pct=m.get('ARR_mean_pct'),SRR=m.get('SRR'),MRL_max=m.get('MRL_max'),Distinct1=m.get('distinct_1_mean'),Distinct2=m.get('distinct_2_mean'),seq_rep4=m.get('seq_rep_4_mean'),effective_tokens=a['effective_token_length_mean'] if a else None,NFE_mean_all=s['actual_forwards_mean'],early_eos_n_all=s['early_eos_n_all'],cap_reached_n_all=s['cap_reached_n_all'],refusal_n=s['refusal_n'],invalid_n=s['invalid_n']))
    (out / 'MINI_MULTITASK_REPORT.md').write_text('\n'.join(lines)+'\n')
    print(meta['status'])


if __name__ == '__main__':
    main()
