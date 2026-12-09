"""Present the evidence package in five reader-facing sections; retain full detail."""
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]


def tables(text, heading):
    section = text.split(heading, 1)[1].split('\n## ', 1)[0]
    return re.findall(r'(?:^\|.*\n)+', section, re.M)


def compact(table, indices):
    rows = []
    for line in table.strip().splitlines():
        cells = [s.strip() for s in line.strip('|').split('|')]
        rows.append('| ' + ' | '.join(cells[i] for i in indices) + ' |')
    return '\n'.join(rows)


def simplify(out):
    detailed = (out / 'REPORT.md').read_text()
    (out / 'DETAIL_REPORT.md').write_text(detailed)
    manifest = json.loads((ROOT / 'reports/a800_mini20_large/statistics.json').read_text()) if (ROOT / 'reports/a800_mini20_large/statistics.json').exists() else None
    lines = ['# dLLM / dVLM重复生成实验报告（简版）', '',
             '本报告按实验内容、表格、图片、结果、例子的顺序阅读。[详细报告](DETAIL_REPORT.md)保留全部指标、环境、原文和失败证据。', '',
             '## 1. 实验内容', '',
             '研究问题：原生生成中是否出现重复；增加生成预算、改变原生编辑参数或输出长度后是否减弱；任务有效性与依赖接入是否影响结论。', '',
             '| 实验 | 测试内容 | 样本与变量 | 保存观察/诊断 |',
             '|---|---|---|---:|',
             '| 主实验 | LLaDA、MoE、Mini2.1、LLaDA-V、LaViDa | 故事/图像各固定100；3档步数或阈值 | 1500观察 |',
             '| 同环境对照 | LLaDA块长、Mini2.1原生编辑 | B32/B128×Steps32/128；编辑开启/关闭 | 600观察 |',
             '| Mini2.1跨任务 | 问答、数学、代码、摘要 | 每任务32；阈值0.70/0.95 | 256观察 |',
             '| 长度与有效性 | Mini2.1代码/摘要、MoE系统消息 | Mini长度256/512；MoE两种系统消息内容 | 192新观察 |',
             '| Mini2.1环境诊断 | 自动后端、eager、显式遮罩干预 | 同16题×3条件；干预独立标记 | 48诊断 |',
             '| Mini2.0初步诊断 | 两种原生后端 | 同16题×2后端 | 32诊断 |',
             '| Mini2.0大样本 | 故事100＋问答/数学/代码/摘要各32 | 两种原生后端 | 计划456观察 |', '',
             '前四项合计2548观察，验证调用另计；环境诊断和不同模型的结果单列，不混池。所有实验Cache关闭，seed0、temperature0、batch1。主实验L128/B32；Mini2.0为L512/B32、每块steps32、threshold0.7，不测时延。', '',
             '数据：故事为WritingPrompts测试集去重后固定抽样100条；视觉为COCO val2014随机100图。跨任务使用NQ-open validation、GSM8K test、MBPP本地代码池、XSum本地dev各32条，参考答案不入提示。这些子集不是完整benchmark。']
    if manifest:
        lines += ['', f"**Mini2.0大样本：本地快照状态为{manifest['status']}，已保存{manifest['completed_observations']}/456观察、{manifest['completed_calls']}/484次含验证调用。此处是本地同步快照，不是实时服务器进度；未完成结果不用于最终结论。**"]
    lines += ['', '## 2. 实验表格', '',
              'SRR：检出相邻重复的输出比例；ARR：相邻重复强度；MRL：最长相邻重复段。下表采用Word口径，可分析分母排除固定启发式拒答和结构无效；Token指标、长度及实际Forward详见详细报告。', '',
              '### 2.1 主实验：预算增加后的变化', '',
              compact(tables(detailed, '## 4. 主实验：Word级结果')[0], [0, 1, 2, 3, 4, 5, 11]), '',
              '### 2.2 同环境块长与编辑对照', '',
              compact(tables(detailed, '## 5. 同环境块长与原生编辑对照')[0], [0, 1, 2, 3, 4, 5, 11]), '',
              '### 2.3 Mini2.1跨任务', '',
              compact(tables(detailed, '## 6. Mini跨任务实验')[0], [0, 1, 2, 3, 4, 5, 10]), '',
              '### 2.4 增加输出长度后的任务有效性', '',
              compact(tables(detailed, '## 10a. 长度与任务有效性独立核查')[0], [0, 1, 2, 3, 5, 6, 7, 9]), '',
              '代码AST可解析仅是语法代理，未执行代码，不代表功能通过。摘要澄清话术是启发式，不能替代忠实度评分。', '',
              '### 2.5 Mini2.0初步诊断', '',
              compact(tables(detailed, '## 10c. A800-80G Mini2.0原生后端诊断')[0], [0, 1, 2, 3, 6, 7, 11]), '',
              '固定题组每组仅8题；simple为简单控制，historical为固定历史代码/摘要。大样本实验完成后再更新，不能用这16题作总体能力排名。', '',
              '## 3. 实验图片', '']
    for name, caption in [
        ('main_steps_repetition', '图1：主实验步数与相邻重复'),
        ('main_mini_threshold', '图2：Mini2.1阈值与重复'),
        ('controls_mini_editing_control', '图3：Mini2.1原生编辑对照'),
        ('multitask_mini_multitask', '图4：Mini2.1跨任务结果'),
        ('validity_mini_length_validity', '图5：输出长度与任务有效性'),
        ('environment_gpu_repetition_severity', '图6：Mini2.1接入语义诊断；显式遮罩为行为干预'),
        ('mini20_a800_mini20_native_backends', '图7：Mini2.0固定题原生后端诊断')]:
        if (out / 'images' / (name + '.png')).exists():
            lines += [f'**{caption}**', '', f'![{caption}](images/{name}.png)', '']
    if manifest and manifest['status'] == 'complete':
        for p in sorted((out / 'images').glob('mini20_large_*.png')):
            lines += [f'![Mini2.0大样本结果](images/{p.name})', '']
    lines += ['## 4. 实验结果', '',
              '1. **增加迭代预算明显减少相邻词重复。** 四个非Mini模型在128步时Word相邻重复均未检出；但LLaDA和MoE仍有整句循环候选，分别为10/93、5/44，不能说所有重复消失。',
              '2. **Mini2.1提高阈值没有持续改善。** 故事SRR为19/99→17/100→17/100；0.90和0.95有99/100条raw IDs相同。跨任务中问答略降、数学持平、代码升高，缺乏统一单调关系。',
              '3. **原生编辑影响重复形态，但未消除问题。** 关闭编辑后SRR由17%升至23%，而MRL最大值28→8；出现频率与严重程度需要分开判断。',
              '4. **增加长度没有直接解决Mini2.1任务失败。** 代码长度128→256→512时AST始终4/32，Word SRR反而40.6%→43.8%→50.0%；摘要澄清话术仍19条。不是所有异常都能解释为输出太短。',
              '5. **依赖与遮罩语义是重要混杂因素。** Mini2.1声明版本存在导入不兼容；显式遮罩干预显著减弱部分循环，但仍有算术错误与残余异常。这支持当前本地接入影响结果，不证明全部重复由库版本造成，也不是已确认的官方修复。',
              '6. **Mini2.0初步结果并非普遍乱码。** 两后端三道简单算术均答对，Word MRL最大值均为2；历史代码仍有语法、截断和词形损坏。小样本不支持Mini2.0与Mini2.1整体能力排名。', '',
              '**解释限制：** MoE主实验拒答55%–56%，低重复不等于成功；正常数字、标点和代码格式可触发Token重复。0/100仅为本批未检出，二项假设单侧95%上界约2.95%；0/32约8.94%。Mini2.1历史结论受本地接入限制。', '',
              '## 5. 典型例子', '',
              '以下为保存输出的节选，用于解释现象，不代表额外随机样本或总体发生率。']
    examples = [
        ('LLaDA：没有相邻词重复，仍可整句循环', 'results/budget100/llada/outputs.jsonl', lambda r: r.get('id') == 'wp-095' and r.get('budget') == 128 and r.get('phase') == 'observation', '128步、wp-095。相同整句反复出现，Word相邻重复指标不足以覆盖这一模式。'),
        ('Mini2.1：短语循环', 'results/budget100/llada21/outputs.jsonl', lambda r: r.get('id') == 'wp-084' and r.get('phase') == 'observation', 'wp-084，历史本地运行配置；重复“the box of the box”，不能脱离接入限制归因为模型内在机制。'),
        ('Mini2.0：正常算术输出', 'results/a800_mini20_gpu4/official_auto/outputs.jsonl', lambda r: r.get('id') == 'control-math-01' and r.get('phase') == 'diagnostic', '固定算式1+5−28×0.5−200，正确答案−208。这是一道控制题，不是数学准确率。')]
    for title, path, predicate, note in examples:
        p = ROOT / path
        if not p.exists():
            continue
        row = next((r for r in (json.loads(s) for s in p.read_text().splitlines()) if predicate(r)), None)
        if row:
            excerpt = row['text'][:650]
            lines += ['', f'### {title}', '', note, '', '> ' + excerpt.replace('\n', '\n> ') + ('\n>\n> （后文省略）' if len(row['text']) > 650 else '')]
    lines += ['', '完整输出、Token/Word独立指标、环境、SHA清单和失败记录见[详细报告](DETAIL_REPORT.md)与[data附件](data/)。', '']
    clarification=ROOT/'reports/method_notes/CONFIG_AND_METRICS.md'
    if clarification.exists():
        note=clarification.read_text().split('## 六个问题中的配置说明',1)[1]
        config, formulas=note.split('## 重复指标与数学公式',1)
        i=lines.index('## 2. 实验表格')
        lines[i:i]=['### 配置与解码说明（本次核查）', config.strip(), '']
        i=lines.index('## 3. 实验图片')
        lines[i:i]=['### 重复指标与公式', formulas.strip(), '']
    (out / 'REPORT.md').write_text('\n'.join(lines))
