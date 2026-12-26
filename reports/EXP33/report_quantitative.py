"""Generate numeric EXP33 tables after workspace synchronization."""
import csv
import json
from pathlib import Path

here=Path(__file__).resolve().parent
full=(here/'category_statistics.csv').exists()
folder=here if full else here/'progress'
def read(name):
    with (folder/name).open() as stream:
        return list(csv.DictReader(stream))

stats=read('category_statistics.csv')
rules=read('persistence_rules.csv')
labels={'all':'全部','non_description':'非描述','conv':'Conversation','complex':'Complex','detail':'Description'}
count=int(stats[0]['questions'])
heading='完整面板，语义复核独立进行' if full else '运行中快照，样本不能代表完整面板'
if not count:
    heading+='。尚无完整轨迹通过本地回放'
lines=['# EXP33 · 词面重复、形成时序及提交统计','',
       f'**{heading}，{count}/60 题。**','',
       '## 词面重复','',
       '| 类型 | 题数 | 独立图 | R1 阳性/可评估 | R2 阳性/可评估 | R3 阳性/可评估 | R3 额外副本 | 平均 NFE |',
       '|---|---:|---:|---:|---:|---:|---:|---:|']
for r in stats:
    if not int(r['questions']):
        continue
    flags=[f"{r[f'R{x}_positive']}/{r[f'R{x}_eval']}" for x in (1,2,3)]
    lines.append(f"| {labels[r['category']]} | {r['questions']} | {r['images']} | "
                 f"{' | '.join(flags)} | {r['R3_repeat_count']} | {float(r['mean_nfe']):.2f} |")
lines+=['','R1 和 R2 要求输出给出足够连续词。R3 要求两条可比闭合句，少于两条的回答计为不可评估。',
        '', '## R3 时序及并行','',
        '| 类型 | 精确映射 R3 | Virtual 首写前 / 完成前 | 该轮或之后有靶内并行写入 | 靶内并行写入均 p≥0.90 | 正向候选持续/全部 |',
        '|---|---:|---:|---:|---:|---:|']
for r in stats:
    if not int(r['questions']):
        continue
    lines.append(f"| {labels[r['category']]} | {r['mapped_r3_events']} | "
                 f"{r['before_first_by_1']} / {r['before_complete_by_1']} | "
                 f"{r['r3_parallel_at_or_after_virtual']} | {r['r3_parallel_all_p90']} | "
                 f"{r['online_persistent']}/{r['online_candidates']} |")
lines+=['','Virtual 与终态坐标的回溯比较和正向检测分开。正向候选只由当时 Virtual、MASK、已提交文本及 Planned 枚举。',
       '', '## 正向持续性规则','',
       '| 规则 | 触发 | 持续 | 自然消失 | 首写前持续命中 | 写完前持续命中 |',
       '|---|---:|---:|---:|---:|---:|']
for r in rules:
    lines.append('| '+' | '.join(r[k] for k in ['rule','triggered','persistent','transient','before_first','before_complete'])+' |')
lines+=['', 'COCO500 TH0.90 的相同基线是 80/500 张 R3 阳性、408 个额外副本。终态事件有 234/408 在首写之前完整可见，404/408 在完整提交前可见。403/408 在首次完整 Virtual 当轮或之后出现靶内多 Token 写入，403 次首次相关并行写入均达到阈值。高概率是这套提交规则本身的要求。',
        '', '[逐题数据](question_results.csv) · [逐事件时间线](r3_event_timeline.csv) · [图文审核](case_review.html)']
(folder/'QUANTITATIVE_RESULTS.md').write_text('\n'.join(lines)+'\n')
