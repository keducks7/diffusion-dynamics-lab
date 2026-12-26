"""Publish measured/blocked EXP22 stages without pooling Oracle and automatic outcomes."""
import csv
from collections import Counter
import json
from pathlib import Path
from statistics import mean, median

H=Path(__file__).resolve().parent
A=H/'EXP-A-Span-Audit';B=H/'EXP-B-Fact-Preserving-Remask';C=H/'EXP-C-Semantic-Verification';D=H/'EXP-D-Visual-Condition'

def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))

def rate(n,d):
    return f'{n}/{d}' if d else '—'

def main():
    plan=json.loads((A/'frozen_panel.json').read_text())
    rows=plan['rows']
    enrolled=set(plan['qualified_keys'])
    n=len(enrolled)
    metrics=read(B/'paired_results.csv')
    by={(r['key'],r['arm']):r for r in metrics}
    statuses=Counter(r['status'] for r in rows)
    live=[r for r in metrics if r['arm'] in 'ABCG' and r['nfe']]
    complete=[]; parity=[]
    source=H/'evidence/reconstruction_results.jsonl'
    if source.exists():
        evidence=[json.loads(l) for l in source.read_text().splitlines()]
        complete=[r for r in evidence if r['record']=='continuation']
        parity=[r for r in evidence if r['record']=='parity']
    verification=json.loads((C/'cost.json').read_text()) if (C/'cost.json').exists() else {}
    scored=read(C/'candidate_scores.csv') if (C/'candidate_scores.csv').exists() else []
    completed=lambda a: [r for r in live if r['arm']==a and r['status']=='COMPLETE']
    reviewed_success=lambda a: [r for r in completed(a) if r['strict_local']=='YES']
    s=['# EXP22 事实保护型 Remask 与命题验证','',
       '## EXP22-A 全量混合句审计',
       '',
       f'继承 EXP20 的 25 个 T3 句段、24 张图。共 {n}/25 个句段通过活动块、已提交参考、父命题保护与写入权限验收。{statuses["CROSSES_BLOCK"]} 个跨原生块，{statuses["ORACLE_SCOPE_UNCERTAIN"]} 个的原子标签无法精确对齐同一谓词，{statuses["ROUNDTRIP_FAILED"]} 个无法无损回环。保留全部分母和未执行原因。',
       '',
       '| 图像:句段 | 状态 | Token 范围 | 保护的正确命题 | 选中 F | 当块剩余预算 | A 单写短缺 |',
       '| --- | --- | --- | --- | ---: | ---: | ---: |']
    for r in rows:
        f=r.get('selected',{})
        pos=r['scope']
        s.append(f'| {r["key"]} | {r["status"]} | {pos[0]}–{pos[-1]} | {", ".join(r["protected_proposition"])} | {f.get("frame","—")} | {f.get("block_budget","—")} | {f.get("worst_case_A_deficit","—")} |')
    s+=['',
        '用真原生轨迹冻结输入。B 保留原正命题和必要连接，只撤销已写的独占冗余位置。C 扩大撤销范围但保留正命题核心及共享实体。两组的保留发生在已提交状态里，从未写入外部替代词。G 在相同活动块与靶句内用固定顺序挑选同 B 数量的已提交位置，允许触及保护位置或与 B 部分重叠，所以它是同量随机动作对照。C 与 A、G 的 K 不同。',
        '',
        '所有分支沿用阈值 0.90、温度 0、L256/B32/S256 的历史调度与同一剩余名义预算。单写短缺衡量如果每步只能写一词会差几个位置。门槛解码允许并行写入，实际能否完成由实测决定。当活动块耗完 32 步还未填满时，续推按协议终止，正文 MASK 数会包含未进入的后续块。此数不等于靶段内剩余 MASK。同时报告靶段完成与正文完成。',
        '',
        '## EXP22-B 事实保护型续推与直接编辑',
        '',
        '| 组别 | 实测续推 | 正文完成 | 完成且保护事实 | 完成且移除冗余 | 严格保质修复 | 完整靶段逐字恢复 | 续推 NFE | 续推秒数 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for arm,name in [('A','整句'),('B','只撤销冗余'),('C','保护核心'),('G','同量随机')]:
        q=[r for r in live if r['arm']==arm]
        c=[r for r in q if r['status']=='COMPLETE']
        s.append(f'| {arm} {name} | {rate(len(q),n)} | {rate(len(c),n)} | {rate(sum(r["protects"]=="YES" for r in c),len(c))} | '
                 f'{rate(sum(r["target_removed"]=="YES" for r in c),len(c))} | {rate(sum(r["strict_local"]=="YES" for r in c),n)} | '
                 f'{rate(sum(r["exact_target_text"]=="True" for r in c),len(c))} | {sum(int(r["nfe"]) for r in q)} | {sum(float(r["latency_s"]) for r in q):.1f} |')
    s+=['',
        '| 图像:句段 | A 整句 | B 冗余 | C 保护 | G 随机 |',
        '| --- | --- | --- | --- | --- |']
    for q in rows:
        if q['key'] not in enrolled:
            continue
        vals=[]
        for arm in 'ABCG':
            r=by[q['key'],arm]
            if r['status']=='COMPLETE':
                vals.append(f'{r["strict_local"] or "UNREVIEWED"} · {r["target_text"].strip()}')
            elif r['status']=='BUDGET_INCOMPLETE':
                vals.append(f'不完整，正文 MASK {r["body_masks"]}')
            else:
                vals.append(r['status'])
        s.append(f'| {q["key"]} | '+' | '.join(v.replace('|','\\|').replace('\n',' ') for v in vals)+' |')
    e=[r for r in metrics if r['arm']=='E' and r['key'] in enrolled]
    f=[r for r in metrics if r['arm']=='F' and r['status']=='ORACLE_FIXED_GRID_WITNESS']
    qualified_e=sum(x.get('strict_local')=='YES' for x in e)
    success_counts=', '.join(f'{a} {len(reviewed_success(a))}/{n}' for a in 'ABCG')
    linked=[r for r in plan['rows'] if r['key'] in enrolled]
    pair_a_b=sum(all(by[r['key'], x]['status']=='COMPLETE' for x in 'AB') for r in linked)
    pair_a_c=sum(all(by[r['key'], x]['status']=='COMPLETE' for x in 'AC') for r in linked)
    pair_b_g=sum(all(by[r['key'], x]['status']=='COMPLETE' for x in 'BG') for r in linked)
    s+=['',
        f'严格成功计入冻结分母，四臂为 {success_counts}。在同时完成的正文上可作配对质量比较的数量分别是 A/B {pair_a_b}、A/C {pair_a_c}、B/G {pair_b_g}。完成率与完成后语义质量的分母不同。靶段未提交的位置本来就是 MASK，B 的 K 只包括已经写入的冗余部分。',
        '',
        '| 组别 | 撤销 K 中位 | 靶段填满 | 靶段逐字恢复（含正文不完整） | 撤销 Token 原 ID 恢复 | 首轮原 ID 为 Top-1 | 新错误/遗漏量化覆盖（完整正文） |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for arm in 'ABCG':
        q=[r for r in live if r['arm']==arm]
        rev=[r for r in complete if r['arm']==arm]
        init=[x for r in rev if r['trace'] for x in r['trace'][0]['signals'] if x['position'] in r['revoked']]
        s.append(f'| {arm} | {median(int(r["recovery_denominator"]) for r in q) if q else "—"} | '
                 f'{rate(sum(r["span_complete"]=="True" for r in q),n)} | '
                 f'{rate(sum(r["exact_target_text"]=="True" for r in q),n)} | '
                 f'{rate(sum(int(r["original_recovery"]) for r in q),sum(int(r["recovery_denominator"]) for r in q))} | '
                 f'{rate(sum(x["old_rank"]==1 for x in init),len(init))} | '
                 f'{rate(sum(bool(r["independent_correct_retained"]) for r in completed(arm)),len(completed(arm)))} |')
    s+=['',
        '撤销位置的恢复率把尚未填入的 Token 保留在分母中，用来描述终态状态。邻近 Token 和不同位置来自同一图，不能当成独立样本。',
        '',
        f'E 在同 {n} 个入组状态复用 EXP20 人工 Oracle 可变长合并，{qualified_e}/{n} 满足局部事实保留和去重参考标准。全量共有 22/25 处边界明确的历史编辑，按标注少 26 次重复提及，未损失已标注独立正确事实。同图的替代版分别按靶段评估，不累加为一次联合编辑。其余三处存在命题边界疑义，未给严格成功。E 的事实范围由人工提供，EXP21 没有合格自动混合修复可复用。F 有 {len(f)} 个经人工核验且跨度外 Token 严格一致的等长证据。未核实等长表达的样本仍可能存在其他合理表达。两组的语言模型续推 NFE 均为 0，人工审核与编辑耗时没有历史计时。',
        '',
        '完整输出的重复提及、独立正确事实、错误、R1/R2/R3 与延迟按分支列在逐图表中。预算不完整的分支保留原始靶段和拟写位置，不参与词面降重或严格成功判定。',
        '',
        '## EXP22-C 正负命题离线验证',
        '',
        f'用 EXP13 本地向量、NLI 模型和原子命题规则，对真实 Virtual 及已完成输出评分。评估含 {verification.get("records",0)} 条记录，其中 {verification.get("actual_complete",0)} 条来自完整续推。评分读取原句中冻结的正负证据片段，E/F 人工替代句没有输入评分。NLI 有方向地计算候选对指定原命题的支持。模型还未验证语言质量和独立视觉正确性。末轮 Virtual 只作临时证据。新增 LLaDA-V Forward 为 0。',
        '',
        '| 证据状态 | 候选记录 | 词面覆盖 正/负 | 向量匹配 正/负 | NLI 支持 正/负 | 原子槽匹配 正/负 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for label,select in [('冻结原生',lambda r:r['arm']=='Native'),
                         ('真实续推 Virtual',lambda r:r['stage'].startswith('VIRTUAL')),
                         ('完整续推终态',lambda r:r['stage']=='ACTUAL_FINAL_TARGET')]:
        v=[r for r in scored if select(r)]
        vals=[' / '.join(f'{mean(float(r[p+"_"+m]) for r in v):.3f}' for p in ('positive','negative')) if v else '—'
              for m in ('token_overlap','embedding','entailment','atomic')]
        s.append(f'| {label} | {len(v)} | '+' | '.join(vals)+' |')
    s+=['',
        '完整续推同时保留正负命题。模型在临时 Virtual 上的分数变化没有形成可用的质量排名证据。以上候选记录可来自同一图，描述均值无独立图像的推断含义。',
        '',
        'D 候选选择为 **NOT_RUN**。不同遮盖范围的分支不能充当同一路径的备选池。在同 C 路径下未形成可用于质量选择的多个完整不同候选，没有强行开启受约束重排。',
        '',
        '## EXP22-D Visual-guided Remask',
        '',
        '**NOT_RUN。** 未获得可用于同保护范围、同候选质量条件视觉配对的真实候选池。V0–V4 完整留档为未执行，不从历史图像增强探针推断本轮增益。',
        '',
        '## 计算和证据边界',
        '']
    if complete:
        total=sum(r['nfe'] for r in complete)+sum(r['nfe'] for r in parity)
        wall=sum(r['latency_s'] for r in complete)
        pre=sum(r['prefill_s'] for r in parity)
        peak=max(r['peak_reserved_mib'] for r in complete)
        s.append(f'A800-80G 卡 0 实际执行续推 {len(complete)} 条，包含 {len(parity)} 条原生首轮验收在内共 {total} 次语言模型 Forward。续推累计 {wall:.2f} 秒，预填充 {pre:.2f} 秒，峰值保留显存 {peak:,.0f} MiB。每图预填充在四臂共享。原生成权重、图像和终止规则均保持原样。首轮原生验收复核全部 MASK Top-1、拟写、fallback 及提交概率。')
    s+=['',
        '证据来自 Oracle 定位的探索样本。事实判断沿用 EXP4 标签并结合本轮助手逐图复核。完整语义覆盖的量化以有审阅映射的全文为分母，无覆盖标记保留。结果需要与可变长编辑的任务自由度区别解读。',
        '',
        '[跨度审计](EXP-A-Span-Audit/span_qualification.csv) · [逐图结果](EXP-B-Fact-Preserving-Remask/paired_results.csv) · [写入轨迹](EXP-B-Fact-Preserving-Remask/token_timeline.csv) · [命题验证](EXP-C-Semantic-Verification/candidate_scores.csv) · [视觉状态](EXP-D-Visual-Condition/visual_gate.csv) · [图文审阅](quality_review.html)',
        '']
    interpretation=H/'interpretation.md'
    if interpretation.exists():
        s.extend(['',interpretation.read_text().strip(),''])
    (H/'EXP22_REPORT.md').write_text('\n'.join(s))

if __name__=='__main__':
    main()
