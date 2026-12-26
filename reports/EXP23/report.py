"""Render the numerical readout after the manual review is sealed."""
from collections import defaultdict
import csv
from pathlib import Path
from statistics import median

H=Path(__file__).resolve().parent

def read(name):
    with (H/name).open() as src:
        return list(csv.DictReader(src))

def cell(r):
    return str(r).replace('|','\\|').replace('\n',' ')

def main():
    results=read('recovery_results.csv')
    score=read('support_summary.csv')
    matrix=read('recovery_matrix.csv')
    costs=read('cost.csv')
    n=len(costs)
    doc=['# EXP23 固定网格候选支持与双向恢复','',
         '## A 固定网格可行性','',
         f'先完成 139623 单图烟测，再复用 EXP18 的等长 Oracle 归档。实测 {n} 张探索图。审计逐一核验 255 个正文 Token、靶段长度与靶段外 Token IDs。Y0 是原句，Y1 是受图像支持的非冗余替代，Y2 改写原命题，Y3 是受控视觉错误。全部候选只用于离线机制诊断。','',
         '| 图像 | K | Y0 | Y1 | Y2 | Y3 |',
         '| --- | ---: | --- | --- | --- | --- |']
    grouped=defaultdict(dict)
    for r in read('fixed_grid_candidates.csv'):
        grouped[r['image_id']][r['candidate']]=r
    for i,g in grouped.items():
        doc.append('| '+' | '.join(cell(x) for x in [i,g['Y0']['token_count'],*[g.get(k,{}).get('text','MISSING') for k in ('Y0','Y1','Y2','Y3')]])+' |')
    doc+=['','504977 的 Y2 多出不可核实的“公共”描述，保留原始得分，但排除在审核通过的 Y2 汇总之外。所有替代语义由助手结合原图和既有事实记录复核。','',
          '## B 原生分布支持','',
          '使用相同历史真实文本状态、原图及原生视觉预填充。对历史状态的靶段全部设 MASK，正文其他状态保持历史原样。部分候选已知的支持探针另用冻结终态外部上下文。下表是词表归一化之后的逐位置对数概率均值，单位 nats。Top-1 数和原始 logit、排名均随逐位置表保存。这里的边缘和条件分数都不能用于读取句子联合概率。','',
          '| 图像 | Y0 平均 log p | Y1 | Y2 | Y3 | Y0−Y1（两句 Token 不同的位置） |',
          '| --- | ---: | ---: | ---: | ---: | ---: |']
    groups=defaultdict(dict)
    for s in score:
        if s['context']=='FROZEN_REAL_REMASK':
            groups[s['image_id']][s['candidate']]=s
    diff=[]
    for i,d in groups.items():
        gap=float(d['Y0']['differing_R_N_mean_log_p'])-float(d['Y1']['differing_R_N_mean_log_p'])
        diff.append(gap)
        vals=[f'{float(d[k]["mean_log_p"]):.3f}' if k in d else '—' for k in ('Y0','Y1','Y2','Y3')]
        if i=='504977':
            vals[2]+=' *'
        doc.append('| '+' | '.join([i,*vals,f'{gap:+.3f}'])+' |')
    doc+=['',f'仅看 R/N 两候选 Token 不同的位置，{sum(x>0 for x in diff)}/{n} 图的 Y0 分数高于 Y1，配对差中位数 {median(diff):+.3f} nats。候选措辞、位置和上下文均可能影响这个差异。','',
          '| 139623 条件 | Y0 平均 log p | Y1 | Y2 | Y3 |',
          '| --- | ---: | ---: | ---: | ---: |']
    smoke=defaultdict(dict)
    for s in score:
        if s['image_id']=='139623' and s['context']=='OFFLINE_FIXED_NATIVE_OUTSIDE':
            smoke[s['strength'],s['seed']][s['candidate']]=s
    for (strength,seed),d in smoke.items():
        doc.append('| '+' | '.join([strength+' / '+seed,*[f'{float(d[k]["mean_log_p"]):.3f}' for k in ('Y0','Y1','Y2','Y3')]])+' |')
    doc+=['','## C 双向恢复','',
          'R 为原句，N 为人工正确替代。两起点在同图使用完全相同的遮盖坐标和上限。上限设为该靶段 Token 数，独立于历史剩余预算。轮次仍使用 0.90 阈值与原生 fallback，每个生成状态只写允许遮盖的位置。靶段外包括右侧原生终态，固定并只读。保留的候选 Token 是离线初始条件。完整遮盖后 R/N 相同，只运行并计数一次。','',
          '| 遮盖 | 起点 | 图像 | 完成 | 恢复 R | 恢复 N | Other | 不完整 | 未审核 |',
          '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for x in matrix:
        doc.append('| '+' | '.join(x[k] for k in ('strength','start','cases','completed','R','N','OTHER','INCOMPLETE','UNREVIEWED'))+' |')
    doc+=['','| 图像 | 遮盖 | 起点 | 靶段写入轮次 | 结局 | 终态靶段 |',
          '| --- | --- | --- | ---: | --- | --- |']
    for x in results:
        doc.append('| '+' | '.join(cell(x[k]) for k in ('image_id','strength','seed','logical_steps','category','target_text'))+' |')
    doc+=['',
          f'共 {sum(int(x["total_nfe"]) for x in costs)} 次真实语言模型 Forward，包括 {n} 次原生首轮验收。各回放首轮复用同状态条件探针的真实 Forward，已在明细中单计。实测累计诊断用时 {sum(float(x["latency_s"]) for x in costs):.2f} 秒，峰值保留显存 {max(float(x["peak_reserved_mib"]) for x in costs):,.0f} MiB，模型加载与图像预填充另计。','',
          '[逐位置原始分数](position_scores.csv) · [事实审核](candidate_fact_review.csv) · [恢复明细](recovery_results.csv) · [成本](cost.csv) · [烟测轨迹](evidence/smoke/results.jsonl) · [扩展轨迹](evidence/expanded/results.jsonl)','']
    if (H/'interpretation.md').exists():
        doc.append((H/'interpretation.md').read_text().strip())
    (H/'EXP23_REPORT.md').write_text('\n'.join(doc)+'\n')

if __name__=='__main__':
    main()
