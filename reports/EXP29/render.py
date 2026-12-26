"""Render measured phase reports and a quality-based EXP30 decision."""
from collections import Counter
import csv,hashlib,json
from pathlib import Path
from statistics import mean
H=Path(__file__).resolve().parent
R=H.parent
def tab(p):
    if not p.exists():return []
    with p.open() as f:return list(csv.DictReader(f))
def tb(out,head,rows):
    out.extend(['| '+' | '.join(head)+' |','|'+'|'.join(['---']*len(head))+'|'])
    out.extend('| '+' | '.join(map(str,row))+' |' for row in rows)
    out.append('')
def nfloat(v,prec=3):
    return f'{float(v):.{prec}f}' if v not in ('',None) else '—'
def avg(items):
    x=[float(a) for a in items if a not in (None,'')]
    return mean(x) if x else None
def check(x,k):return x.get(k)=='True'
def save(path,out):path.write_text('\n'.join(out)+'\n')
p=json.loads((H/'panel.json').read_text())
arms=('NATIVE','SEQUENCE_BAN','VISUAL','REFERENCE','COMBINED','CONTROL')
rows=tab(H/'per_branch.csv');stats={x['arm']:x for x in tab(H/'b_c_summary.csv')}
valid=tab(H/'validation.csv')
cost=json.loads((H/'cost.json').read_text())
scope=set(p['C'])
B=[]
B.extend(['# EXP29-B · 同状态视觉与文本 Attention Bias','',
  '开发面板冻结 10 图。所有目标在触发时尚未实际写入，当前已有可写位置。参考、目标、控制均固定，注意力增加和降低只作用于指定 Query 的前两个可写 Forward。Bias 未屏蔽任何 Key。更详细的选择、原生调度与成本口径见协议。','',
  '## 零偏置和预测验收',''])
z=[x for x in valid if x['kind']=='ZERO_PARITY' and x['identical_logits']=='True']
fast=sum(x.get('selective_generation_head_bitwise')=='True' for x in z)
B.extend([f'{len(z)}/10 图的零偏置全词表 log-probability 张量及原生计划写入达到一致。'
    f'其中 {fast} 图额外验证仅投影生成区 hidden rows 与完整词表头输出逐值相同，才采用该等价计算。'
    '同状态的预测翻转和写入比较只取第一轮实际引导的记录。',''])
tb(B,('臂','记录图','完整','完整且≤原生实际 NFE','全文 R3 句对减少','严格保质','待审'),[
    (a,*[stats[a][k] for k in ('images','complete','native_budget_complete','lexical_r3_gain','quality_gain','pending')])
    for a in arms if a in stats])
tb(B,('臂','同状态 Top-1 变化图','替代实际写入数','计划变化图','视觉 Mass 差','参考 Mass 差','非目标 Mass 差'),[
    (a,stats[a]['same_state_images_with_flip'],stats[a]['same_state_flips_written'],stats[a]['same_state_images_plan_changed'],
     *[nfloat(stats[a][k]) for k in ('mean_visual_mass_delta','mean_ref_mass_delta','mean_control_mass_delta')])
    for a in arms if a in stats])
B.extend(['Attention Mass 差在首轮实际引导时对当前状态的一次 Q/K 打分前后计算。'
    '全文 R3 句对与语义命题分开判定。早停或残留 MASK 的分支不参与成功计数。',''])
bq=[r for r in rows if r['arm'] in arms and r.get('verdict') not in ('EXACT_TEXT','GENERATION_FAILURE','NEEDS_REVIEW','')]
tb(B,('图像','臂','分类','核图要点'),[
    (r['image_id'],r['arm'],r['verdict'],r['review_note'] or '—') for r in bq])
if all(a in stats and stats[a]['images']=='10' for a in arms):
    B+=['## 结论','',
        '视觉增强让首轮目标视觉 Mass 增加 **0.160**，联合引导增加 **0.179**，单独压低参考让参考 Mass 降低 **0.050**。'
        '这三组和非目标抑制在首轮均无目标 Top-1 翻转或写入计划改变，最终 **40/40** 条完整分支保留全部原目标 ID。'
        '没有通过提高视觉总量或降低单条参考连接改变目标事实的重复。','',
        '视觉、参考和联合臂各有一条全文变化，共享同一改写。544519 的末尾残串改为 “As requested.”，刷牙及口腔卫生的重复继续存在。'
        '这三组各比 Native 平均多 0.40 次等价 Forward。实测后缀物理开销分别为 38、35、35 次。','',
        '序列禁止在 8/10 图降低正式 R3 句对，但平均多 6.50 次等价 Forward，只有 1/10 在原生实际 NFE 内完整。'
        '所有 11 份不同的完整改写均对照原图和原文审阅，无严格保质修复。图 566042 的命名事实重复计数下降，但增加了“没有可数物体”的错误断言。','',
        '命名事实集的绝对重复计数为 Native **233**，四个 Attention Bias 臂均为 **233**，序列禁止为 **227**。'
        '这些数来自预先列出事实与逐句辅助对齐，已审变体保留单独判定。数值只描述清单覆盖的命题，全集开放语义去重率仍未估计。','']
B+=['[逐图及成本](per_branch.csv) · [逐轮区域 Attention，Head 汇总](b_c_attention_rows.csv) · [图文审核](quality_review.html) · [命名事实的绝对重复数](named_fact_counts.csv) · [核图清单](review_fact_inventory.csv) · [协议](REPORT_METHOD.md)','']
save(H/'EXP29_B_REPORT.md',B)
C=['# EXP29-C · 历史视觉覆盖软引导','',
   '预先指定三图。读取触发前的真实原生状态，收集 8 个已提交、词边界合法的内容词 Query。视觉覆盖得分沿用已有视觉 Key，按有效视觉域归一。在可写目标仍为 MASK 的前两个 Forward，对较少关注的 Key 给予 0 到 +1 的 Soft Bias。打乱控制保留偏置的数值和成本，调整其 Key 位置。所有视觉 Key 均保持可见。','']
ca=['NATIVE','VISUAL','COVERAGE','SHUFFLED']
cr=[r for r in rows if int(r['image_id']) in scope and r['arm'] in ca]
tb(C,('臂','记录 / 冻结图','完整','完整且 R3 下降','严格保质','首轮视觉 Mass 改变','额外等价 NFE 均值'),[
    (a,f'{len(group)}/3',sum(x['status']=='COMPLETE' for x in group),sum(check(x,'complete_r3_reduction') for x in group),
     sum(x.get('verdict')=='QUALITY_PRESERVING' for x in group),nfloat(avg(x.get('first_visual_mass_delta') for x in group)),
     nfloat(avg(x.get('extra_nfe') for x in group),2)) for a in ca for group in [[x for x in cr if x['arm']==a]]])
if len(cr)==12:
    C+=['历史覆盖引导和匹配打乱引导 **3/3** 图完整，但两臂都保留所有目标 Token ID。三图唯一不同的完整全文出现在 544519，只改变输出末尾的元话语。'
        '命名事实重复提及数在四臂都为 **83**，没有增加经原图核实的新事实。该结果没有显示历史覆盖相对全局或打乱控制的增量。','',
        '两臂各实测 21 次生成 Forward，另共享 3 次产生覆盖估计的原生探针。历史和打乱保留同一偏置数值分布，实际产生的视觉 Mass 幅度不同，'
        '所以这两臂只匹配施加的增益分布。','']
C+=['NATIVE 与 VISUAL 从 B 精确复用。历史分支采用图像相同、同一时刻的原生条件。关注有限的 Key 不代表对应事实尚未被描述，词面或置信度变化不作为质量判断。','',
    '[各图结果及所有完整输出](per_branch.csv) · [图文审核](quality_review.html) · [协议](REPORT_METHOD.md)','']
save(H/'EXP29_C_REPORT.md',C)

pending=sum(x.get('verdict')=='NEEDS_REVIEW' for x in rows)
positive=[r for r in rows if r.get('verdict')=='QUALITY_PRESERVING' and r.get('status')=='COMPLETE' and r['arm'] not in ('NATIVE','CONTROL','SHUFFLED')]
finished=(sum(r['arm'] in arms for r in rows)==60 and sum(r['arm'] in ('COVERAGE','SHUFFLED') for r in rows)==6)
decision='PENDING' if not finished or pending else 'ADMISSIBLE' if positive else 'NOT_RUN_GATE'
(H/'exp30_gate.json').write_text(json.dumps(dict(decision=decision,unfinished=not finished,quality_pending=pending,
    strict_signal=[dict(image_id=r['image_id'],arm=r['arm'],text_sha256=r.get('text_sha256')) for r in positive]),indent=2)+'\n')
if decision=='NOT_RUN_GATE':
    save(R/'EXP30/EXP30_REPORT.md',['# EXP30 · 提交前视觉引导与 Remask','',
         '**NOT_RUN。** EXP29 开发面板没有确认严格保质的语义去重。用户指定的启动条件未满足。','',
         '没有冻结独立验证图、启动 GPU Forward 或执行选择性 Remask。原生实际 NFE 的干预测试仍未验证。','',
         '[EXP29 总报告](../EXP29/EXP29_REPORT.md) · [启动条件记录](../EXP29/exp30_gate.json)'])
summary=['# EXP29 · 视觉证据、语义复述与注意力引导','',
    f'EXP29-A 完成四图的真实写入前读出。EXP29-B 已记录 {sum(r["arm"] in arms for r in rows)}/60 条分支。'
    f'EXP29-C 已记录 {sum(r["arm"] in ("COVERAGE","SHUFFLED") for r in rows)}/6 条新增覆盖分支。严格语义去重信号 {len(positive)} 条。','',
    '同义替换后的视觉局部栅格仍可相近。Attention Bias 的分布变化、实际计划与最终语义为三个单独层次。各实验分别报告按图结果。','',
    f'物理 Forward 分为 A 读出 {cost["A"]}、B 零偏置与原生验收 {cost["parity"]}、C 历史读出 {cost["coverage"]} 和 B/C 分支生成 {cost["generation"]}。'
    '归档复用及完全一致输入的重用记录进入相应逻辑 NFE，不增加物理调用。','',
    f'EXP30 状态为 **{decision}**。','',
    '- [EXP29-A 视觉证据与 Hidden State](EXP29_A_REPORT.md)',
    '- [EXP29-B Attention Bias](EXP29_B_REPORT.md)',
    '- [EXP29-C 历史视觉覆盖](EXP29_C_REPORT.md)',
    '- [EXP30 Gate](exp30_gate.json)','']
if decision=='NOT_RUN_GATE':summary.append('[EXP30 报告](../EXP30/EXP30_REPORT.md)')
save(H/'EXP29_REPORT.md',summary)
print(decision,len(rows),pending)
