"""Publish the fixed-case E9-R findings and document all cost buckets."""
from collections import Counter
from functools import reduce
from statistics import mean,median
from pathlib import Path
import csv,sys

from analyze import HERE,BASE,read,sha,json_out,TK,MASK,EOS
from deliver import md

def pct(z):
    return None if z is None else f'{100*z:.1f}%'

def num(z,d=4):
    return None if z is None else f'{z:.{d}f}'

def short(case):return case[-3:]

def flag(y):
    return None if y is None else '是' if y else '否'

def r_metrics(x):
    return '/'.join(str(int(x[k])) for k in ('content_r1','content_r2','content_sentence_r3')) if 'content_r1' in x else '—'

def branch_table(rows,kind):
    support=[]
    for x in rows:
        w=x.get('remask')
        q=x.get('visual_quality',{})
        restored=x.get('original_ids_restored')
        original_actual=x.get('final_diff')
        if w is None: k=None
        else:k=len(w)
        status=x['status']
        nfe=x.get('logical_nfe')
        rho=f'{restored}/{k}' if k and restored is not None else None
        if kind=='early':
            first=[x['chapter'][3:],short(x['case']),x['branch'],k,x.get('commit_deferral')]
        else:
            first=[short(x['case']),x['branch'],k,x.get('hold'),x.get('anchor')]
        support.append(first+[status,nfe,rho,flag(x.get('target_span_equal_at_frozen_slots')),r_metrics(x),x.get('sentence_pairs'),
            flag(x.get('new_r3')),flag(x.get('repeat_relocated')),original_actual,flag(q.get('quality_loss')),x.get('effective')])
    first=('触发','图','分支','T2M K','首步延迟提交') if kind=='early' else ('图','分支','T2M K','Hold','Anchor 位')
    return md(first+('状态','逻辑 NFE','复写旧 ID','固定短语仍相同','R1/R2/R3','全文整句对','新增 R3','迁移','最终 ID 变化','质量损失','实质修复'),support)

def write_report():
    a=read(HERE/'analysis_data.json')
    data=read(HERE/'plan.json')
    v=read(HERE/'e9r_state_validation.json')
    e=read(HERE/'evidence/run/complete.json')
    arms=a['outcomes']
    measured=[x for x in arms if x['status'].startswith('MEASURED')]
    count=Counter(x['effective'] for x in measured)
    assert len(measured)==27 and count=={'NO_EFFECTIVE_REPAIR':27}
    starts=[]
    for s in data['states']:
        case=s['case']
        q=v[case]
        starts.append((short(case),q['first'],q['last'],q['actual_native_diagnostic_forwards'],
                       q['final_ids_exact'],q['raw_eos'],
                       f'{max(t["max_abs_archive_probability_difference"] for t in q["scores"]):.6g}',
                       q['early_token_boundary_gate']))
    refer=[]
    for s in data['states']:
        for z in s['stages']:
            n=z['matching']['normal']
            refer.append((short(s['case']),z['stage'],z['forward'],z['span'],z['reference'],z['remaining'],
                           z['quotas']['quotas'],n['positions'],n['mode'],n['mismatch']))
    totals=Counter()
    for q in e['cases'].values():totals.update(q['forwards'])
    visible=a['unique']
    assert sum(len(x) for x in visible.values())==22 and sum(len(x) for x in read(HERE/'quality_notes.json').values())==20
    text="""# E9-R · 完整跨度 Remasking、延迟重去噪与后置 Anchor

**完整撤销能打破 022 的逐字整句复制，也能让 007 在 Hold 下失去原句签名。但两张固定图的 27 个实测分支均未达到质量保持型修复。** 022 的完整撤销、Hold 与早期分支出现新的病句、含混关系或原有细节损失。007 的 Hold 改变了远处重复，局部七词依旧全部恢复。选定后置 Anchor 对固定短语预测产生小幅分布变化，幅度未超过所配普通 Anchor，也未带来有效修复。

## R0 · 原生状态、几何与验收

"""
    text+=md(('图','首次实际复现 F','最后 F','诊断 Forward','最终 IDs 精确一致','EOS','已提交概率最大历史差','在线风险复现'),starts)
    text+="\n"+md(('图','状态','原生写入 F','形成副本坐标','参考副本坐标','剩余原生 Forward',
                    '干预配额','普通对照坐标','普通对照类型','匹配误差'),refer)+"""

文本起点、原始图像 SHA、预填充 Embedding、绝对位置、词边界及每步原生提交 ID 均通过验收。022 的 8 Token 短语与 17 Token 整句，007 的 7 Token 短语与 13 Token 整句和冻结范围一致。007 直接从 F7 复演到终态，用同一条真实续推验证 F15、F17 和 F32；022 从 F24 开始。007 的概率差与 E7 既有记录相同，保留原来的严格 ID、位置和状态链标准。

普通跨度优先取可验完整词。022 短语有连续同 K 对照。007 短语及两种整句改用预先固定的合法普通 Token 集合，其连续性、位置、年龄或上下文不同。任何优劣只作探索性比较。

## R1 · 完整短语及完整句

"""
    text+=branch_table([x for x in arms if x['chapter']=='R1_phrase'],'late')+'\n'
    text+=branch_table([x for x in arms if x['chapter']=='R1_sentence' and x.get('logical_nfe')==32],'late')+'\n'
    text+="""### 生成后修订，独立的额外 4 Forward

"""+branch_table([x for x in arms if x.get('logical_nfe')==36],'late')+"""

022 的 K8 完整短语分支，8 位中 2 位恢复原 ID，全文正式整句对从 1 到 0，而 K1、K3、普通 K8 均保留原句。它把另一段写成了天空倒影和不完整的窗洞描述，原图缺乏可核验的倒影信息。022 在 F27 已形成整句，K17 的 37 个待填位置按 [8,8,7,7,7] 分配，5 次原生续推可以填满。原句消失，随之出现 windows on the windows，塔身材料陈述被替换。

007 的 K7 短语 7/7 原 ID 恢复，最终完整 IDs 与原生相同。F32 后 K13 全句修订在额外四轮内 13/13 恢复，全文仍有五对正式 R3。同预算普通修订也保留五对。该 36 轮结果与原生预算内分开计量。固定坐标词序差异、正式 R3 和人工语义重复是独立判据。022 部分输出回环不足，表中仍保留整篇文字的正式整句对数，不把坐标无法证实改写为确认修复。

## R2 · 延迟重新提交

"""
    focused=[z for z in a['holds'] if z['active_span_masks'] and z['forward']<= (28 if z['case'].endswith('022') else 21)]
    text+=md(('图','分支','F','仍为 MASK 的范围','旧 ID 平均概率','旧 ID 最低概率','旧 ID 为 Top-1','上下文写入'),
       [(short(z['case']),z['branch'],z['forward'],z['active_span_masks'],num(z['original_probability_mean']),
         num(z['minimum_original_probability']),f'{z["original_top1_n"]}/{z["original_top1_den"]}',len(z['context_writes'])) for z in focused])
    identities=[(short(c),q['identity_check']['equal_raw_logits'],q['identity_check']['max_abs_raw_logit_gap'],q['identity_check']['extra_diagnostic_forwards']) for c,q in v.items()]
    text+="\n"+md(('图','完全相同输入重算 raw logits','最大绝对差','额外诊断次数'),identities)+"""

完整短语在两案均使用同一套重分配配额比较 H0、H1、H3。022 的 40 个 MASK 每轮提交 5，007 的 67 个 MASK 为前 7 轮各 5、后 8 轮各 4。两案 H3 在保护期分别允许 15 个范围外位置写入。H3 的释放发生在 022 F28 与 007 F21，释放前比较的都是同一整组未提交位置。

022 在 H3 的 F25–F28 旧 ID 平均概率轨迹为 0.1164、0.0931、0.1230、0.1207，旧词并未恢复为整段高置信度。007 的对应轨迹为 0.6877、0.7714、0.8041、0.8472，释放时 7/7 已再次以旧 ID 为 Top-1。007 的 H1 和 H3 都恢复原短语并收敛到同一终态。全文正式整句对数从 5 到 1，但新右侧句替换了原循环，语义仍重复。相同输入的身份检查逐元素一致。该试验中的预测变化来自新写入的上下文，未观察到不改变输入的额外 Forward 能自行修订。

## R3 · 固定状态的后置 Anchor

"""
    by=Counter()
    diagnostics=a['anchor_diagnostics']
    condition=[]
    for cond in ('native_anchor','matched_anchor'):
        z=[x for x in diagnostics if x['condition']==cond]
        condition.append((short(z[0]['case']),cond,z[0]['anchor_position'],z[0]['anchor_word'],len(z),sum(q['top1_flip'] for q in z),
                       num(median(q['js_nats'] for q in z),6),num(mean(q['old_p_after']-q['old_p_before'] for q in z),6)))
    text+=md(('图','干预','提交坐标','原生 Top-1','Query','Top-1 翻转','JS 中位数 nat','平均旧 ID 概率差'),condition)
    selected=[(short(z['case']),z['label'],z['position'],z['word'],num(z['confidence']),
             flag(z['whole_word_verified']),z['selection']) for z in a['candidates'] if z.get('selection')]
    text+="\n"+md(('图','候选阶段','位置','词','原生概率','完整词边界已证实','选中角色'),selected)+"""

022 在 F24 后位置 92–126 无 MASK，所有外部 Anchor 分支保留为无合法候选，内部 Anchor 依赖外部实验，未产生有效支持。007 固定状态选 position 103 的 located，对照是 position 88 的 a。先测后方保持 MASK，再分别只写一个候选，共三次离线 Forward。未更新目标和任何其他 Token，没有改变 Attention Mask。两种写入都只翻转 1/7 个目标位置，普通对照的 JS 和旧 ID 概率变化幅度反而更大。

局部回环无法证明这两个后置候选的完整词边界。按冻结优先级，合法原生词形仍可入选，但不能当作已证实的独立新视觉语义。另有词类差异，外部对照的坐标相差 15、原生置信度差约 0.018。逐层对参考副本、Anchor 以及视觉区域的注意力以真实 Q/K 重建，保存质量和键数，无法据此证明传递机制。007 未找到自然 Top-1 中既完整合法、又不同于旧 ID 的内部内容词，未使用 Top-2 或替代候选。

## 组合消融 · A–F 与同等待对照

"""
    text+=branch_table([x for x in arms if x['chapter']=='R1_phrase' and x['branch'] in ('native_reference','full_phrase') or x['chapter'] in ('R2_hold','R3_R5_anchor')],'late')+"""

A 为 Native，B 为完整短语立即恢复，C 为 H3，D 为最小等待一轮加外部 Anchor，E 为 H3 加外部 Anchor，F 为 H3 加普通 Anchor。H1 是 D 的同等待对照。007 的 D/E/F 全部保证 7 个目标位置在 Anchor 入上下文后仍是 MASK。D/E/F 的原目标 7/7 均恢复。D 相对 H1 增加正式整句对，E 的 4 对也高于 C 和 F 的 1 对。没有观察到 Anchor 与 Hold 的协同修复。022 的外部组合不可执行，不能把缺测视为跨图负结果。

## R4 · 萌芽阶段撤销及提交延迟

"""
    text+=branch_table([x for x in arms if x['chapter'].startswith('R4')],'early')+"""

007 F7 是 E7 的另一组早期局部重复。形成副本 [15,19) 已提交一位，其余三位先保持 MASK。Early Full-span 和 Early Hold 的正式整句对均为 0，但前者仍保留所测局部风险短语，后者变成严重的 a. is. 句法循环。Anchor-only 也得到正式整句 0 对，增加部分可辨车流细节，不过反复重述 on the the side。早期撤销加同位置 Anchor 的文本反而新增 13 对正式重复。F15 目标相关风险的四位尚未写入，实际 K=0。三条带 Anchor 的最终 IDs 完全相同，包括 Anchor-only，确认这一效果无需 T2M，也未产生充分修复。

022 F24 的早期分支是真实提交前试验。撤销五个既有位置，另将原计划三位延迟写入，未用终点整句范围扩大选位。两臂都把逐字整句对降为 0，但仍用不同措辞多次说明背景有树，且出现信息和句法问题。该图的早期外部 Anchor 无合法后置位置。

## 成本与证据边界

"""
    text+=md(('资源记录','实际语言 Forward'),[
        ('原生状态验收',totals['native_qualification']),
        ('原生预算内各分支的新执行',totals['native_budget_branches']),
        ('生成后修订额外执行',totals['extra_revision']),
        ('相同输入身份诊断',totals['identity_diagnostic']),
        ('离线 Anchor 条件反事实',totals['offline_anchor_probes']),
        ('总计',e['actual_total_forwards'])])+"""

所有原生预算内分支有 32 个逻辑生成 Forward，终态无 MASK，EOS 在 127；额外修订的两分支各为 32+4。新分支共享的确切相同状态来自本轮即时计算，缓存命中另外记录。诊断 Forward 独立计入实际开销，不代表在线方法额外成本为零。历史 Native、K1 与部分跨度只读取。27 个实测分支中，25 个处于原生预算内，两个为额外修订。包含历史参考共有 22 个不同终态，20 个改变的终态已按原图和全文做助手定性配对核对。图文质量判断覆盖显著错误和原图信息，不作人类盲评或总体估计。

原始图景差异、普通 K 位置匹配不足、Anchor 词类和词边界不齐都会限制因果解释。样本是两张预先使用过的图片，同图多个 Forward 相关。所有历史 E1–E9 和 NOT_RUN 决策原样保留。没有触发独立图测试，也未追加 Hold 时长、Anchor 数量、替代 Token 或 Logit Penalty。

## 统一判断与后续研究

"""+md(('问题','判断','证据'),[
 ('Q1 · 完整跨度能否优于此前局部跨度','SUPPORTED（仅逐字破坏）','022 K8/K17 打破整句签名，007 不变。质量保持型修复为 NOT_SUPPORTED。'),
 ('Q2 · 多轮是否改变旧 ID 置信度','SUPPORTED','007 在三轮 Hold 中持续上升，022 波动且整体偏低。'),
 ('Q3 · 延迟是否产生持续预测改变','SUPPORTED（局部、依病例）','022 多位最终改变。007 即使其他位置变化，旧短语仍 7/7 恢复。'),
 ('Q4 · 后置 Anchor 能否明显改变目标预测','INCONCLUSIVE','007 仅 1/7 翻转，JS 很小。022 无合法外部候选。'),
 ('Q5 · 是否优于普通后方提交','NOT_SUPPORTED','普通 Anchor 的 JS 更大，最终不劣于选中 Anchor。'),
 ('Q6 · Hold 与 Anchor 是否协同','NOT_SUPPORTED','仅有的可比图上，组合未减少语义循环，正式整句对反而高于单独 Hold。'),
 ('Q7 · 萌芽干预是否更有效','NOT_SUPPORTED（有效修复）','早期显著改变终态，但有残留局部重复、近义重复或语法损伤。F15 K=0 单列。'),
 ('Q8 · 效果是否必须依赖 T2M','NOT_SUPPORTED','F15 带 Anchor 的两组与 Anchor-only 输出完全一致。F7 各组差异大，无法据此确证独立收益。'),
 ('Q9 · 原生预算内是否有效修复','NOT_SUPPORTED','25 条预算内分支无一达到同时去重、无替代重复和质量保持。')
])+"""

现有结果支持将「发生单词替换」与「产生有图像所指的新关系」分开验证。完整跨度能松动旧句，Hold 在不同状态中可分别削弱或强化恢复。后置 Anchor 的机制证据仍局限于一次固定现实配对。任何后续确认都需预先规定可核实的内容锚点并保留 Anchor-only 和同量普通写入对照。

[状态验收](e9r_state_validation.json) · [完整跨度对照](e9r_full_span_comparison.csv) · [旧 ID 置信度](e9r_confidence_recovery.csv) · [Top-5](e9r_topk_candidates.jsonl) · [Hold 时间线](e9r_hold_trajectories.csv) · [Anchor 候选](e9r_anchor_candidates.csv) · [Anchor 配对](e9r_anchor_counterfactual.csv) · [注意力](e9r_anchor_attention.csv) · [萌芽阶段](e9r_early_span_results.csv) · [组合消融](e9r_combined_ablation.csv) · [置信度热图](e9r_confidence_heatmap.html) · [图文核对](e9r_quality_review.html) · [清单](e9r_manifest.json)
"""
    (HERE/'e9r_report.md').write_text(text)

def manifest():
    plan=read(HERE/'plan.json')
    gpu={}
    for line in (HERE/'evidence_sha256.txt').read_text().splitlines():
        h,path=line.split()
        assert sha(HERE/'evidence'/path)==h
        gpu[path]=h
    local_old={
        'e7_manifest_sha256':BASE/'E7/e7_manifest.json','e9_manifest_sha256':BASE/'E9/e9_manifest.json',
        'e5f_manifest_sha256':BASE/'E5-F/e5f_manifest.json','e6_gate_sha256':BASE/'E6/e6_structured_gate.json',
        'e5d2_gate_sha256':BASE/'E5-D/e5d_repair_gate.json'}
    for key,path in local_old.items():assert sha(path)==plan['preserved'][key]
    assert sha(HERE/'plan.json')==gpu['plan.json']
    a=read(HERE/'analysis_data.json')
    out={p.name:sha(p) for p in HERE.glob('e9r_*') if p.name!='e9r_manifest.json'}
    json_out('e9r_manifest.json',dict(
        stage='completed_fixed_cases',host='server22986',GPU=1,case_count=2,native_budget_measured_arms=25,post_revision_measured_arms=2,
        effective_repair_count=0,old_reports_preserved=plan['preserved'],
        cases=[s['case'] for s in plan['states']],model='LLaDA-V',vision_model='SigLIP2',
        model_revision='a10ba1790083e10e07cfcab6e7be93e1823f5792',vision_revision='e8e487298228002f3d8a82e0cd5c8ea9c567f57f',
        source_lock=plan['source_lock'],tokenizer_sha256=plan['tokenizer_sha256'],
        plan_sha256=sha(HERE/'plan.json'),gpu_evidence_tar_sha256=sha(HERE/'gpu_evidence.tar.gz'),
        run_execution=read(HERE/'evidence/run/complete.json'),single_case_s128_or_additional_images=False,
        extra_probabilistic_anchors='no Top-2 or deliberate substitute',additional_cases='NOT_RUN_no_effective_triage_case',
        deliverable_sha256=out,gpu_evidence_sha256=gpu,
        supplementary_sha256={filename:sha(HERE/filename) for filename in ['analysis_data.json','all_branch_results.csv',
            'quality_notes.json','visual_review_short.json','freeze_e9r.py','analyze.py','report.py','deployment.tar.gz']}))
if __name__=='__main__':
    write_report()
    manifest()
