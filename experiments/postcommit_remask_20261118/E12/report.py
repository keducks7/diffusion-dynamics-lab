"""Render E12's archived findings and measured or pending experimental arms."""
from collections import Counter
import csv
from pathlib import Path

from prepare import HERE,BASE,read,write,sha,dec,SOURCE_MANIFESTS

FILES=('e12_candidate_evolution.csv','e12_prediction_persistence.csv','e12_frozen_proposals.jsonl',
       'e12_state_validation.json','e12_recommitment_controls.csv','e12_recommitment_trajectories.csv',
       'e12_quality_review.html','e12_report.md')
LABELS={
 '022_phrase':'022 完整短语','022_sentence':'022 完整句','022_sky_phrase':'022 原生 sky Anchor 短语',
 '022_sky_sentence':'022 原生 sky Anchor 整句','007_lane':'007 Oracle lane Anchor',
 '066_reference':'066 非对称参考隔离','066_ordinary':'066 普通隔离',
 '059_hold':'059 完整段 + Hold','055_full':'055 完整段','069_hold':'069 完整段 + Hold',
}


def load_csv(name):
    with (HERE/name).open() as f:
        return list(csv.DictReader(f))


def show(x):
    return '—' if x is None else str(x).replace('|',r'\|').replace('\n',' ')


def table(head,rows):
    return '\n'.join(['| '+' | '.join(head)+' |','| '+' | '.join(['---']*len(head))+' |']+
                     ['| '+' | '.join(map(show,t))+' |' for t in rows])


def pct(x):
    return f'{float(x)*100:.2f}%' if x is not None and x!='' else '—'


def n_d(z,n,d):
    return f'{z[n]}/{z[d]}' if int(z[d]) else '不可评估'


def main():
    p=read(HERE/'plan.json')
    a=read(HERE/'audit.json')
    v=read(HERE/'e12_state_validation.json')
    original=v['launcher']
    run=original.get('stage','NOT_DEPLOYED')
    source_counts=load_csv('e12_candidate_evolution.csv')
    traces=[z for z in load_csv('e12_prediction_persistence.csv') if z['row_type']=='TRACE']
    group=Counter(v['trace'] for v in source_counts)
    assert set(group)==set(LABELS) and len(traces)==len(LABELS)
    statuses=Counter(z['candidate_class'] for z in source_counts)
    outcomes=a['controls']
    valid=[z for z in outcomes if z['status']=='MEASURED']
    b1=[z for z in valid if z['arm']=='B1']
    reviewed=bool(valid) and all(z.get('quality_layer') not in ('PENDING_FACT_REVIEW',None) for z in valid)
    costs=a['gpu']
    if run=='waiting_stable_free_memory':
        mem='、'.join(f"{k} 号卡 {z['free_MiB']:,} MiB" for k,z in original.get('cards',{}).items())
        progress=f'E12-A 已完成。E12-B/C 已冻结两图方案，22986 最近检查 {mem}，仍在等待空卡，暂无 GPU 实测。'
    elif run=='complete':
        progress=f'E12 的固定 GPU 执行已结束，保存 {len(valid)} 个有效比较臂，事实审阅{"已完成" if reviewed else "待完成或当前没有可审阅结果"}。'
    else:
        progress=f'E12-A 已完成。GPU 入口状态为 {run}，各臂状态见下表。'
    t=[]
    for z in traces:
        t.append((LABELS[z['trace']],group[z['trace']],z['observed_positions'],z['first_frame_changed'],
                  n_d(z,'pcr_next_mask_numerator','pcr_next_mask_denominator'),
                  n_d(z,'pcr_including_commit_numerator','pcr_including_commit_denominator'),
                  n_d(z,'same_first_changed_final_numerator','same_first_changed_final_denominator')))
    skyrows=[]
    for k,x in p['sky_state_equivalence'].items():
        no_mask_inside=next(z for z in x if not z['inside_target_differences'])
        first=x[0]
        skyrows.append((LABELS[k],sum(z['same_full_input'] for z in x),len(x),first['inside_target_differences'],
                        no_mask_inside['forward'],no_mask_inside['outside_target_differences'],
                        no_mask_inside['same_target_provisional_ids']))
    gates=[]
    for s in p['states']:
        archive=next(x for x in v['states'] if x['label']==s['label'])
        gates.append((LABELS[s['label']],s['forward'],s['phrase'],s['selected'],s['quota'][0],
                      s['remaining_forward'],s['controls']['B2'],pct(s['confidence_gap_mean_B2']),
                      s['controls']['B3'] or '无合格连续普通段',archive['gpu']['status']))
    measured=[]
    for r in outcomes:
        kept=r.get('candidate_ids_kept')
        measured.append((LABELS[r['label']],r['arm'],r['status'],f"{kept}/{r['candidate_k']}" if kept is not None else '—',
                         r.get('other_target_changed_vs_B0'),r.get('official_sentence_pairs'),
                         r.get('native_sentence_pairs'),pct(r.get('r1_word_coverage')),pct(r.get('r2_word_coverage')),
                         r.get('release_forward'),r.get('logical_nfe'),r.get('actual_suffix_model_calls'),
                         round(r['seconds'],3) if r.get('seconds') is not None else None,r.get('quality_layer')))
    q3='NOT_RUN'
    q4='NOT_RUN'
    q5=('NOT_RUN' if not b1 else 'INCONCLUSIVE' if any(z['other_target_changed_vs_B0'] for z in b1)
        else 'NOT_SUPPORTED')
    q6='NOT_RUN' if not b1 else 'INCONCLUSIVE'
    if b1:
        q3='SUPPORTED' if all(r['candidate_ids_kept']==r['candidate_k'] for r in b1) else 'INCONCLUSIVE'
        for m in b1:
            cmp={r['arm']:r for r in valid if r['label']==m['label']}
            if 'B0' in cmp and 'B2' in cmp:
                q4='INCONCLUSIVE'
        if reviewed:
            q6='SUPPORTED' if any(z.get('quality_layer') in ('D','E') for z in b1) else 'NOT_SUPPORTED'
            if q6=='NOT_SUPPORTED' and q4=='INCONCLUSIVE':
                q4='NOT_SUPPORTED'
    findings=[]
    if reviewed and run=='complete':
        findings=[
            '**022：候选被保留，剩余靶段没有联动变化。** B1 最终保留 2/2 个候选 ID，B0/B2 各保留 1/2，后者全文逐 ID 相同。'
            'B1 的其它 6 个靶位置相对 B0 均不变，靶段之外有 12 个 ID 变化。输出重新写到多个窗洞，原生已经包含这项事实。'
            'B1 出现 windows windows 和 tower tower，内容 R1 覆盖为 3.60%，原生与 B0/B2 均为 1.82%。'
            '三条新运行的臂均消除原生的一对逐字整句重复，质量均归 C。','',
            '**066：同配额改动提交位置，最终全文收敛到相同 ID。** B0/B1/B2/B3 均保留 3/3 个候选 ID，'
            '其它 21 个靶位置以及全文均逐 ID 相同。四臂都在 F49 显式恢复同一参考段。'
            '右侧刷子的描述可核实，但同一事实已经出现在原生及当步可见文本。原洗手盆句仍在全文另一位置出现，'
            '四臂均有 4 对正式整句重复，与原生相同。质量均归 B。','',
            '两张图的 B1 保质部分或完整修复为 0/2。全部七个有效臂只有三种最终输出。'
            '022 的 B2 概率匹配较弱且缺 B3，因此候选保留的优势只能按本次冻结坐标解释。066 给出同 K 普通对照，'
            '这个对照与 B1 的最终文本完全一致。没有观察到候选之外的协调新增内容。','',
        ]
    if costs:
        assert sum(z['actual_suffix_model_calls'] for z in valid)==costs['actual_forwards']
    result=[
        '# E12 · Context-conditioned Remasking 与 Coherent Span Recommitment','',
        '**'+progress+'**','',
        '## E12-A · 归档候选与持久率','',
        table(['轨迹','逐轮状态','首轮已观察目标位置','首轮 Top-1 改变','PCR，仅下一轮仍为 MASK','PCR，含本轮自然提交','首轮新 ID 等于最终 ID'],t),'',
        f'重建 {len(source_counts)} 个真实输入与提交状态，核对已提交位置、MASK、目标区 Top-1/Top-5、实际提交与最终 ID。'
        '分母是首轮 Top-1 不等于旧 ID 且可观察的位置，不把外加强制 Anchor 改写计入模型新预测。'
        '仅下一轮仍为 MASK 的 PCR 忽略当轮已提交位置；含提交 PCR 在已提交位置上比较写入 ID 与本轮预测。'
        '另按位置记录首次变化后连续同 ID 轮数，回到旧 Top-1 的时刻和提交时刻。',
        '',
        '历史归档保留目标区的完整 MASK 预测，以及其它位置的实际提交。区外仍为 MASK 但未提交的位置缺少逐轮 Top-1/Top-K，'
        '保留缺失标记。带强制 Anchor 的首轮也缺少无干预的完整提交排序；记录实际提交及其来源。',
        '',
        '### 可复核的词级轨迹','',
        table(['状态','当步局部 Top-1','后续变化','解释'],[
           ('022 完整短语 F26','casting a sense of depth to the tower','F27 改为 adding a sense of depth to the scene，F28 又换成 tranquility','修饰语改变，主要仍是场景观感。'),
           ('022 sky 短语 F27','creating a striking contrast against the night sky','F27 的 86、87 未提交。F28 striking 仍在，contrast 改成 silhouette，随后自然提交','证明候选替换发生在真实续推。两种局部用词都可读，质量退化原因仍需反事实。'),
           ('022 完整句 F30','The tower is set against a blue sky','blue 延后至 F31，仍进入最终输出','较具体的蓝色是可核实属性细化，当前可见文本已写暗天空。'),
           ('066 参考隔离 F42','The toilet brush is positioned to the right of the toilet','brush、is 当轮提交，positioned 维持预测并在 F46 提交','出现局部可读替换，右侧马桶刷已在同一输入后部描述中可见。'),
           ('066 普通隔离 F43','The silver can is located to the right of the toilet','其后句子回到原洗手盆模板','silver can 无充分图像证据。同句仍保有未核实方位模板。'),
           ('007 lane F21','on the left side of the lane','原左右模板仍在','末词由此前 Anchor 提供，预测未建立新的可信指代。'),
           ('059 Hold F35','To solve the image, I will identify the the elements','后续保留分析元话语和残余句法','不满足视觉内容候选条件。'),
           ('055 完整段 F63','The building is part on a gray roof ...','最终灰顶变成灰墙，语法问题仍在','局部 roof 已有可见文本提及，未冻结第三个实例。'),
           ('069 Hold F35','The toilet is positioned in the center of the bathroom ...','模板已在原可见上下文中，局部名词反复变化','可读部分依然复述，未冻结第三个实例。')
        ]),'',
        f"逐轮局部标签计数为 {dict(statuses)}。A 为旧重复结构，B 为不完整或不合法替代，"
        "C 为合理的局部片段但沿用已出现事实，D 允许已描述景物属性的潜在细化。"
        "不含活跃靶 MASK 的帧与元话语另标。分类只用当轮输入和 Top-1，并在解释中再对照最终轨迹。",
        '',
        '### 022 的 E10-B 与实际 sky 续推','',
        table(['轨迹','完全同状态帧','实际帧数','首轮靶内差异位置','首次靶内相同 F',
               '该帧外部差异位置','该帧拼接预测同 ID'],skyrows),'',
        '两条 E10-B 单帧在所有实际续推帧中均无完整状态匹配。首轮 C 的 Anchor 槽位还为 MASK。'
        '下一轮该槽位写入 sky 时，靶段外已有新的自然提交。022 短语 F27 的 contrast 是真实续推自身产生的候选，'
        '不能将 E10-B 的反事实措辞直接视为原生 C 破坏的同状态候选。',
        '',
        '## E12-B · 冻结的同配额对照','',
        table(['状态','F','冻结词组','优先位置 B1','首轮配额','剩余 Forward','匹配位置 B2','平均置信度差','B3 连续普通段','GPU 状态验证'],gates),'',
        '先核对同一状态的完整输入及目标 Top-5，B0 必须逐轮复现归档。候选用当步真实 Top-1，先占本轮已有名额，'
        '余量按历史置信度策略填充。所有后续轮返回原规则，066 继续隔离同一参考段并等待自然提交后按原协议显式恢复。'
        '022 已经存在的 sky Anchor 留在原位置。两组 B2 均报告实际概率差；022 无合法的同 K 普通连续短语，066 的介词短语是弱 B3。',
        '',
        '## E12-C · 续推、轨迹和质量','',
        table(['状态','臂','状态标记','候选 ID 保留','其它靶 ID 相对 B0 改变','最终整句对','原生整句对','R1 覆盖','R2 覆盖',
               '显式恢复 F','逻辑 NFE','实际 Forward','续推秒','质量'],measured),'',
        '被优先提交的自身 ID 保留属于干预定义。另核对其它目标位置是否形成相容新内容、原图事实是否保存，'
        '并以无 Remasking 的原生全文作 D/E 质量标准。整体保留 EOS，实际 Forward 单列首帧共享、后续重算和诊断。',
        '',
        *findings,
        f"22986 的 0 号卡实测 {costs['actual_forwards']} 次语言模型 Forward。两图分叉首帧共 2 次，计入各自 B0；"
        f"其余 103 次用于后续真实续推。峰值 PyTorch reserved {costs['peak_reserved_mib']:.0f} MiB。" if costs else
        '本轮尚无 GPU 结果和实际 Forward 记录。图文页当前含原图、原始全文及待运行分支状态。','',
        '## 统一判断','',
        table(['问题','判断','依据'],[
           ('Q1 · 真实续推曾形成合理候选？','SUPPORTED','022 F27 和 066 F42 有局部连贯替换。来自两张图的冻结候选均未新增独立可核实事实。'),
           ('Q2 · 合理候选逐步提交时退化？','INCONCLUSIVE','022 有 contrast → silhouette 的实际替换，066 的局部谓语却持续到提交。归档无法判断自然提交是否导致质量退化。'),
           ('Q3 · 同配额的结构化提交能保护候选？',q3,'022 的候选自身为 2/2 对 1/2，066 各臂均 3/3。该保留直接来自优先提交。' if reviewed else '候选与其它位置分开审计。'),
           ('Q4 · 是否优于同 K 对照？',q4,'022 的候选 ID 保留增加，两个 B1 都没有保质增益。066 的 B1 与两个对照全文逐 ID 相同。' if reviewed else '待匹配对照结果。'),
           ('Q5 · 其它位置能否形成协调新内容？',q5,'两例的其余靶位置相对 B0 均无最终 ID 改变。' if reviewed else '待其余目标位置和全文核查。'),
           ('Q6 · 是否质量保持型修复？',q6,'使用同一原图和无修订的原生输出核查。')
        ]),'',
        ('当前停止扩大结构化提交规模。022 的主要限制是局部候选未提供新的独立视觉事实，066 的限制是全文中的语义冗余。'
         '两例的最终结果均缺少支持自动选择器的质量证据。' if reviewed else
         '保留两图及同配额对照。实测与图文审阅完成后再判断自动候选选择。'),
        '',
        '[逐帧候选](e12_candidate_evolution.csv) · [预测持久率](e12_prediction_persistence.csv) · [冻结候选](e12_frozen_proposals.jsonl) · '
        '[输入及状态验证](e12_state_validation.json) · [对照结果](e12_recommitment_controls.csv) · [续推轨迹](e12_recommitment_trajectories.csv) · '
        '[图文核查](e12_quality_review.html) · [运行清单](e12_manifest.json)',''
    ]
    (HERE/'e12_report.md').write_text('\n'.join(result))
    for stage,manifest in SOURCE_MANIFESTS.items():
        assert sha(BASE/stage/manifest)==p['source_manifests'][stage]
    complete=run=='complete' and costs is not None and (not valid or reviewed)
    evidence=HERE/'evidence'
    extra=('quality_notes.json','e12_gpu_evidence_sha256.txt','e12_gpu_evidence.tar.gz')
    write('e12_manifest.json',dict(experiment='E12',date_local='2026-11-28',
        status='complete_fixed_scope' if complete else 'in_progress',archive_CPU='complete',
        gpu_stage=run,frames=len(source_counts),traces=len(traces),images=len({z['case'] for z in traces}),
        states=len(p['states']),weights='Same pinned LLaDA-V and SigLIP2 as E10 and E11',tokenizer_sha256=p['tokenizer_sha256'],
        seed=p['seed'],actual_forwards=costs['actual_forwards'] if costs else None,
        source_manifests=p['source_manifests'],plan_sha256=sha(HERE/'plan.json'),
        geometry_and_gpu_history={z['label']:z['gpu'] for z in v['states']},launcher=original,
        measurements=costs,
        quality_layer_counts=dict(Counter(z['quality_layer'] for z in valid)),
        worker_evidence_sha256={str(f.relative_to(evidence)):sha(f) for f in sorted(evidence.rglob('*')) if f.is_file()},
        supplementary_sha256={f:sha(HERE/f) for f in extra if (HERE/f).is_file()},
        deliverable_sha256={f:sha(HERE/f) for f in FILES}))


if __name__=='__main__':
    main()
