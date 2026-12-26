"""Produce the EXP20 audit report and a reviewable COCO100 side-by-side artifact."""
from collections import Counter,defaultdict
import csv
from html import escape
import json
from pathlib import Path
from statistics import mean

from taxonomy import H,R,jl,write_csv

def csv_read(path):
    with (H/path).open() as stream:
        return list(csv.DictReader(stream))

def image_macro(rows,key):
    groups=defaultdict(list)
    for r in rows:
        v=r.get(key)
        if v is not None and v!='':
            groups[r['image_id']].append(float(v))
    return mean(mean(xs) for xs in groups.values()) if groups else None,len(groups)

def formatted(x,digits=3):
    return '—' if x is None else f'{x:.{digits}f}'

def main():
    a=csv_read('EXP-A/type_counts.csv')
    raw=jl(H/'EXP-B/offline_outputs.jsonl')
    comparisons=csv_read('EXP-B/historical_comparator_rows.csv')
    timelines=csv_read('EXP-C/retrospective_stages.csv')
    stages=csv_read('EXP-C/retrospective_stage_metrics.csv')
    reviewed=csv_read('EXP-C/reviewed_virtual_events.csv')
    ctl=csv_read('EXP-C/controls_virtual.csv')
    transient=csv_read('EXP-C/lexical_transient_controls.csv')
    interventions=csv_read('EXP-C/intervention_stages.csv')
    edits=csv_read('EXP-B/edit_audit.csv')
    gt={(r['image_id'],r['arm']):r for r in raw}
    act={(i,a):[r for r in edits if int(r['image_id'])==i and r['arm']==a] for i,a in gt}
    arm_metrics={}
    for arm in ('A','C','D'):
        r=[x for x in raw if x['arm']==arm]
        arm_metrics[arm]=dict(denom=len(r),redundant=sum(x['redundant_determinate'] for x in r),
                              determinate=sum(x['determinate_mentions'] for x in r),
                              image_positive=sum(x['redundant_determinate']>0 for x in r),
                              correct=sum(x['unique_correct'] for x in r),errors=sum(x['error_mentions'] for x in r),
                              R1=sum(x['R1'] for x in r),R2=sum(x['R2'] for x in r),R3=sum(x['R3'] for x in r),
                              good=sum(x['strict_faithful_improvement'] for x in r))
    cohort=[]
    for arm in ('E','F'):
        group=[r for r in comparisons if r['method']==arm]
        cohort.append(dict(method=arm,images=len(group),native_redundant=sum(int(r['native_redundant']) for r in group),
                           endpoint_redundant=sum(int(r['after_redundant']) for r in group),
                           correct_retained=sum(int(r['retained_correct']) for r in group),
                           new_correct=sum(int(r['after_correct'])-int(r['retained_correct']) for r in group),
                           strict_improvements=sum(r['strict_review_improvement']=='True' for r in group)))
    write_csv(H/'EXP-B/oracle_cohort_summary.csv',cohort)
    kept=arm_metrics['A']['correct']
    delta={k:arm_metrics['A']['redundant']-r['redundant'] for k,r in arm_metrics.items()}
    t3=next(r for r in a if r['type']=='T3')
    s=['# EXP20 保质去重、最小编辑和语义形成时序','',
       f'COCO100 的 377 次确定重复提及中，保守的整句删除移除 {delta["C"]} 次（{delta["C"]/377:.1%}）。再处理 25 个混合句，累计移除 {delta["D"]} 次（{delta["D"]/377:.1%}），在 {arm_metrics["D"]["good"]}/100 张图上达到本轮的保质改善判定。两种离线编辑都保留 EXP4 清单中的全部 {kept} 个逐图独立正确事实，没有加入新的视觉命题。',
       '',
       '## EXP20-A 可修复类型','',
       '| 类型 | 图像数 | 标注句段 | 确定重复提及 | 首次正确事实保护需求 | 内容审计允许整句删除 |',
       '| --- | ---: | ---: | ---: | ---: | ---: |']
    for r in a:
        s.append(f'| {r["type"]} | {r["images"]} | {r["clauses"]} | {r["determinate_repeated"]} | {r["protected_supported"]} | {r["semantic_safe_delete_candidates"]} |')
    s+=['',
        '分类从原文及 EXP4 原子事实冻结。类型的图像分母均为 100，同一图可属于多类。T1 为完整字面重复，T2 为可分离的同义复述，T3 为重复混合首次正确事实，T4 为必要衔接，T5 为重复合并已标注视觉错误。开放、含未核实新事实或上下文证据有限的片段保留单列。334/377 次提及处于内容允许整句删的句段。加入后继指代检查后，实际删去 325 次。必要衔接和未核实提及按原口径另记。',
        '',
        f'T3 包含 {t3["clauses"]} 句，覆盖 {t3["images"]} 张图，须保护 {t3["protected_supported"]} 个该处首次出现的正确事实。这里需要句内级改写。25 句均有安全的人工合并写法，所以这些样本没有证明需要扩散局部重建。',
        '',
        '## EXP20-B 同图最小保质基线','',
        '| 条件 | 冗余绝对数 | 冗余率（微平均） | 仍有确定重复 | 保留独立正确事实 | 视觉错误提及 | R1 / R2 / R3 图数 | 保质改善 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |']
    for arm,name in [('A','原生'),('C','Oracle 最小删除'),('D','Oracle 语义合并')]:
        r=arm_metrics[arm]
        s.append(f'| {arm} {name} | {r["redundant"]} | {r["redundant"]/r["determinate"]:.1%} | {r["image_positive"]}/100 | {r["correct"]}/{kept} | {r["errors"]} | {r["R1"]} / {r["R2"]} / {r["R3"]} | {r["good"]}/100 |')
    s+=['',
        'C 删除 187 个完整句段。D 在同一删除清单基础上合并 25 个混合句，再移除 29 次确定事实重复。以原生有确定重复的 73 图为分母，C 和 D 的保质改善分别为 62/73 和 71/73。D 仍有 19 图残留重复，保守筛查保留了有指代风险和事实归属不清的内容。',
        '',
        '394478 中，“猫在笔记本旁边”反复出现，其中两句话同时分别提供电脑颜色和它位于桌面这两个新事实。D 保留这两条新事实并去掉反复出现的猫与电脑关系。261757 的芝士同时有融化和稍微烤焦两项事实，D 保留新出现的棕色属性。两例都可以直接编辑，且无须生成额外视觉内容。',
        '',
        '| 历史条件与面板 | R3 原文 → 输出 | 历史保质改善 | 同图 C | 同图 D | 历史原子事实计数覆盖 |',
        '| --- | --- | ---: | ---: | ---: | ---: |']
    for arm,split,name in [('B','test','EXP14-P 防重复提示，历史测试'),('B','dev','同提示，历史开发'),('E','DEV_HISTORICAL','联合 Oracle Anchor'),('F','DEV_HISTORICAL','同事实直接编辑')]:
        x=[r for r in comparisons if r['method']==arm and r['split']==split]
        n=len(x)
        g=lambda k:sum(r[k]=='True' for r in x)
        s.append(f'| {arm} {name} | {g("R3_before")}/{n} → {g("R3_after")}/{n} | {g("strict_review_improvement")}/{n} | {g("C_strict")}/{n} | {g("D_strict")}/{n} | {sum(bool(r["after_redundant"]) for r in x)}/{n} |')
    s+=['',
        '历史防重复提示在 30 图中将正式 R3 从 7 降至 1，但没有通过其保质审核。原始审核保存了复述、事实损伤和错误实例，缺逐输出完整原子盘点。七图直接编辑的旧审核均判定局部质量合格，本轮在额外要求全文冗余绝对数减少后计为 6/7。Anchor 在同七图仍为 0/7。七图 Anchor 和同事实直接编辑的全文冗余绝对量及新增正确事实分别列在 Oracle 面板汇总。增加视觉信息与保质去重分别计数。历史 30 图和七图的结果各自与相同图像比较。',
        '',
        'C/D 使用原有事实标注和助手审阅的合并文本。比较只对 EXP4 的受支持事实和已有证据成立，个别主体归属以及语言自然度仍需独立盲评。保守边界检查避免删除后继代词依赖的句子，原生的一处未闭合残串仍在。C/D 输出是离线编辑，长度变化未作为去重指标或解码干预。历史原始生成配置未重跑。',
        '',
        '## EXP20-C 重复语义形成与干预时机',
        '',
        '| 历史事件组 | 档案事件 | 可映射 | S2 早于 S4 | S2 早于首次任一目标写入 | S1 共同词代理 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for f,name in [('False','纯语义图像'),('True','正式 R3 阳性图像')]:
        allr=[r for r in timelines if r['formal_R3']==f]
        x=[r for r in allr if r['status']=='MEASURED']
        s.append(f'| {name} | {len(allr)} | {len(x)} | {sum(int(r["strict_lead"] or 0)>0 for r in x)} | {sum(int(r["prewrite_lead"] or 0)>0 for r in x)} | {sum(bool(r["S1_shared_word_proxy"]) for r in x)} |')
    s+=['',
        'EXP7 的 80 个见证每图一个，3 个缺事实坐标。77 个可对齐事件中，63 个在 S4 前已能按终态坐标读到完全相同的暂态命题。仅 13 个在第一个目标 Token 写入前可见，57 个在 S2 之前已部分提交。S0 是对齐槽位内最后一个尚无完整匹配或共同词的可观测帧。S1 的共同词只是事后定位的局部实体或属性代理。两者都不能证明模型内部的命题尚未形成。',
        '',
        'EXP13-A2 的 200 条当帧审核中，60 条属于重复或混合事实且参考跨度当时已提交，15 条还有可核验的精确目标跨度。9 条在完整提交前可见。只有 **248382** 在任何目标 Token 写入前同时有已审核的完整命题和可写范围。F67 有 6 个可写目标位置，原生计划没有写入它们。F71 的已审核快照出现一次目标拟写。目标事实到 F77 才完全提交。这是一条值得复核的机会，当前没有跨图复现。',
        '',
        '| 阶段或对照 | 快照数 | 独立图数 | 平均 Top-1 置信度 | 平均预测熵 | 与上一轮 Top-1 一致率 | 第 24 层注意力覆盖图数 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    group_list=[]
    for stage in ('S0_no_aligned_signal','S1_shared_word_proxy','S2_exact_virtual','S3_first_partial_commit','S4_complete'):
        group_list.append((stage,[r for r in stages if r['stage']==stage]))
    group_list.extend((k,[r for r in ctl if r['group']==k]) for k in ('SUPPORTED_NEW_FACT','NECESSARY_REFERENCE','REVIEWED_TRANSIENT'))
    group_list.append(('LEXICAL_TRANSIENT_ONLY',transient))
    mm=[]
    for label,rs in group_list:
        mu,nc=image_macro(rs,'p_top1');e,ne=image_macro(rs,'entropy_nats');agree,na=image_macro(rs,'agreement_previous_mask');vis,nv=image_macro(rs,'visual_mass_layer24')
        s.append(f'| {label} | {len(rs)} | {len({r["image_id"] for r in rs})} | {formatted(mu)} | {formatted(e)} | {formatted(agree)} | {nv} |')
        mm.append(dict(stage_or_group=label,frames=len(rs),images=len({r['image_id'] for r in rs}),p=mu,
                       p_images=nc,entropy=e,entropy_images=ne,agreement=agree,agreement_images=na,
                       vision_mass_layer24=vis,vision_images=nv,vision_entropy_layer24=image_macro(rs,'visual_entropy_layer24')[0],
                       vision_entropy_images=image_macro(rs,'visual_entropy_layer24')[1]))
    write_csv(H/'EXP-C/stage_summary.csv',mm)
    s+=['',
        '指标先在图内聚合，再跨图平均。置信度与熵只计有真实 MASK 读取的查询，跨轮一致率只计两轮均可读的同一位置。视觉统计为归档第 24 层稀疏查询匹配，缺失留空。同阶段的普通对照未严格匹配图像与提交进度，表中差异属于描述性统计。',
        '',
        '共同词也出现在 240/291 条普通新事实候选和 14/14 条必要衔接候选中。可审核的语义自然消失只有一条，另有词面自然消失对照。词面消失无法证明语义消失。已有信号未证实能可靠地区别正常内容、暂态重复和持续复述。',
        '',
        '| 历史干预来源 | 实际动作分支 | 图像数 | S2 且尚未提交 | 已有部分提交 | S4 前的同轮 | S4 之后 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    iv=[]
    for src in sorted({r['source'] for r in interventions}):
        x=[r for r in interventions if r['source']==src and r['phased_action']=='MEASURED_IMPLEMENTED']
        counts=Counter(r['stage_at_frame'] for r in x)
        s.append(f'| {src} | {len(x)} | {len({r["image_id"] for r in x})} | {counts["S2_VIRTUAL_AND_NO_PRIOR_TARGET_WRITE"]} | {counts["S3_ALREADY_PARTIAL"]} | {counts["AT_S4_FORWARD_BEFORE_NATIVE_WRITE"]} | {counts["AFTER_S4"]} |')
        iv.append(dict(source=src,branches=len(x),images=len({r['image_id'] for r in x}),**counts))
    write_csv(H/'EXP-C/intervention_stage_summary.csv',iv)
    s+=['',
        '多数历史动作落在局部提交后、完全提交同轮或更晚。进入预提交阶段的 Veto 与抑制也多在完整复述候选已出现时触发。表中的阶段由原生目标坐标和真实计划作事后归因，同图多轮和多臂只计作多次动作。',
        '',
        '## 方法决策','',
        '1. 优先评估生成后的保质编辑。它覆盖本面板大部分确定重复，允许保留先生成的正确视觉信息，也省去了在原解码过程中引入额外 Forward。',
        '2. T3 用事实级合并。对 T4 放弃删除，对 T5 先核实错误与独立事实。当前观察到的混合句均有离线合并写法。没有证据表明必须引入扩散重建。',
        '3. 在线或混合方案只值得作为范围明确的下一项验证。先冻结事实局部边界、检查实际拟写是否将完成重复，并在独立图像上建立充足的正常、必要衔接和自然消失对照。当前只有一个最早窗口见证，既有检测与提交控制未建立跨图的质量优势。',
        '',
        'EXP20 仅使用归档和离线编辑，新增 GPU Forward 为 0。未启动在线 Veto、Anchor 扩样或生成长度实验。',
        '',
        '[逐图审阅](quality_review.html) · [分类全表](EXP-A/clause_types.csv) · [编辑前后指标](EXP-B/offline_metrics.csv) · [历史配对](EXP-B/historical_comparator_rows.csv) · [Oracle 同图汇总](EXP-B/oracle_cohort_summary.csv) · [事件时间线](EXP-C/retrospective_stages.csv) · [当帧语义审核](EXP-C/reviewed_virtual_events.csv) · [实际干预阶段](EXP-C/intervention_stages.csv)',
        '']
    (H/'EXP20_REPORT.md').write_text('\n'.join(s))
    html=["<meta charset='utf-8'><title>EXP20 图文审阅</title><style>body{max-width:1020px;margin:2rem auto;font:16px system-ui}pre{white-space:pre-wrap}img{max-width:620px;max-height:420px}section{border-bottom:1px solid #aaa;padding:1rem 0}summary{cursor:pointer}</style><h1>EXP20 · COCO100 保质去重</h1>"]
    for image_id in [r['image_id'] for r in raw if r['arm']=='A']:
        html.append(f"<section><h2>{image_id}</h2><img loading='lazy' src='../EXP4_EXP6_COCO100/images/COCO_val2014_{image_id:012d}.jpg'>")
        for arm in ('A','C','D'):
            r=gt[image_id,arm]
            html.append(f'<details><summary>{arm} · 重复提及 {r["redundant_determinate"]} · 正确独立事实 {r["unique_correct"]}</summary><pre>{escape(r["text"])}</pre>')
            for e in act[image_id,arm]:
                html.append(f'<p>{escape(e["action"])} · {escape(e["old"])} {escape(e.get("new") or "")}</p>')
            html.append('</details>')
        html.append('</section>')
    (H/'quality_review.html').write_text(''.join(html))

if __name__=='__main__':
    main()
