"""Audit E2-B trajectories and report fixed-state, equal-budget comparisons."""
from collections import Counter
import csv
from difflib import SequenceMatcher
from html import escape
import json
from pathlib import Path
from statistics import median
import sys

from prepare import read, sha, write

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
E2A=BASE/'e2a'
sys.path.insert(0,str(BASE))
from e1 import TOKENIZER, MASK, EOS, align
from tokenizers import Tokenizer
from judgment import assess

TARGET='target_sentence_repeat_eliminated'


def truth(value):
    return '是' if value is True else '否' if value is False else '—'


def csv_write(path,rows):
    fields=list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in row.items()})


def audit_branch(state,row,positions):
    assert row['case_id']==state['case_id'] and row['positions']==positions
    assert positions==sorted(set(positions)) and set(positions)<=set(state['legal'])
    assert row['selected_count']==len(positions)
    raw,final=state['raw_ids'],row['raw_ids_after']
    assert row['raw_ids_before']==raw and len(raw)==len(final)==128 and MASK not in final
    assert final[raw.index(EOS):]==raw[raw.index(EOS):]
    assert all(a==b for i,(a,b) in enumerate(zip(raw,final,strict=True)) if i not in positions)
    assert not any(final[i] in (MASK,EOS,126081,126080,126346,126347) for i in positions)
    initial=[MASK if i in positions else t for i,t in enumerate(raw)]
    assert initial==row['initial_remasked_ids']
    assert row['actual_forward']==row['full_forward_nfe']==len(row['forward_states'])==len(row['native_forward_calls'])==4
    current=initial.copy()
    branch_states=[raw,initial]
    k=len(positions)
    assert [len(step['commits']) for step in row['trace']]==[(k+1)//2,k//2]
    for index,step in enumerate(row['trace'],start=2):
        assert step['forward']==index
        for edit in step['commits']:
            p=edit['position']
            assert p in positions and current[p]==MASK==edit['old'] and edit['new']==final[p]
            current[p]=edit['new']
        assert current==step['ids']
        branch_states.append(current.copy())
    assert [f['input_ids'] for f in row['forward_states']]==branch_states
    assert current==final
    assert all(call['shape'][:2]==[1,state['expanded_prompt_tokens']+128]
              and call['use_cache'] is False and not any(call[k] for k in ('past_key_values','position_ids','attention_mask'))
              for call in row['native_forward_calls'])
    assert row['eos_frozen'] and row['cache_bypassed'] and row['state_restoration_passed']


def fragments(tk,state,row):
    end=state['eos_position']
    original=state['original_text']
    final=row['metrics_after']['text']
    source=state['token_mapping']['layout_offsets']
    post=align(tk,final,row['raw_ids_after'][:end],True)
    changes=[]
    for p in row['positions']:
        lo,hi=source[p]
        span=post['layout_offsets'][p] if post['roundtrip_exact'] else None
        changes.append(dict(position=p,old_id=state['raw_ids'][p],new_id=row['raw_ids_after'][p],
            before=original[lo:hi],after=final[slice(*span)] if span else None,
            original_chars=[lo,hi],after_chars=span))
    return changes


def summarize(tk,state,row,meta,source,sha256):
    k=len(row['positions'])
    count=sum(state['raw_ids'][p]==row['raw_ids_after'][p] for p in row['positions'])
    outcome=assess(tk,state,row)
    if 'outcome' in row:
        assert outcome==row['outcome'],meta
    final=row['metrics_after']['text']
    return dict(meta,source=source,artifact_sha256=sha256,status='measured',valid_completion=True,
        actual_mask_count=k,total_forward=4,reconstruction_forward=2 if k else 0,
        mask_bearing_forward=sum(MASK in frame['input_ids'] for frame in row['forward_states']),
        added_forward_this_round=4 if source=='E2-B new' else 0,
        added_reconstruction_this_round=2 if source=='E2-B new' and k else 0,
        image_preparation_count_charged_in_branch=0,
        latency_seconds=row['latency_seconds'],peak_allocated_MiB=row['peak_allocated_MiB'],
        peak_reserved_MiB=row['peak_reserved_MiB'],restored_token_count=count,
        restored_fraction=count/k if k else None,all_original_tokens_restored=count==k if k else None,
        final_ids_changed=row['raw_ids_after']!=state['raw_ids'],original_text=state['original_text'],final_text=final,
        image_id=state['image_id'],image=state['image'],changed_token_fragments=fragments(tk,state,row),
        word_count_decreased=outcome['word_count_change']<0,
        object_change_or_abnormal_splicing_pending='pending_review',
        **outcome)


def main():
    run=HERE/'run'
    plan=read(HERE/'input.json')
    deployment=read(HERE/'deployment.json')
    gate0=read(HERE/'gate0_local.json')
    assert gate0['passed'] and gate0['candidate_sha256']==sha((HERE/'input.json').read_bytes())==deployment['files_sha256']['input.json']
    assert sha((BASE/'e1_cases.jsonl').read_bytes())==plan['panel_sha256']
    for f,d in plan['source_e2a_sha256'].items():
        assert sha((E2A/f).read_bytes())==d
    launcher=read(HERE/'launcher_state.json')
    complete=read(run/'complete.json') if (run/'complete.json').exists() else None
    native=read(run/'e2b_native_validation.json') if (run/'e2b_native_validation.json').exists() else None
    chosen=read(run/'gate4_decision.json') if (run/'gate4_decision.json').exists() else None
    if complete:
        assert launcher['stage']=='complete' and native['passed']
        assert all(read(run/f'gate{i}.json')['passed'] for i in (2,3))
    if native:
        write(HERE/'e2b_native_validation.json',native)
    else:
        write(HERE/'e2b_native_validation.json',dict(passed=False,launcher=launcher,
                    worker_error=read(run/'failed.json') if (run/'failed.json').exists() else None))
    tk=Tokenizer.from_file(str(TOKENIZER))
    states=plan['states']
    traces=[]
    def collect(meta,ident,positions,old_id=None):
        c=states[meta['case_id']]
        path=(E2A/f'run/interventions/{old_id}.json') if old_id else (run/f'branches/{ident}.json')
        if not path.exists() or (old_id and not native):
            return dict(meta,status='pending_or_gate_not_passed',visual_quality='pending_review')
        data=path.read_bytes()
        saved=json.loads(data)
        if old_id:
            assert saved==plan['reused_single_branches'][old_id]
        audit_branch(c,saved,positions)
        row=summarize(tk,c,saved,meta,'E2-A reuse' if old_id else 'E2-B new',sha(data))
        traces.append(dict(branch=saved,summary=row))
        return row

    controls=[collect(dict(case_id=case_id,arm='NoEdit',k=0,positions=[]),
                      f'{case_id}_control',[]) for case_id in states]
    singles=[]
    for r in plan['singles']:
        i,p=r['case_id'],r['position']
        if not r['legal_T2M']:
            singles.append(dict(r,status='ineligible_frozen_mapping'))
        else:
            singles.append(collect(dict(r,k=1,arm='Single',positions=[p]),f'{i}_k1_{p}',[p],r['e2a_reuse']))
    for r in singles:
        legal=len(states[r['case_id']]['legal'])
        tested=sum(s['case_id']==r['case_id'] and s['status']=='measured' for s in singles)
        r.update(case_legal_positions=legal,case_valid_tested_positions=tested,case_coverage=tested/legal)
    csv_write(HERE/'e2b_exhaustive_single.csv',singles)
    pairs=[r for r in plan['arms'] if r['k']==2]
    csv_write(HERE/'e2b_pair_candidates.csv',pairs)
    k2=[collect(r,r['arm_id'],r['positions']) for r in pairs]
    k4=[]
    for r in (r for r in plan['arms'] if r['k']==4):
        choice=chosen['states'][r['case_id']] if chosen else dict(activated=False,reason='Gate3_not_complete')
        if choice['activated']:
            k4.append(dict(collect(r,r['arm_id'],r['positions']),gate_reason=choice['reason']))
        else:
            k4.append(dict(r,status='not_executed',gate_reason=choice['reason']))
    csv_write(HERE/'e2b_pair_results.csv',k2)
    csv_write(HERE/'e2b_k4_results.csv',k4)

    if native:
        gate_case=native['case']
        repeated=collect(dict(case_id=gate_case,arm='Gate1 replay',k=1,positions=[native['repeated_position']]),
                        'gate1_repeat',[native['repeated_position']])
        assert repeated['status']=='measured'
    if complete:
        assert sum(r['status']=='measured' for r in singles)==30
        assert sum(r['status']=='measured' for r in k2)==8
        assert sum(r['status']=='measured' for r in k4)==complete['k4']
        assert sum(r['summary']['added_forward_this_round'] for r in traces)==complete['new_total_forward']
        assert sum(r['summary']['added_reconstruction_this_round'] for r in traces)==complete['new_reconstruction_forward']
    with (HERE/'e2b_trajectories.jsonl').open('w') as f:
        for row in traces:
            f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    render_review(states,controls+singles+k2+k4)
    render_report(states,controls,singles,k2,k4,native,chosen,complete,launcher)
    output=sorted(p for p in HERE.glob('e2b_*') if p.is_file() and p.name!='e2b_manifest.json')
    manifest=dict(frozen_gate0=gate0,candidate_source=plan['source_e2a_sha256'],source_core_sha256=plan['core_sha256'],
        model='GSAI-ML/LLaDA-V',model_revision=plan['model_revision'],vision_revision=plan['vision_revision'],
        seed=plan['model_seed'],random_control_seed=plan['selection_seed'],forward_per_branch=4,reconstruction_forward_per_masked_branch=2,
        original_L=128,original_B=128,original_steps=32,temperature=0,visual_condition='Real Image',
        no_original_KV_restoration=True,no_weight_update=True,no_P2_replay=True,no_P5V_rerun=True,
        source_second_copy_only=True,gate4_decision=chosen,launcher=launcher,complete=complete,
        deployment=deployment,environment=read(run/'environment.json') if (run/'environment.json').exists() else None,
        weights=read(HERE/'weight_verification.json') if (HERE/'weight_verification.json').exists() else None,
        deliverables_sha256={p.name:sha(p.read_bytes()) for p in output},
        analysis_sha256=sha(Path(__file__).read_bytes()),visual_quality='pending_review')
    write(HERE/'e2b_manifest.json',manifest)


def render_review(states,rows):
    def highlighted(text,target):
        cursor=0
        parts=[]
        for start,end in sorted(target['span_chars']):
            parts.extend((escape(text[cursor:start]),'<mark>',escape(text[start:end]),'</mark>'))
            cursor=end
        return ''.join(parts)+escape(text[cursor:])
    body=[]
    for case,state in states.items():
        body.append(f'<section><h2>{case}</h2><img src="../{escape(state["image_path"])}" alt="{escape(state["image"])}">'
                    f'<p>{escape(state["prompt"])}</p><h3>原文与两个重复副本</h3>'
                    f'<pre>{highlighted(state["original_text"],state["target"])}</pre>')
        for r in (r for r in rows if r['case_id']==case):
            positions=r.get('positions',[])
            body.append(f'<details><summary>K={r.get("k","—")} · {escape(r.get("arm",""))} · {positions} · '
                        f'目标消失 {truth(r.get(TARGET))}</summary><p>{escape(r.get("status",""))}</p>')
            if r['status']=='measured':
                edits='；'.join(f'{x["position"]} {x["before"]!r} → {x["after"]!r}' for x in r['changed_token_fragments'])
                body.append(f'<p>{escape(edits)}</p><pre>{escape(r["final_text"])}</pre><p>视觉事实待审</p>')
            body.append('</details>')
        body.append('</section>')
    head='<!doctype html><meta charset="utf-8"><title>E2-B 固定图文反事实</title>'
    styles='<style>body{max-width:960px;margin:35px auto;font:16px system-ui;padding:0 12px}img{max-width:min(100%,420px)}pre{white-space:pre-wrap;font:inherit;padding:12px;background:#f1f5f9}details{padding:8px;border-top:1px solid #cbd5e1}section{margin-bottom:42px}</style>'
    (HERE/'e2b_case_review.html').write_text(head+styles+'<h1>E2-B 固定图文反事实</h1>'+''.join(body)+'\n')


def combined_stats(rows):
    valid=[r for r in rows if r['status']=='measured']
    known=[r for r in valid if r[TARGET] is not None]
    return dict(valid=len(valid),known=len(known),success=sum(r[TARGET] for r in known),
        all_failed=bool(valid) and len(valid)==len(known)==len(rows) and not any(r[TARGET] for r in known),
        restored=sum(r['all_original_tokens_restored'] is True for r in valid),
        changed=sum(r['final_ids_changed'] for r in valid),global_free=sum(r['global_r3_free'] for r in valid),
        target_gone_global_present=sum(r[TARGET] is True and not r['global_r3_free'] for r in valid))


def new_repeat(r):
    return '、'.join(kind for kind,key in [('R1','new_r1'),('R2','new_r2'),('R3','new_r3'),('P','new_punctuation_repeat')]
                    if r.get(key) is True) or ('—' if not r.get('valid_completion') else '无')


def render_report(states,controls,singles,k2,k4,native,g4,complete,launcher):
    stage=launcher['stage']
    lines=['# E2-B · 整句重复的联合 Remasking 机制实验','',
        '本轮固定两个 LLaDA-V 状态，均来自 COCO100 原图、L128/B128/S32。每个状态只对重复句第二副本做 Post-commitment T2M。'
        '冻结候选及配对规则在读取新干预结果前生成。图像、输入、原始权重、原有数据和生成参数沿用 E2-A。','',
        '## 1. 固定状态与验收','',
        '|状态|图像 ID|第二副本字符区间|首副本位置|第二副本合法位置|E2-A 可复用|',
        '|---|---:|---|---|---|---:|']
    for i,state in states.items():
        e=state['target']
        first=e['first_token_overlaps']
        later=state['legal']
        reuse=sum(r['case_id']==i and r['e2a_reuse'] is not None for r in singles)
        lines.append(f"|{i}|{state['image_id']}|{e['later_chars']}|{first[0]}–{first[-1]}|{later[0]}–{later[-1]}，{len(later)} 个|{reuse}|")
    lines+=['',
        '两个状态的 Token 回环及原始轨迹 SHA 一致，EOS 均在位置 127。第二副本覆盖的 30 个 Token 全部合法，与首副本没有 Token 交叠。'
        '可编辑集合以第二副本为界，句外及首副本不在本轮范围。原生类使用全当前位置上下文重算，无传入旧 KV、显式位置或 Attention Mask，'
        '沿用模型本身的 SDPA、位置构造和 RoPE。原始生成阶段未重跑。','',
        f"运行状态为 **{stage}**。"]
    if native:
        lines+=['两个 NoEdit 对照的 IDs 保持原样，未遮盖 probe 概率及 argmax 与 E2-A 逐项一致。'
                 '首个新增单点的重复执行在逐步提交、最终 IDs 和概率上完全一致。'
                 'K=1/2/4 的调度验收分别为两次重建调用提交 1+0、1+1、2+2 个位置。'
                 'NoEdit 和活分支的实际调用数单列，活 K=2 和 K=4 还逐分支核对目标外冻结、无残留 MASK 和 EOS。']
    else:
        lines+=['Gate 1 尚无有效通过记录，后续结果按缺失状态列出。错误详情见 e2b_native_validation.json。']
    if (HERE/'initial_setup_failure.json').exists():
        lines+=['早期启动在读取视觉元数据字段时退出。修复字段映射后重新走验收，'
                 '此前两次启动没有文本 Forward，各有一次未计入正式实验的视觉准备，原始日志已保留。']
    lines+=['','每个分支为 4 次完整 Forward，分别是未遮盖 probe、2 次重建阶段调用及末态 audit。'
             'K=1 在第一次重建后已填完 MASK，第二次重建阶段调用仍计入同预算。NoEdit 全程没有可更新的 MASK。','',
             '## 2. E2-B1 · 单点穷尽','']
    all_stats={}
    for case,state in states.items():
        sample=[r for r in singles if r['case_id']==case and r['legal_T2M']]
        stats=combined_stats(sample)
        all_stats[case]={1:stats}
        target=state['target']['later_text']
        lines += [f'### {case}','',f'第二副本原句为「{target}」。','',
            f"覆盖 **{stats['valid']}/{len(sample)}**，目标消失 **{stats['success']}/{stats['known']}**，"
            f"完全恢复原 ID **{stats['restored']}/{stats['valid']}**。源于 E2-A 的 {sum(r.get('source')=='E2-A reuse' for r in sample)} 个位置直接复用。",'',
            '|位置|原 Token ID / 片段|来源|原 ID 恢复|目标消失|全文 R3 无|有效|新增重复|',
            '|---:|---|---|---|---|---|---|---|']
        for r in sample:
            token=fragment_code(r['token_text'])
            lines.append(f"|{r['position']}|{r['original_token_id']} / {token}|{r.get('source','—')}|"
                f"{truth(r.get('all_original_tokens_restored'))}|{truth(r.get(TARGET))}|"
                f"{truth(r.get('global_r3_free'))}|{truth(r.get('valid_completion'))}|{new_repeat(r)}|")
        lines.append('')
        changed_failed=[r['position'] for r in sample if r.get('final_ids_changed') and r.get(TARGET) is False]
        if changed_failed:
            lines.append(f'位置 {changed_failed} 的 ID 发生变化，目标仍保留。')
        helped=[r['position'] for r in sample if r.get(TARGET) is True]
        if helped:
            lines.append(f'单点有效的位置为 {helped}，该状态已存在单点修复。')
        if stats['all_failed']:
            lines.append('本轮完整覆盖声明的合法第二副本位置，全部未消除目标。')
        lines.append('')
    lines+=['## 3. E2-B2 · K=2 等规模对照','',
        '|状态|方法|位置 / 原片段|旧 Token probe 概率|原 ID 恢复|目标消失|全文 R3 无|迁移|新增重复|',
        '|---|---|---|---|---|---|---|---|---|']
    for r in k2:
        lines.append(joint_line(r))
    for case in states:
        sample=[r for r in k2 if r['case_id']==case]
        all_stats[case][2]=combined_stats(sample)
    lines += ['', '每个状态实际选择四个位置对。022 的全候选空间为 136 对，007 为 78 对。'
              '随机对照在同一合法第二副本内以固定种子抽样，排除了其他三组已登记组合。'
              '保留锚点的非关联组把第二位置放到另一短语。相邻组集中在功能词，'
              '因此等 K 和共享锚点仍不能同时配平分词、边界、置信度与词义。','',
              '## 4. E2-B3 · K=4 四位置跨度','',
              '|状态|方法|位置 / 原片段|旧 Token probe 概率|原 ID 恢复|目标消失|全文 R3 无|迁移|新增重复|',
              '|---|---|---|---|---|---|---|---|---|']
    for r in k4:
        lines.append(joint_line(r))
    lines.append('')
    reason_labels={'all_legal_singles_and_all_k2_leave_target_test_larger_perturbation':'合法单点和固定 K=2 全部保留目标，检验更大扰动',
        'related_k2_beats_both_matched_controls_test_structure_at_larger_k':'K=2 关联对优于两类匹配对照，检查更大 K 的模式',
        'pre_frozen_activation_rule_not_met':'未满足预登记的启动条件'}
    for case in states:
        all_stats[case][4]=combined_stats([r for r in k4 if r['case_id']==case])
        if g4:
            decision=g4['states'][case]
            lines.append(f"- {case} {'执行' if decision['activated'] else '未执行'}。{reason_labels[decision['reason']]}。")
    if not g4:lines.append('尚无通过 Gate 3 后的 K=4 决定。')
    lines+=['','## 5. 统一机制分析','',
        '|状态|NoEdit 保留目标|单点 Oracle|K=2 Oracle|K=4 Oracle|K=2 关联 / 随机 / 锚点对照|',
        '|---|---|---|---|---|---|']
    exhausted_joint=[]
    matched_advantage=[]
    matched_advantage_k4=[]
    joint_passes=[]
    comparisons=[]
    for case,stats in all_stats.items():
        control=next(r for r in controls if r['case_id']==case)
        a,b,c=[stats[k] for k in (1,2,4)]
        def oracle(s):
            return f"{'是' if s['success'] else '否'}（{s['success']}/{s['known']}）" if s['known'] else '—'
        grouped={r['arm']:r.get(TARGET) for r in k2 if r['case_id']==case}
        match=[grouped.get(name) for name in ('Related Pair','Matched Random','Anchor-matched Non-related')]
        grouped4={r['arm']:r.get(TARGET) for r in k4 if r['case_id']==case}
        match4=[grouped4.get(name) for name in ('Related Span','Matched Random','Non-related Span')]
        keep=not control[TARGET] if control.get(TARGET) is not None else None
        lines.append(f"|{case}|{truth(keep)}|{oracle(a)}|{oracle(b)}|{oracle(c)}|{' / '.join(map(truth,match))}|")
        if a['all_failed'] and (b['success'] or c['success']):exhausted_joint.append(case)
        if match==[True,False,False]:matched_advantage.append(case)
        if match4==[True,False,False]:matched_advantage_k4.append(case)
        single='单点成功' if a['success'] else '单点全失败' if a['all_failed'] else '单点未知'
        relevant_joint=[r for r in [*k2,*k4] if r['case_id']==case and r['status']!='not_executed']
        joint=combined_stats(relevant_joint)
        joint_label='联合成功' if joint['success'] else '已测联合全失败' if joint['all_failed'] else '联合未知'
        comparisons.append(f'- {case}，{single}、{joint_label}。')
        for r in [*k2,*k4]:
            if r['case_id']==case and r.get(TARGET) is True:
                joint_passes.append(r)
    lines+=['',
        'Oracle 以实际测试的合法候选为范围。重复目标按保留的首副本和第二副本重新锚定。'
        '即使标点让检测器改变分句，只要原目标两处的归一化词序仍一致，就判为原重复保留。'
        '目标消失后若出现同签名新位置，另记迁移。全文 R3 和目标消失分别计数。','']
    lines+=comparisons+['']
    all_measured=[r for r in [*singles,*k2,*k4] if r['status']=='measured']
    if all_measured:
        lines+=['|遮盖数|合法分支|目标消失|整组原 ID 完全恢复|逐位置原 ID 恢复|',
                '|---:|---:|---:|---:|---:|']
        for k in (1,2,4):
            group=[r for r in all_measured if r['k']==k]
            if group:
                stats=combined_stats(group)
                lines.append(f"|{k}|{len(group)}|{stats['success']}/{stats['known']}|"
                             f"{stats['restored']}/{len(group)}|{sum(r['restored_token_count'] for r in group)}/{k*len(group)}|")
        changed=[r for r in all_measured if r['final_ids_changed']]
        if changed and all(r['original_text'].casefold()==r['final_text'].casefold() for r in changed):
            positions=sorted({(r['case_id'],p) for r in changed for p in r['positions']
                              if any(e['position']==p and e['old_id']!=e['new_id'] for e in r['changed_token_fragments'])})
            where='、'.join(f'{case} 位置 {p}' for case,p in positions)
            lines+=['',f"{len(changed)} 次 ID 变化均为大小写变化，全部发生在 {where}。"
                         '在其余分支，贪心重建直接恢复原序列。未遮盖 probe 在多数位置已偏向原 Token。'
                         '这种恢复也符合固定首副本、保留上下文及短重建预算共同约束的解释。']
        lines.append('')
    cases_to_show=[*joint_passes]
    if not cases_to_show:
        cases_to_show=[r for r in k2 if r.get('final_ids_changed') is True]
    for r in cases_to_show[:4]:
        c=states[r['case_id']]
        later=r['post_anchor_texts'][1] if len(r['post_anchor_texts'])==2 else ''
        lines.append(f"- {r['case_id']} 的 {r['arm']} {r['positions']}。"
            f"「{c['target']['later_text']}」变为「{later}」。目标消失 {truth(r[TARGET])}，"
            f"全文 R3 全无 {truth(r['global_r3_free'])}，词数变化 {r['word_count_change']}。")
    lines+=['','全文、原图和编辑前后的 Token 字段均随结果保存。词数变化用于标记可能的信息删减，'
        '对象、属性和异常拼接是否影响含义仍需结合原图审阅。视觉事实一律为 pending_review。','']
    if complete:
        measured=[r for r in [*singles,*k2,*k4] if r.get('source')=='E2-B new']
        med=median(r['latency_seconds'] for r in measured)
        lines += [f"本轮正式干预、NoEdit 与重复验收合计 **{complete['new_total_forward']} 次新 Forward**，"
            f"含 **{complete['new_reconstruction_forward']} 次有 Mask 分支的重建阶段调用**，"
            f"另有 {complete['no_edit_forward']} 次 NoEdit Forward。"
            f"9 个复用位置新增成本为 0。有效运行准备原图 {complete['vision_preparations']} 次，"
            f"端到端 {complete['wall_seconds']:.1f} 秒，新干预分支中位延迟 {med:.2f} 秒。"
            f"峰值分配显存 {complete['peak_allocated_MiB']:.0f} MiB，保留显存 {complete['peak_reserved_MiB']:.0f} MiB。"
            '这是固定状态诊断成本。','']
    q1='SUPPORTED' if exhausted_joint else 'NOT_SUPPORTED' if complete and all(s[1]['known']==s[1]['valid'] for s in all_stats.values()) else 'INCONCLUSIVE'
    related_results=[r for r in [*k2,*k4] if r['arm'] in ('Related Pair','Related Span') and r['status']=='measured']
    q2='SUPPORTED' if matched_advantage or matched_advantage_k4 else 'NOT_SUPPORTED' if complete and related_results and all(r[TARGET] is False for r in related_results) else 'INCONCLUSIVE'
    q3='NOT_SUPPORTED' if joint_passes and all(r['normalized_full_text_changed'] for r in joint_passes) else 'INCONCLUSIVE'
    q4='INCONCLUSIVE'
    q5='SUPPORTED' if exhausted_joint else 'INCONCLUSIVE'
    lines+=['## 6. 后续研究价值','',
        f"- **Q1 · {q1}**。满足全部合法单点失败、已测联合成功的状态为 {len(exhausted_joint)}/2"
        + (f"，即 {'、'.join(exhausted_joint)}。" if exhausted_joint else '。'),
        f"- **Q2 · {q2}**。K=2 关联对同时优于随机和共享锚点对照的状态为 {len(matched_advantage)}/2。"
        f"K=4 关联组同时优于随机和非关联对照的状态为 {len(matched_advantage_k4)}，"
        f"有 K=4 实测的状态为 {sum(s[4]['valid']>0 for s in all_stats.values())}。"
        '单个预登记组合的胜负受词义、分词、边界和置信度影响。',
        f"- **Q3 · {q3}**。确认的联合目标消失 {len(joint_passes)} 次，其中归一化词序变化 "
        f"{sum(r['normalized_full_text_changed'] for r in joint_passes)} 次。视觉信息是否改善仍待审阅。",
        f"- **Q4 · {q4}**。两句、每臂一个预登记组合的覆盖不足以识别结构关联本身的贡献，"
        '证据边界限于固定状态和已测候选。同步遮盖可以改变重建结果，不能从单个输出反推 Token 之间的因果耦合。',
        f"- **Q5 · {q5}（是否有扩大固定机制验证的动机）**。"
        + ('观测到联合特有的固定状态结果，值得在独立句子面板中复验并配平边界与词类。' if exhausted_joint
           else '本轮没有得到可用于扩大结构机制试验的明确单点与联合分离。'),'',
        '逐步预测、提交及最终 IDs 见 [完整轨迹](e2b_trajectories.jsonl)。原图及各臂全文见 [图文审阅](e2b_case_review.html)。']
    (HERE/'e2b_report.md').write_text('\n'.join(lines)+'\n')


def fragment_code(fragment):
    text=fragment.replace('|','\\|').replace('\n',r'\n').replace('\r',r'\r')
    return chr(96)+text+chr(96)


def joint_line(r):
    fragments='/'.join(map(fragment_code,r['token_fragments']))
    prob=' / '.join(f'{p:.4f}' for p in r['confidence'])
    restored=f"{r['restored_token_count']}/{r['k']}" if r.get('valid_completion') else '—'
    if r['status']!='measured':
        label=f"{r['arm']}（未执行）"
    else:
        label=r['arm']
    return (f"|{r['case_id']}|{label}|{r['positions']} / {fragments}|{prob}|{restored}|"
            f"{truth(r.get(TARGET))}|{truth(r.get('global_r3_free'))}|"
            f"{truth(r.get('same_sentence_repeat_relocated'))}|{new_repeat(r)}|")


if __name__=='__main__':
    main()
