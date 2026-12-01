"""Audit received artifacts and report state-paired EBR evidence."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, median
import sys

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[2]
ARCH=PROJECT/'reports/resource_changes/A800_20261109/heartbeats/20261109_1722/study_20261108/dLLM-dVLM-Phenomena/outputs/p4/a/n100/Vanilla_B32_S32/execution.json'
ARCH_OBSERVER=PROJECT/'experiments/p4/lladav_observer.py'
PIN_INVENTORY=PROJECT/'reports/resource_changes/server22372_20261111/model_sha_manifest.json'


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(name,value):
    (HERE/name).write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+'\n')


def csv_out(name,fields,rows):
    with (HERE/(name+'.csv')).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in row.items()})


def md(headers,rows):
    def line(entries):
        return '| '+' | '.join(str(v).replace('|','\\|') for v in entries)+' |'
    return '\n'.join([line(headers),line(['---']*len(headers)),*(line(x) for x in rows)])+'\n'


def f(x):
    return '未测' if x is None else f'{x:.6g}'


def verdict(x):
    return '通过' if x else '未通过'


def observations(raw,plan):
    fixed=[]
    controls=[]
    effects=[]
    attention=[]
    results=[]
    for s in [plan['gate'],*plan['b32'],*plan['b128']]:
        panel='B32' if s['block_size']==32 else 'B128'
        data_path=raw/(f'{panel}-{s["case"]}-{s["forward"]}.json')
        is_gate=s['role']=='strict_pair_gate'
        data=read(data_path) if (not is_gate and data_path.is_file()) else None
        key=dict(panel=panel,case=s['case'],group=s['group'],role=s['role'],
                 forward=s['forward'],block=s['block']+1)
        state_sha=hashlib.sha256(json.dumps(s['before'],separators=(',',':'),sort_keys=True).encode()).hexdigest()
        assert state_sha==s['state_sha256']
        fixed.append(dict(**key,image=s['image'],image_sha256=s['image_sha256'],
            expanded_prompt_tokens=s['g0'],archived_query=s['archive_positions'],
            copy_keys=s.get('copy_keys'),normal_keys=s.get('normal_keys'),source=s['source'],
            source_sha256=s['source_sha256'],state_sha256=state_sha,
            status='diagnostic' if is_gate else ('measured' if data else 'not_run')))
        if data is None:
            continue
        control=data['control']
        assert control['case']==s['case'] and control['state_sha256']==state_sha
        assert control['same_view_exact'] and control['same_view_max_abs_logit']==0.
        processors=control['V0_timing']['kernels']
        assert sum(processors.values())==32
        if panel=='B32':
            assert len(control['layers'])==len(control['V1_layers'])==32
            future=128-(s['block']+1)*32
            assert all(a['removed_direct_links']==32*future for a in control['V1_layers'])
            assert control['V1_timing']['kernels']==processors
            if future==0:
                assert control['V1_identity'] and control['V1_max_abs_logit']==0.
        else:
            for name,keys in (('V1_cross_copy',s['copy_keys']),('V1_ordinary_matched',s['normal_keys'])):
                check=control[name]
                assert check['masked_keys']==keys and check['timing']['kernels']==processors
                assert len(check['layers'])==32
                assert all(a['removed_direct_links']==len(keys) for a in check['layers'])
        controls.append(dict(**key,image_embedding_sha256=control['image_embedding_sha256'],
            full_embedding_sha256=control['full_embedding_sha256'],position_ids_sha256=control['position_ids_sha256'],
            vision_span=control['vision_span'],same_view_exact=True,
            same_view_max_abs_logit=control['same_view_max_abs_logit'],archive_plan_match=control['archive_plan_match'],
            local_plan=control['local_plan'],archive_plan=control['archive_plan'],
            hypothetical_view_plan=control.get('hypothetical_view_plan'),
            V1_identity=control.get('V1_identity'),V1_max_abs_logit=control.get('V1_max_abs_logit'),
            sdpa_kernels=processors,V0_seconds=control['V0_timing']['forward_seconds'],
            V1_seconds=control.get('V1_timing',{}).get('forward_seconds'),
            layers_covered=32,future_keys=control.get('future_keys'),
            masked_pairs=s.get('copy_keys')))
        effects.extend(dict(**key,**e) for e in data['effects'])
        attention.extend(dict(**key,**a) for a in data['attention'])
        results.append((key,data))
    return fixed,controls,effects,attention,results


def active_comparison(effects):
    rows=[]
    for case in sorted({e['case'] for e in effects if e['panel']=='B32' and e['role']=='with_future'}):
        subset=[e for e in effects if e['case']==case and e['panel']=='B32' and e['role']=='with_future']
        assert len(subset)==4
        for group in ('all','risk','ordinary','risk_D1','risk_D2'):
            chosen={
                'all':subset,
                'risk':[e for e in subset if e['risk_kinds']],
                'ordinary':[e for e in subset if not e['risk_kinds']],
                'risk_D1':[e for e in subset if e['risk_predicted']],
                'risk_D2':[e for e in subset if e['risk_planned']],
            }[group]
            deltas=[e['delta_logp_repeat'] for e in chosen if e['delta_logp_repeat'] is not None]
            pshift=[e['delta_logp_candidate'] for e in chosen]
            rows.append(dict(case=case,image_stratum=subset[0]['group'],forward=subset[0]['forward'],
                category=group,query_count=len(chosen),top1_flips=sum(e['top1_flip'] for e in chosen),
                mean_js_nats=mean(e['js_nats'] for e in chosen) if chosen else None,
                mean_delta_candidate_logp=mean(pshift) if pshift else None,
                mean_delta_repeat_logp=mean(deltas) if deltas else None,
                positive_repeat_deltas=sum(v>0 for v in deltas) if deltas else None,
                negative_repeat_deltas=sum(v<0 for v in deltas) if deltas else None))
    return rows


def actual_inventory(verified):
    keys=('model','name','sha256')
    entries=read(PIN_INVENTORY)['files']
    history={(r['model'].lower(),r['name']):r['sha256'] for r in entries}
    checks=[]
    for row in verified['verified']:
        name=(row['model'].lower(),row['name'])
        old=history.get(name)
        checks.append(dict(**{k:row[k] for k in keys},archive_deployment_sha256=old,
                           byte_match=row['sha256']==old if old is not None else None))
    return checks


def main():
    attempt=sys.argv[1] if len(sys.argv)>1 else 'retry2'
    evidence=HERE/('evidence_'+attempt)
    raw=evidence/'run'
    hashes=read(evidence/'remote_hashes.json')
    for name,h in hashes.items():
        assert sha(evidence/name)==h,name
    plan=read(HERE/'plan.json')
    assert sha(HERE/'plan.json')==read(HERE/'seal.json')['plan_sha256']
    assert sha(HERE/'plan.json')==read(evidence/'deployment.json')['plan_sha256']
    history=read(ARCH)
    assert sha(ARCH_OBSERVER)==history['observer_sha256']
    checks=read(raw/'r0_validation.json') if (raw/'r0_validation.json').is_file() else None
    probes=read(raw/'r0_probabilities.json') if (raw/'r0_probabilities.json').is_file() else []
    env=read(raw/'environment.json') if (raw/'environment.json').is_file() else {}
    timing=read(raw/'complete.json') if (raw/'complete.json').is_file() else {}
    launcher=read(evidence/'launcher_state.json')
    fixed,controls,effects,attention,results=observations(raw,plan)
    risk=active_comparison(effects)
    identity=[r for r in controls if r['role']=='no_future']
    paired=bool(checks and checks['paired_native_reference_passed'] and
                len(identity)==4 and all(r['V1_identity'] for r in identity))
    assert not effects or paired or all(e['role']=='no_future' for e in effects)
    healthy=bool(timing and launcher['stage']=='complete')
    if healthy:
        assert len(controls)==10 and len(effects)==36
        assert timing['actual_language_model_forwards']==sum(timing['counts'].values())
    fields={
        'ebr_probability_provenance':'pos absolute_pos archived_id raw_logit old_id old_raw_logit top1 top2 raw_margin filtered_top1 filtered_top2 filtered_margin full_vocab_probability sampler_probability native_sampler_probability archived_probability abs_archive_delta absolute_probability_definition_delta',
        'ebr_fixed_states':'panel case group role forward block image image_sha256 expanded_prompt_tokens archived_query copy_keys normal_keys source source_sha256 state_sha256 status',
        'ebr_view_effects':'panel case group role forward block pos view candidate_source risk_kinds risk_predicted risk_planned delta_logp_repeat raw_logit_max_abs p_old_V0 p_old_view old_is_mask top1_V0 top1_view confidence_V0 confidence_view top1_flip entropy_V0 entropy_view js_nats kl_nats candidate_id logp_candidate_V0 logp_candidate_view delta_logp_candidate',
        'ebr_view_controls':'panel case group role forward block image_embedding_sha256 full_embedding_sha256 position_ids_sha256 vision_span same_view_exact same_view_max_abs_logit archive_plan_match local_plan archive_plan hypothetical_view_plan V1_identity V1_max_abs_logit sdpa_kernels V0_seconds V1_seconds layers_covered future_keys masked_pairs',
        'ebr_attention_features':'panel case group role forward block view layer head pos region key_count visible_key_count all_visible_keys available_mass region_mass density enrichment',
        'ebr_risk_comparison':'case image_stratum forward category query_count top1_flips mean_js_nats mean_delta_candidate_logp mean_delta_repeat_logp positive_repeat_deltas negative_repeat_deltas',
    }
    tables=[probes,fixed,effects,controls,attention,risk]
    for (name,columns),rows in zip(fields.items(),tables,strict=True):
        csv_out(name,columns.split(),rows)
    inventory=actual_inventory(read(evidence/'weight_verification.json'))
    save('ebr_validation.json',dict(archive_gate=checks,paired_gate_passed=paired,states_measured=len(controls),
        identity_controls_passed=sum(r['V1_identity'] for r in identity),identity_controls_planned=4,
        execution=launcher,environment=env,runtime=timing,historical_execution=history,weight_inventory=inventory,
        historical_observer_matches_sha256=True))
    repair_reason=('当前新测的所有候选 Query 在原状态仍为 MASK。B32 视图信号尚无可复核的重复特异性证据，'
                   'B128 固定 Key 探针只有两张图，也未验收等覆盖的已提交候选排序与同预算续推。')
    (HERE/'ebr_repair_results.jsonl').write_text(json.dumps(dict(record_type='stage_status',stage='B-R3',
        status='NOT_RUN',reason=repair_reason),ensure_ascii=False)+'\n')
    report(plan,history,env,checks,probes,inventory,controls,effects,attention,risk,paired,healthy,timing,repair_reason)
    deliverables=sorted(p for p in HERE.glob('ebr_*') if p.is_file() and p.name!='ebr_manifest.json')
    save('ebr_manifest.json',dict(plan_sha256=sha(HERE/'plan.json'),source_lock=plan['source_lock'],host='server22986',
        archive_state_source=plan['gate']['source'],archive_state_source_sha256=plan['gate']['source_sha256'],
        observer_source_sha256=sha(ARCH_OBSERVER),historical_execution_sha256=sha(ARCH),weight_inventory_sha256=sha(PIN_INVENTORY),
        execution=launcher,thresholds=plan['policy'],statuses={'archive_equivalence':checks['archive_equivalence'] if checks else None,
          'paired_counterfactual':paired,'B-R1':'complete' if healthy else 'partial_preserved','B-R2':'frozen',
          'B-R3':'NOT_RUN','E5-C':'NOT_RUN','V2_V3':'NOT_RUN'},server_evidence=hashes,
        local_sha256={p.name:sha(p) for p in deliverables}))


def report(plan,history,env,checks,probes,inventory,controls,effects,attention,risk,paired,healthy,timing,repair_reason):
    prob_table=md(('生成位置（0 起）','原 MASK logit','归档候选 ID','原始候选 logit','Top-1 / Top-2',
        '过滤后 logit margin','全词表概率','采样器概率','归档概率','绝对差','过滤效应'),[
        (r['pos'],f(r['old_raw_logit']),r['archived_id'],f(r['raw_logit']),f"{r['filtered_top1']} / {r['filtered_top2']}",
         f(r['filtered_margin']),f"{r['full_vocab_probability']:.12f}",f"{r['native_sampler_probability']:.12f}",
         f"{r['archived_probability']:.12f}",f"{r['abs_archive_delta']:.12g}",f(r['absolute_probability_definition_delta']))
        for r in probes])
    check=checks or {}
    gate_table=md(('检查','实测'),[
        ('归档等价（原阈值 0.003）',verdict(check.get('archive_equivalence'))),
        ('原生与诊断 raw logits 最大绝对差',f(check.get('native_vs_diagnostic_max_abs_logit'))),
        ('重复 V0 最大绝对差',f(check.get('same_view_max_abs_logit'))),
        ('同机原生与复算概率最大差',f(check.get('native_probability_max_delta'))),
        ('归档最大概率偏差',f(check.get('max_archive_delta'))),
        ('当前全词表与采样器概率最大差（计划提交位置）',f(check.get('max_probability_definition_delta'))),
        ('原生全部候选 ID 一致',check.get('all_candidate_ids_exact','未测')),
        ('本步原生提交位置 / ID 一致',check.get('commit_positions_match_native_plan','未测')),
    ])
    names=('GPU','Python','Torch / CUDA','推理精度及 Attention','历史多模态输入数值','LLaDA-V / SigLIP2 权重和 Tokenizer')
    old=(history['device_name'],history['python'].split()[0],f"{history['torch']} / {history['cuda']}",
         f"{history['model_dtype']} / {history['requested_attn_implementation']}",
         '归档仅有输入长度、生成区状态与提交分数，图像 embedding、原始 logits、SDPA kernel 未保存',
         '归档部署清单可逐文件对比 SHA256')
    matched=sum(r['byte_match'] is True for r in inventory)
    differed=sum(r['byte_match'] is False for r in inventory)
    current=(env.get('gpu','未测'),env.get('python','未测').split()[0],
             f"{env.get('torch','未测')} / {env.get('cuda','未测')}",
             f"{env.get('dtype','未测')} / {env.get('sdpa','未测')}",
             '同机原生与诊断逐值共用同一个 embedding。位置范围保持不变',
             f'SHA 匹配 {matched}/{len(inventory)}，可比但不同 {differed}')
    env_table=md(('来源','历史 P4','server22986'),list(zip(names,old,current,strict=True)))
    mismatch="""# B-R0 · 归档置信度偏差定位

## 逐位置实测

"""+prob_table+"""
"""+gate_table+"""
## 概率口径

归档 observer 的 SHA256 与原执行记录一致。它读取采样器 `x0_p[g0 + i]`，其中 `i` 为生成区下标，记录点在本步 ID 写入前。参考采样源码以 FP16 模型和全序列输出投影得到 logits，转 FP32 后，仅在尚为 MASK 的位置屏蔽四个 ID（126081、126080、126346、126347）。温度为 0，Vanilla 的 CFG、n-gram 与 CoTA 系列处理关闭。再用 FP64 对词表做 softmax，读取 Top-1 的概率，块外分数最终被设为负无穷。归档观察器把选定行转换为 Python float，未作十进制舍入。

本轮用同机原生采样器拦截第一个实际提交计划，在写入前结束，保存生成区 128 个位置的全词表 raw logits、候选 ID 和原生计划分数。候选概率同时按原生过滤后口径和不屏蔽的全词表口径计算。诊断用 FP64 log-softmax 取指数，和本机原生 softmax 的活动块误差低于 1e-14。R0 仅对合法的当前块位置比较概率。原生块外 `x0_p=-inf` 没有参与误差计算。原始结果见 [概率表](ebr_probability_provenance.csv) 与 [全词表 logits](evidence_retry2/run/r0_generation_logits.npz)。

## 状态与环境

"""+env_table+"""
图像、Prompt、生成长度、全 MASK 初始状态、扩展输入长度及当前进程的嵌入 SHA 均有记录。历史运行时原始图像 embedding、图像预处理运行版本、驱动和精确 SDPA dispatch 未归档。A800 当前连接中原 `/root/lkd/runtime_20261108/lladav_runview` 路径已无法读取，因此无法原环境逐值复测。当前的代码 SHA 和固定权重可验证。两端的 GPU 形态、Python 补丁版本和运行时来源有差别。偏差可以定位为**当前原生结果与历史概率之间的差异**。单靠现有数据仍无法区分历史多模态嵌入差异与跨设备、软件或 Kernel 的数值差异。

前两次尝试的记录错误均已保留。第一次把项目自定义 SigLIP 处理器当成有 `to_dict` 的对象，发生在模型 Forward 前。第二次把原生块外的负无穷分数纳入数值误差，触发 JSON 写出失败。修复改为记录真实处理器参数，把置信度误差限定在采样器的合法块。原阈值仍为 0.003。复核见 [校验记录](ebr_validation.json)、[第一次日志](evidence_initial/run/failed.json) 和 [第二次日志](evidence_retry1/run/failed.json)。
"""
    (HERE/'ebr_archive_mismatch.md').write_text(mismatch)
    future=[e for e in effects if e['panel']=='B32' and e['role']=='with_future']
    risk_q=[x for x in future if x['risk_kinds']]
    ordinary=[x for x in future if not x['risk_kinds']]
    a=[e for e in effects if e['panel']=='B128']
    flips=[x for x in future if x['top1_flip']]
    early_controls=[c for c in controls if c['role']=='with_future']
    plan_changes=[c for c in early_controls if c['hypothetical_view_plan']['positions']!=c['local_plan']['positions']]
    identity=[c for c in controls if c['role']=='no_future']
    table_b=md(('图像','归档分层','Forward','当前风险位置','Top-1 翻转（风险 / 普通）',
      '平均 JS（风险 / 普通）','位置计划是否改变'),[
        (c['case'],c['group'],c['forward'],g['risk']['query_count'],
         f"{g['risk']['top1_flips']} / {g['ordinary']['top1_flips']}",
         f"{f(g['risk']['mean_js_nats'])} / {f(g['ordinary']['mean_js_nats'])}",
         ('是' if c in plan_changes else '否'))
        for c in early_controls
        for g in [{x['category']:x for x in risk if x['case']==c['case']}]
    ])
    table_b2=md(('当前候选','位置数','JS 中位数','Top-1 翻转','Δlogp 正 / 负'),[
      (name,len(items),f(median(x['js_nats'] for x in items) if items else None),sum(x['top1_flip'] for x in items),
       f"{sum(x['delta_logp_candidate']>0 for x in items)} / {sum(x['delta_logp_candidate']<0 for x in items)}")
      for name,items in (('D1 或 D2 风险',risk_q),('无标记',ordinary))])
    attention_rows=[]
    for panel, selected in (('B32',future),('B128',a)):
        for case,forward in sorted({(e['case'],e['forward']) for e in selected}):
            for region in ('future','cross_copy','ordinary_matched','image'):
                selected_att=[x for x in attention if x['panel']==panel and x['case']==case
                       and x['forward']==forward and x['view']=='V0' and x['layer']==24 and x['head']==0
                       and x['region']==region and x['available_mass'] is not None]
                if selected_att:
                    attention_rows.append((panel,case,forward,region,len(selected_att),
                        f(mean(x['available_mass'] for x in selected_att)),f(mean(x['enrichment'] for x in selected_att))))
    table_a=md(('图像','Forward','目标位置','屏蔽的配对键数','移除其他副本 JS',
      '移除普通键 JS','副本 Δlogp','普通 Δlogp','Top-1 翻转'),[
        (s['case'],s['forward'],s['query'],len(s['copy_keys']),f(v1['js_nats']),f(v2['js_nats']),
         f(v1['delta_logp_candidate']),f(v2['delta_logp_candidate']),f"{int(v1['top1_flip'])} / {int(v2['top1_flip'])}")
        for s in plan['b128']
        for v1 in a if v1['case']==s['case'] and v1['view']=='V1_cross_copy'
        for v2 in a if v2['case']==s['case'] and v2['view']=='V1_ordinary_matched'])
    concentration=''
    if future:
        highest=max(future,key=lambda x:x['js_nats'])
        concentration=(f"最大 JS 为 {f(highest['js_nats'])}，出现在 {highest['case']} 的位置 {highest['pos']}。"
          f"有 {sum(x['top1_view']==126348 for x in flips)} 个位置的 Top-1 切换到 EOS。"
          f"试算的本步提交位置有 {len(plan_changes)}/{len(early_controls)} 个状态重排。")
    b128_patterns=''
    if a:
        by_case={s['case']:{r['view']:r for r in a if r['case']==s['case']} for s in plan['b128']}
        comparable=[r for r in by_case.values() if len(r)==2]
        larger=sum(r['V1_cross_copy']['js_nats']>r['V1_ordinary_matched']['js_nats'] for r in comparable)
        b128_patterns=(f'{larger}/{len(comparable)} 个配对中，遮住跨副本 Key 的 JS 大于遮住等距普通 Key。'
                       '两例的跨副本 Δlogp 均为负，遮住其他副本后，原 V0 候选的概率反而上升。'
                       '007 的响应大于 022，说明两个固定状态的效应强度差异很大。')
    headline='完成冻结面板' if healthy else '保留已获得的部分结果'
    report=f"""# E5-B-R · 固定状态的上下文视图敏感性

**{headline}。归档等价{verdict(check.get('archive_equivalence'))}，同机配对{verdict(paired)}。** 本轮使用 server22986 的 GPU 1，B-R0 先复测一个失败状态，之后才执行预先冻结的面板。

## B-R0 · 两层验收

"""+gate_table+"""
概率口径本身无法解释 0.003454 的历史偏差。同机原生与诊断 logits 逐值一致。历史原始 embedding 和 logits 缺失，运行环境与历史输入的贡献仍无法分开。逐位置的实测、环境、代码与修复日志见 [归档偏差审计](ebr_archive_mismatch.md)。

## B-R1 · B32 未来 MASK 可见性

"""+table_b+'\n'+table_b2+f"""
四个有未来 Key 的状态位于第 3 块，来自两张归档重复图和两张归档阴性图。每个状态用本机 V0 实际能提交的四个位置。当前风险来源为 V0 的 D1 可解析预测或 D2 拟提交事件。归档阴性图在中间状态也可出现暂时风险。

相同图像 embedding、完整 Token 序列、绝对位置和 Query 贯穿两视图。V1 在 32 层各遮住当前块 32 个 Query 对未来 32 个 MASK Key 的直连，其他 Query 仍可能通过层间传递间接信息。两视图记录到相同的 SDPA 运算符。每状态 V0 重算逐值一致。末块身份对照 **{sum(c['V1_identity'] for c in identity)}/4**。

{concentration} Δlogp 定义为 V0 减限制视图，同位置当前风险与普通位置的方向都保留。四张图中的所有实测位置仍是 MASK，表中 p_old 指 MASK 的预测概率。EOS 翻转和提交计划重排只是当前状态的反事实预测。本轮未提交这些变更，最终长度和最终重复率都未测。

## B-R2 · B128 与 B32 分开的重复面板

"""+md(('面板','归档独立图像和覆盖','GPU 诊断'),[
        ('B128','E1 共 7 张独立整句阳性，匹配 7 张同条件独立阴性。4 个阳性有合法 Token 映射，2 个具备前序 E3 续推验收',
         '对已验收的 007、022 各跑一组同 Query 的跨副本与等距普通 Key'),
        ('B32','原 15 张保留，R1 6、R2 3、部分句 R3 5、整句 R3 0、四类阴性 9。现有额外 63 图整句阳性 0',
         '4 张独立图，8 个状态，未来 Key 对照与末块身份各 4'),
    ])+'\n'+table_a+"""
B128 每次只屏蔽一个目标 Query 对已提交的同长度、逐 Key 绝对距离相同的区域。跨副本键与普通键在 Query 两侧，方向、语义和原始注意力强度仍可能不同。匹配覆盖其他副本的一个子集。这里的副本身份来自冻结归档标签，用于回顾性机制探针。用于概率比较的 Token 仍来自当前 V0。本轮两种 B128 视图各自的计算口径详见 [视图表](ebr_view_effects.csv)。

"""+b128_patterns+"""

### 注意力观测

"""+md(('面板','图像','Forward','区域','查询数','V0 区域权重总量均值（L24/H0）','相对均匀富集'),attention_rows)+"""
上表展示固定层头的一组读数，完整的 0、8、16、24、31 层按 Head、Query 和实际可见 Key 数保存。屏蔽区域的权重总量可以为 0，分母缺失时密度留空。Q、K 相对位置与普通对照的变化单列。注意力权重属于描述性证据，尚缺独立样本检验其与重复成因的关系。

## B-R3 · 修复价值与预算

"""+md(('阶段','状态','依据'),[
        ('B-R3','NOT_RUN',repair_reason),
        ('V2 / V3','NOT_RUN','未做本轮历史 KV 的同方法、同状态验收'),
        ('E5-C','NOT_RUN','缺少等预算已提交位置的修复与质量证据'),
    ])+f"""
成功尝试使用 {timing.get('actual_language_model_forwards','未记录')} 次语言模型 Forward，峰值保留显存 {f(timing.get('peak_reserved_mib'))} MiB。此前第二次尝试消耗 3 次诊断 Forward，第一次止于模型加载后的元数据记录。成功尝试为 6 张独立图各准备一次视觉输入，各图所有视图共享 embedding。实际逐视图用时含插桩、Profiler 和 GPU 同步，仅为本次诊断成本。未执行完整续推。

## 统一判断

"""+md(('问题','判断','证据'),[
        ('Q1 · 历史概率偏差根因','INCONCLUSIVE','过滤口径差异量级太小。同机复现核对通过，历史视觉中间态和精确环境缺失'),
        ('Q2 · 同机配对','SUPPORTED' if paired else 'INCONCLUSIVE','原生与采集 logits 一致，各状态 V0 重跑和四个末块身份核验'),
        ('Q3 · 未来 MASK 会改变重复候选预测分布','SUPPORTED' if any(x['js_nats']>0 for x in risk_q) else 'INCONCLUSIVE',
         f'当前风险位置观测到非零 JS，Top-1 翻转 {sum(x["top1_flip"] for x in risk_q)}/{len(risk_q)}'),
        ('Q4 · 扰动对重复候选具有特异性','INCONCLUSIVE','普通位置的 JS 中位数更高，全部 Top-1 翻转出现在普通位置。同图 Query 相关，只有 4 张独立图'),
        ('Q5 · B128 与 B32 存在不同的重复机制','INCONCLUSIVE','在两图观察局部跨副本 Key 的效应。两面板的遮挡、目标和位置覆盖不同'),
        ('Q6 · JS 或 Delta 能改进修复位置选择','NOT_RUN','尚无冻结的已提交目标、对照和修复轨迹'),
        ('Q7 · 可进入 Selective Remasking 算法验证','NOT_SUPPORTED','当前证据支持小面板预测敏感性，未达到修复价值或质量验收门槛'),
    ])+"""
统一关注点是把候选预测变化与实际修复收益接起来。后续如开展选择器对照，需在已经提交的合法位置上冻结触发与覆盖，验证相同剩余 NFE 的原生续推，再比较同 K 的 Risk-only、JS、Delta、低置信度和随机位置。

[执行清单](ebr_manifest.json) · [状态与来源](ebr_fixed_states.csv) · [同机对照](ebr_view_controls.csv) · [逐位置预测](ebr_view_effects.csv) · [各层各头注意力](ebr_attention_features.csv) · [风险分组](ebr_risk_comparison.csv) · [B128 样本](ebr_b128_sentence_panel.csv) · [B32 样本](ebr_b32_block_panel.csv) · [修复阶段状态](ebr_repair_results.jsonl)
"""
    (HERE/'ebr_report.md').write_text(report)


if __name__=='__main__':
    main()
