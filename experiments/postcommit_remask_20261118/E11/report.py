"""Render the independently audited CPU and GPU stages, including pending runs."""
from collections import Counter, defaultdict
import csv
from statistics import mean
from pathlib import Path
import json

from prepare import BASE,HERE,read,write,sha

FILES=('e11_visible_reference_audit.csv','e11_recovery_timeline.csv','e11_state_validation.json',
       'e11_reference_counterfactual.csv','e11_normal_span_matching.csv','e11_joint_remasking_results.csv',
       'e11_asymmetric_remasking_results.csv','e11_confidence_heatmap.html','e11_visual_fact_review.html','e11_report.md')
LABEL={'full_phrase':'完整短语','full_sentence':'整句'}
USED=['C0','C1','full_span']
FOOT={'C0':'完整撤销靶段','C1':'保留一轮后重生成','E9R_hold3':'历史三轮 Hold','full_span':'完整撤销靶段',
      'full_span_hold_1':'保留一轮后重生成'}


def rows(name):
    with (HERE/name).open() as f:
        return list(csv.DictReader(f))


def tab(head,body):
    return '\n'.join(['| '+' | '.join(head)+' |','| '+' | '.join(['---']*len(head))+' |']+
                     ['| '+' | '.join(show(v).replace('|',r'\|').replace('\n',' ') for v in row)+' |' for row in body])


def pos(v):
    return '、'.join(f'{min(q["positions"])}–{max(q["positions"])}' for q in v) or '—'


def show(v):
    return '—' if v is None else str(v)


def pct(v):
    return f'{v*100:.1f}%' if v is not None else '—'


def num(v,n=5):
    return f'{v:.{n}f}' if v is not None else '—'

def pp(v):
    return f'{v:+.6f}' if v is not None else '—'


def main():
    states=read(HERE/'e11_state_validation.json')
    p=read(HERE/'plan.json')
    out=read(HERE/'audit.json')
    stats=rows('e11_visible_reference_audit.csv')
    trigger=rows('archived_recovery.csv')
    matched=rows('e11_normal_span_matching.csv')
    b=out['b']; c=out['c']
    launcher=states.get('launcher') or {}
    done=launcher.get('stage')=='complete' and out['gpu'] is not None
    remote_stage=launcher.get('stage','unverified')
    body_a=[]
    groups=defaultdict(list)
    for x in stats:
        groups[(x['case'],x['stage'])].append(x)
    for (case, stage),r in groups.items():
        a0=next(x for x in r if x['role']=='frozen_reference_A')
        b0=next(x for x in r if x['role']=='frozen_target_B')
        alter=[x for x in r if x['role']=='other_visible']
        geo=json.loads(b0['attention'])
        # Archive has target-only attention for 007. Its local ordinary region
        # was never observed in this exact state.
        mass=(f"参考 {pct(geo['query_heads_mean_reference_mass'])}，图像 {pct(geo['query_heads_mean_image_mass'])}"
              if geo['availability'].startswith('ARCHIVE') else '同状态未记录')
        alt='；'.join(f"{pos([dict(positions=json.loads(v['positions']))])} {v['text'].strip()}" for v in alter) or '—'
        body_a.append((case[-3:],LABEL[stage],b0['forward'],pos([dict(positions=json.loads(b0['positions']))]),
                        pos([dict(positions=json.loads(a0['positions']))]),
                        pct(float(b0['context_commit_rate'])),b0['visible_full_alternative_count'],
                        alt,mass))
    g=defaultdict(list)
    for x in trigger:
        g[(x['case'],x['stage'],x['source_arm'])].append(x)
    ta=[]
    for (case,stage,arm),rs in g.items():
        find_first=[x for x in rs if x['is_first']=='True']
        cm=[x for x in rs if x['commit_id']]
        jumps=[f'{x["position"]}@F{x["forward"]}' for x in rs if x['flipped_to_old_after_nonold']=='True']
        ta.append((case[-3:],LABEL[stage],FOOT[arm],pct(mean(float(x['old_probability']) for x in find_first)),
                   f"{sum(v['commit_restored']=='True' for v in cm)}/{len(cm)}",', '.join(jumps) or '—'))
    ma=[]
    for x in matched:
        if x['chosen']!='True':
            continue
        d=json.loads(x['imbalance'])
        ma.append((x['case'][-3:],x['forward'],len(json.loads(x['positions'])),x['reference_text'].strip(),
                  x['text'].strip(),f"{d['center_distance']:+.1f}",f"{d['mean_age']:+.1f}",
                  f"{100*d['mean_confidence']:+.2f} pp",d['adjacent_word_duplicates'],f"{d['nearby_committed']:+.2f}"))
    tr=[]
    for z in b:
        tr.append((z['case'][-3:],z['branch'],z['status'],pct(z.get('mean_old_probability')),pct(z.get('old_top1_rate')),
                   num(z.get('mean_entropy_nats'),3),num(z.get('mean_margin'),3),num(z.get('median_js_vs_B3'),4),
                   pp(z.get('reference_specific_effect_pp')),pp(z.get('reduction_vs_target_only_pp')),
                   z.get('target_top1_flips_vs_B3'),z.get('target_top1_decoded','—')))
    cr=[]
    factual={'A':'完全恢复','B':'字面变化但仍语义重复','C':'重复减少伴事实或句法损伤','D':'质量保持型部分改善','E':'质量保持型完整修复'}
    for r in c:
        cr.append((r['case'][-3:],r['branch'],r['status'],r.get('logical_nfe','—'),r.get('actual_forwards'),
                   r.get('natural_commits'),r.get('explicit_restore_count','—'),
                   r.get('release_forward') or '—',pct(r.get('target_old_id_restore_fraction')),
                   r.get('sentence_pairs','—'),r.get('sentence_pairs_delta','—'),
                   factual.get(r.get('quality_layer'),r.get('quality_layer','—'))))
    performed=[z for z in b if z['branch']=='B2' and z['status']=='MEASURED']
    positive_abs=[z for z in performed if z['reduction_vs_target_only']>p['gate']['numerical_tolerance']]
    positive_match=[z for z in performed if z.get('reference_specific_effect') is not None and z['reference_specific_effect']>p['gate']['numerical_tolerance']]
    finals=[r for r in c if 'text' in r]
    joint=[r for r in finals if r['branch'] in ('C1','C2')]
    asym=[r for r in finals if r['branch'] in ('C3','C4')]
    new=[r for r in finals if r['branch']!='C0']
    fully_reviewed=bool(new) and all(r['fact_review_status']=='ASSISTANT_QUALITATIVE_IMAGE_REVIEW' for r in new)
    q6=[r for r in new if r.get('quality_layer') in ('D','E')]
    q2="SUPPORTED" if positive_abs else "NOT_SUPPORTED" if performed else "NOT_RUN"
    q3="SUPPORTED" if positive_match else "NOT_SUPPORTED" if performed else "NOT_RUN"
    q4="SUPPORTED" if any(r['content_sentence_r3'] for r in joint) else "NOT_SUPPORTED" if joint else "NOT_RUN"
    q5="SUPPORTED" if any(x['branch']=='C3' and x['target_old_id_restore_fraction']<1 for x in asym) else "NOT_SUPPORTED" if asym else "NOT_RUN"
    q6_status="SUPPORTED" if q6 else "NOT_SUPPORTED" if fully_reviewed else "INCONCLUSIVE" if new else "NOT_RUN"
    q7_status="INCONCLUSIVE" if q6 else "NOT_SUPPORTED" if fully_reviewed else "INCONCLUSIVE" if performed else "NOT_RUN"
    if done:
        progress=f"固定状态 GPU 作业已结束，本轮真实语言模型调用 {out['gpu']['actual_calls']} 次。C 的实际续推和事实审阅状态见各分支。"
    elif remote_stage=='waiting_stable_free_memory':
        cards=launcher.get('cards',{})
        free='、'.join(f"{k} 号卡 {v['free_MiB']:,} MiB" for k,v in cards.items())
        wait=launcher.get('admission_seconds')
        admission=("发现空卡且可用显存达 32,000 MiB 时立即领取" if wait==0 else
                   f"空卡可用显存达 32,000 MiB 且持续 {wait} 秒后领取")
        progress=f"E11-A 完成。server22986 的等待器按规则{admission}。最近检查 {free}。B/C 尚未启动 GPU。"
    else:
        progress=f"E11-A 完成。GPU 等待器最近状态为 {remote_stage}；B/C 以表内保存的逐状态证据为准。"
    restore_rows=[(r['case'][-3:],r['branch'],r['release_forward'],r['reference_text_after_release'],
                   r['target_text_after_release'],r['reference_target_same_words_after_release'],
                   r.get('target_semantic_repeat_remaining')) for r in asym if 'target_text_after_release' in r]
    costs=Counter()
    reuse=Counter()
    synthesis_b=[]
    synthesis_c=[]
    wall_text=''
    if out['gpu']:
        for case in out['gpu']['cases'].values():
            costs.update(case['calls'])
            reuse.update(case['shares'])
        assert costs.total()==out['gpu']['actual_calls']
        assert sum(r['actual_forwards'] for r in new)==costs['C_native_budget']
        observed=(HERE/'evidence/worker_wall_clock.txt')
        if observed.is_file():
            stamps={path:(int(start),int(end)) for path,start,end in
                    (line.split() for line in observed.read_text().splitlines())}
            if stamps['worker.log'][0]>0:
                total=stamps['run/complete.json'][1]-stamps['worker.log'][0]
                b_end=stamps['run/B_stage_finished.json'][1]-stamps['worker.log'][0]
                wall_text=f'从 worker 日志创建至结果落盘约 {total} 秒，四图 B 与原生续推验收在约 {b_end} 秒时齐备。'
    if len(performed)==4 and done:
        summary={z['case'][-3:]:z for z in performed}
        pp_by=lambda k:pp(summary[k]['reference_specific_effect_pp'])
        synthesis_b=[
            f"**066 的同 K 差最大。** B1、B2、B3 的旧 ID 概率分别为 43.55%、5.95%、35.54%。"
            f"参考特异效应为 {pp_by('066')} 个百分点，B2 相对 B3 翻转了 16/24 个 Top-1。"
            "暂态文本主要是冠词和标点，说明旧模板预测受冲击，尚未形成可读的新描述。"
            "普通段比参考段更远 107 个 Token，历史置信度低 27.63 个百分点，结果限于这个弱匹配对照。",
            f"**022 只是小的有符号差值。** 同 K 平均差 {pp_by('022')} 个百分点，仅有 1/8 个 Top-1 翻转。"
            "两组各有 4/8 个位置把旧 ID 预测为 Top-1。它满足启动门槛，但数值过门槛并不等于实际可读性改善。",
            f"**007 和 059 的普通遮蔽更有利于压低旧 ID 概率。** 对应参考特异效应为 {pp_by('007')} 和 {pp_by('059')} 个百分点。"
            "007 的 B2 相比 B1 均值略低，旧 ID Top-1 却由 6/7 增至 7/7。059 的 B2 相比 B1 均值也上升。两例均未进入 C。",'',
        ]
    if fully_reviewed and done:
        synthesis_c=[
            '**066 的完全恢复被打破，全文重复仍在。** C3 在 F49 自然提交完 B，显式恢复 A 后还有 15 次原生 Forward。'
            'C3 靶段旧 ID 恢复 9/24，C4 为 24/24。两臂都是 124 个自然提交加 24 个显式恢复。'
            'C3 在恢复点写成右侧马桶刷，和参考洗手盆句不同，但最终整句对为 4，等于原生的 4 对，'
            '低于 C4 的 10 对。恢复的洗手盆说法在别处重现，马桶刷、手纸和垃圾桶相关说法也重复。其中马桶刷可见，'
            '原生已提到这一事实；其余相关对象及方位仍有无法核实之处。',
            '**022 的字面变化大于语义变化。** C3 在 F27 恢复 A，靶段旧 ID 恢复 3/8，C4 为 8/8。'
            '两臂均为 40 个自然提交加 8 个显式恢复。C3 的整句对归零，但全文仍两次描述背景树，'
            '并丢失砌体和多个窗洞，新增断裂句法。C4 也因语法改坏而未被正式整句检测计为重复。',
            '**联合撤销也可能重新生成重复。** 066 C1 和 C2 分别留下 2 对及 1 对整句重复，并出现新重复句签名。'
            '022 C1 清除了整句签名却删去多个窗洞并引入复词，C2 则完整恢复靶段。'
            '2 个通过门槛的状态产生 8 条新续推，分层为 A 3 条、B 1 条、C 4 条、D 0 条、E 0 条。'
            '这里 A 指靶段完全恢复，其它位置仍可能改变；C 指重复减少同时伴随质量损伤。','',
        ]
    report=[
        '# E11 · Reference-isolated Remasking 与非对称双区域重新去噪','',
        '**'+progress+'**','',
        '## E11-A · 当前可见参考与预测恢复','',
        tab(['图','冻结范围','提交后 F','目标 B（零起算）','参考 A（含端点）','已提交比例（含 EOS）','额外完整同词副本','其他局部或近似模板','同状态归档 Attention'],body_a),'',
        '引用坐标仅来自冻结当步已经提交且通过词边界检验的内容。完整同词副本、局部精确短语和单词编辑模板分开。终点文本只用于离线判定保留或恢复。','',
        '007 只有一份完整的非靶同词参考 [12–18]。另外还可见右侧版本和两处 on the the side of the image（[104–110]、[119–125]）。066 有一份完整参考 [183–206]，并有三个与左右方位相关的同词局部短语。059 在旧 ID 恢复率低的情况下也保留一个局部模板，模板可见与旧 ID 高恢复之间目前只有并存证据。','',
        tab(['图','范围','归档分支','第一轮平均旧 ID 概率','自然提交旧 ID / K','重新预测为旧 ID 的位置@轮'],ta),'',
        '007 的位置 36 在 F19 预测回到旧 ID，历史完整短语最终恢复 7/7。其 Hold 的 F18 还提交出 B 以外的 of the image（[96–98]）。066 完整撤销后在 F43、F45、F49 见到若干位置恢复旧 Top-1，最终恢复 24/24。059 无上述 Top-1 回转，完整撤销后只恢复 4/11，历史一轮 Hold 为 0/11。022 整句 Hold 的 F28 增加了 B 以外的 of the tower（[72–74]）。这些都是历史上下文变化记录，未证明参考导致回转。','',
        'Attention 缺少同状态归档时留空。007 历史 B1 参考与图像 mass 是 5 个采样层上对目标 query 的均值，键数不同，不将质量或因果作用倒推自 mass。新 GPU 首轮会在同一次真实 Forward 中旁路记录图像、指定 A、指定 C 和普通局部已提交位置，并区分键数、密度以及这些位置是否正在 MASK。','',
        '## E11-B · 同 K 参考隔离','',
        tab(['图','F','K','参考 A','冻结普通 C','距离差（Token）','年龄差（轮）','置信度差','C 相邻重复词数','周边已提交比例差'],ma),'',
        'C 从当时完整提交、词边界合法、连续同 K 的候选选择，排除可见复制模板及包含 A/B 的完整句。残余差距按 C−A 报告。四组均为弱对照。007 的 C 含与目标无关的 scene scene，059 的 C 含 white white。066 的普通段远于 A 且历史置信度低 27.63 个百分点。022 的普通段更年轻 14.1 轮。固定这些差值后不根据输出换段。','',
        tab(['图','分支','状态','p(old)','原 ID Top-1','熵（nat）','logit margin','JS vs B3 中位（nat）',
             'B3−B2（百分点）','B1−B2（百分点）','Top-1 翻转数 vs B3','B 暂态候选'],tr),'',
        'B0 读取已提交 B 的原生 logits，属于辅助记录。只有 B1/B2/B3 在目标 B 为 MASK 时构成同口径比较。主效应为 mean p(B3)−mean p(B2)，按独立图像报告百分点，逐 Token 明细单列。B2 相比 B1、B3 均下降且超过 10⁻⁶（0.0001 个百分点）才触发该图 C。这个门槛区分数值噪声，不代表具有实际意义的变化。结合绝对百分点、Top-1 翻转数、JS 与实际预测序列解释变化幅度。','',
        *synthesis_b,
        '## E11-C · 原生 NFE 内的联合与非对称续推','',
        tab(['图','臂','当前状态','逻辑 NFE','实跑 Forward','自然提交数','显式恢复数','恢复时刻 F',
             '靶段旧 ID 恢复','全文整句对','整句对差','质量分层'],cr),'',
        'C0 复用完全等价的历史靶段撤销。C1/C2 是同 K 联合重新提交。C3/C4 屏蔽同 K 的 A 或 C，B 经原生置信度排序自然提交完才显式恢复原 ID。隔离期间其它位置正常预测与提交。最后一轮才完成 B 则标记不可行；不会为满足配额强制选择低置信度位置。自然提交和显式恢复分列。','',
        tab(['图','原生总 NFE','剩余','原 MASK','靶 K','C1/C2 自然提交总数','C3/C4 自然提交总数','显式恢复数','CPU 静态容量'],[
          (s['case'][-3:],s['limit'],s['limit']-s['forward'],s['feasibility']['native_mask'],len(s['B']),
           sum(s['feasibility']['matched_joint']),sum(s['feasibility']['matched_asym_natural']),
           s['feasibility']['asym_explicit_restore'],'可安排' if s['feasibility']['asym_can_finish_before_last'] else '不可安排')
          for s in p['states']]),'',
        '静态容量可安排只说明存在分配方式。自然排序是否在末轮之前完成 B，需要真实续推。图文质量依据原始图像、完整上下文、事实与语法逐项核查，属于助手定性审阅。A 表示靶段完全恢复，B 表示字面变化但仍有语义重复，C 表示重复减少伴随事实或句法损伤，D 与 E 分别为保质部分改善和完整修复。','',
        '## 恢复参考后的复查','',
        (tab(['图','臂','显式恢复 F','恢复后的参考片段','恢复后的靶段','恢复时同词','最终语义重复'],restore_rows)
         if restore_rows else '暂无显式恢复后的真实输出。'),'',
        *synthesis_c,
        '## 实际 Forward 开销','',
        (tab(['阶段','实际语言模型 Forward','精确状态 logits 复用'],[
            (label,costs[name],reuse[name]) for label,name in [
             ('原生续推验收（首步兼作 B0）','native_validation'),('B1–B3 首轮诊断','B_first_diagnostic'),
             ('C 新续推','C_native_budget')]]) if out['gpu'] else '本轮 GPU 尚无完成记录。历史 C0 与新增语言模型调用分开。'),'',
        *([wall_text+f" 实测 PyTorch 峰值 reserved {out['gpu']['peak_reserved_mib']:,.0f} MiB。表中首轮 logits 复用不增加实际调用。", '']
          if wall_text else []),
        '## 统一判断','',
        tab(['问题','判断','证据'],[
          ('Q1 · 高恢复时是否还有多个可见副本','SUPPORTED','007/066 均有额外局部或近似模板；额外完整同词副本为 0。'),
          ('Q2 · 撤销参考是否降低旧 ID 概率',q2,f'{len(positive_abs)}/{len(performed)} 已测图为正' if performed else '等待 B2。'),
          ('Q3 · 是否超过同 K 普通撤销',q3,f'{len(positive_match)}/{len(performed)} 已测图为正；匹配误差较大。' if performed else '等待 B3−B2。'),
          ('Q4 · 联合撤销后是否仍有重复',q4,f'{sum(r["content_sentence_r3"] for r in joint)}/{len(joint)} 个已测分支仍有正式整句重复。' if joint else '依赖 B 的实测门槛。'),
          ('Q5 · 非对称隔离是否带来持续改变',q5,'按恢复后靶段与同 K 对照判定。' if asym else '依赖通过门槛后的 C3/C4。'),
          ('Q6 · 原生 NFE 内是否观察到保质改善',q6_status,f'{len(q6)} 条已核为 D/E。' if new else '无新续推输出。'),
          ('Q7 · 是否值得作为最终方法模块',q7_status,'需保质输出及独立样本。' if performed else '等待实测隔离证据。')]),'',
        '当前比较只隔离被冻结的 A。其余模板留在输入中，数量不随影响大小调整。先比较同 K 控制，结论按当前四个位置匹配的误差解释。','',
        '[可见参考审计](e11_visible_reference_audit.csv) · [恢复热图](e11_confidence_heatmap.html) · [状态验收](e11_state_validation.json) · [同 K 配对](e11_normal_span_matching.csv) · [首帧反事实](e11_reference_counterfactual.csv) · [逐 Token 预测与 Top-K](e11_counterfactual_positions.csv) · [首轮注意力](e11_observed_attention.csv) · [联合续推](e11_joint_remasking_results.csv) · [非对称续推](e11_asymmetric_remasking_results.csv) · [图文审阅](e11_visual_fact_review.html) · [运行清单](e11_manifest.json)',''
    ]
    (HERE/'e11_report.md').write_text('\n'.join(report))
    for d,f in {'E9-R':'e9r_manifest.json','E10':'e10_manifest.json','E9':'e9_manifest.json'}.items():
        assert sha(BASE/d/f)==p['source_manifests'][d]
    manifest=dict(experiment='E11',date_local='2026-11-28',status='complete_fixed_scope' if done and (not new or fully_reviewed) else 'ongoing',
                  stages={'archive_CPU':'complete','B':('complete' if done else remote_stage),
                          'C':('quality_complete' if fully_reviewed else 'quality_pending' if new else 'gate_not_met_or_pending')},
                  temperature=0,seed=p['seed'],
                  runtime_versions={k:p['environment'][k] for k in ('python','torch','transformers','cuda','hidden_dtype')},
                  tokenizer_sha256=p['tokenizer_sha256'],native_source_fingerprints=p['source_lock'],
                  input_plan_sha256=sha(HERE/'plan.json'),archived_manifests=p['source_manifests'],
                  gpu_host='server22986',actual_forward=out['gpu']['actual_calls'] if out['gpu'] else None,
                  cpu_scope=dict(states=len(groups),distinct_images=len({k[0] for k in groups}),archived_position_F=out['archived_rows']),
                  launcher=launcher,gate=p['gate'],schedule=[s['feasibility'] for s in p['states']],
                  primary_images=[{k:s[k] for k in ('case','image_id','image_sha256','archival_trace_sha256','state_sha256')} for s in p['states']],
                  deliverable_sha256={f:sha(HERE/f) for f in FILES})
    ev=HERE/'evidence'
    manifest['local_evidence_sha256']={str(f.relative_to(ev)):sha(f) for f in sorted(ev.rglob('*')) if f.is_file()}
    if done:
        manifest['completion_audit']=dict(new_C_arms=len(new),reviewed_new_C_arms=sum(
            r.get('fact_review_status')=='ASSISTANT_QUALITATIVE_IMAGE_REVIEW' for r in new),
            quality_counts=dict(Counter(r.get('quality_layer') for r in new)),
            case_costs=out['gpu']['cases'])
        manifest['supplementary_sha256']={f:sha(HERE/f) for f in (
            'e11_counterfactual_positions.csv','e11_observed_attention.csv','quality_notes.json',
            'e11_gpu_evidence_sha256.txt','e11_gpu_evidence.tar.gz')}
    write('e11_manifest.json',manifest)


if __name__=='__main__':
    main()
