"""Report legal coverage, target-local outcomes and quality against Native."""
from collections import Counter,defaultdict
import csv,json
from pathlib import Path
from scout import HERE,BASE,SOURCES,read,write,sha,dec

FILES=('e14_local_repetition_timeline.csv','e14_commitment_opportunities.csv','e14_early_risk_states.jsonl',
       'e14_quota_validation.csv','e14_preventive_remasking_results.csv','e14_quality_review.html','e14_report.md')


def rows(name):
    with (HERE/name).open() as stream:
        return list(csv.DictReader(stream))


def value(x):
    return '—' if x is None else str(x).replace('|',r'\|').replace('\n',' ')


def table(head,values):
    return '\n'.join(['| '+' | '.join(head)+' |','| '+' | '.join('---' for _ in head)+' |']+
                     ['| '+' | '.join(map(value,r))+' |' for r in values])


def percent(x):
    return f'{x*100:.2f}%' if x is not None else None


def main():
    p=read(HERE/'plan.json')
    a=read(HERE/'audit.json')
    launch=a['launcher']
    phase=launch.get('stage','UNVERIFIED')
    actual=a['gpu']
    traces=rows('e14_local_repetition_timeline.csv')
    opp=rows('e14_commitment_opportunities.csv')
    alerts=read(HERE/'all_risk_events.json')
    prefix=Counter()
    seen=defaultdict(set)
    for v in alerts:
        prefix[v['status']]+=1
        seen[v['status']].add(v['case'])
    completed=defaultdict(Counter)
    first={}
    end={}
    no_mapping_counts=Counter()
    for r in traces:
        case=r['case'];F=int(r['forward'])
        for e in json.loads(r['first_completed_events']):
            completed[case][e['kind']]+=1
            first.setdefault((case,e['kind']),F)
        if F==32:
            end[case]=r
        no_mapping_counts[case]+=bool(json.loads(r['unaligned_after_runs']))
    chance=defaultdict(list)
    for j in opp:chance[j['pair_class']].append(j)
    opportunity=[]
    for k in ('R1','ORDINARY'):
        v=chance[k]
        opportunity.append((k,len({r['case'] for r in v}),len(v),
                             sum(r['same_completion_forward']=='True' for r in v),
                             sum(r['all_tokens_parallel']=='True' for r in v)))
    results=a['results']
    measured=[z for z in results if z['status']=='MEASURED']
    reviewed=bool(measured) and all(z['quality_layer']!='PENDING_REVIEW' for z in measured)
    success=[x for x in measured if x['arm']!='B0' and x['quality_layer'] in ('D','E')]
    positive=[s for s in p['states'] if s['role']=='mechanism_positive']
    negatives=[z for z in results if z['status'].startswith('ARCHIVED_')]
    sample=positive[0]
    event=sample['event']
    validation=rows('e14_quota_validation.csv')
    if phase=='waiting_stable_free_memory':
        resources='、'.join(f"{i} 号 {c['free_MiB']:,} MiB" for i,c in launch.get('cards',{}).items())
        progress=f'E14-A 归档审计完成。唯一新图的四臂已冻结并部署。22986 最近检查 {resources}，两卡均有计算进程，B 尚未启动。'
    elif phase=='complete':
        progress=f'E14-B 在 22986 的 {launch["card"]["index"]} 号卡共享显存下完成，有效实测 {len(measured)} 臂，原图质量核查{"已完成" if reviewed else "待完成或无合法输出"}。'
    else:
        progress=f'E14-A 归档审计完成。实际 GPU 状态为 {phase}，各臂按证据发放结果。'
    method_rows=[]
    for r in results:
        method_rows.append((r['case'][-3:],r['arm'],r['status'],r.get('remask_count'),r.get('natural_commits'),r.get('extra_natural_writes'),
          r.get('first_target_F'),r.get('target_presence_steps'),r.get('original_target_still_present'),
          percent(r.get('content_R1_coverage')),percent(r.get('content_R2_coverage')),r.get('formal_R3_pairs'),
          r.get('native_logic_nfe'),r.get('actual_calls'),r.get('quality_layer')))
    statement=[]
    if measured:
        for z in measured:
            start=z['first_target_F']
            onset=f'冻结事件从 F{start} 起出现，共 {z["target_presence_steps"]} 轮' if start is not None else '整个续推均未出现冻结事件'
            statement.append(f"- **{z['arm']}。** {onset}。"
                             f"终点同签名但不在冻结坐标的事件 {z['same_signature_off_target_total']}，"
                             f"相对原生新增的其它局部事件 {z['added_events_outside_exact_target']}。"
                             f"{z.get('evidence','')} 保留的自然写入和撤销总数见表。")
        statement.append('')
        paired={r['arm']:r for r in measured}
        if 'B1' in paired and 'B3' in paired:
            statement.extend([table(['比较臂','冻结周期首次 F','冻结周期持续轮数','全文 R1','全文 R2 覆盖','严格 R2 事件数','R3 整句对','质量层','额外自然写入'],[
              (r['arm'],r['first_target_F'],r['target_presence_steps'],percent(r['content_R1_coverage']),
               percent(r['content_R2_coverage']),r['filtered_local_R2'],r['formal_R3_pairs'],r['quality_layer'],r['extra_natural_writes']) for r in (paired['B1'],paired['B3'])]),''])
    scope_analysis=HERE/'scope_analysis.md'
    if measured and scope_analysis.exists():
        statement.extend([scope_analysis.read_text().strip(),''])
    all_gpu_good=phase=='complete' and actual is not None
    complete=all_gpu_good and (reviewed or not measured)
    q3='NOT_RUN' if not measured else 'INCONCLUSIVE' if not reviewed else 'NOT_SUPPORTED' if not any(
        x['arm']=='B2' for x in success) else 'INCONCLUSIVE'
    q4='NOT_RUN' if not measured else 'INCONCLUSIVE' if not reviewed else 'NOT_SUPPORTED' if not any(
        x['arm']=='B3' for x in success) else 'INCONCLUSIVE'
    q5='NOT_RUN' if not measured else 'INCONCLUSIVE' if not reviewed else 'SUPPORTED' if success else 'NOT_SUPPORTED'
    q6='NOT_RUN' if not measured else 'INCONCLUSIVE' if not reviewed or success else 'NOT_SUPPORTED'
    text=[
        '# E14 · Early-stage Preventive Span Remasking','',
        '**'+progress+'**','',
        '## E14-A · 真实形成时序与可观察提交机会','',
        '24 张 E8/E9 对照图、768 个原生 L256/B256/S32 状态。当前检测只看已提交文本和当轮拟提交 Top-1。'
        '4 张另有完整 MASK Top-1 回放，可单列全预测风险。其它图未计划提交的预测缺失。终点文本用于评估覆盖，'
        '未参与已提交组件或在线触发的构造。','',
        table(['图','首次观察 R1','首次观察 R2','首次认证时序事件 R1','首次认证时序事件 R2','末帧严格 R1/R2','含不可回环 run 的轮数'],[
            (k[-3:],first.get((k,'R1')),first.get((k,'R2')),completed[k]['R1'],completed[k]['R2'],
             end[k]['current_completed_R1']+'/'+end[k]['current_completed_R2'],no_mapping_counts[k]) for k in sorted(end)]),'',
        table(['配对类型','图数','可观察相邻词机会','两词完成于同一轮','全部 Token 同轮写入'],opportunity),'',
        '普通相邻词按观察到的相邻、非同词、两词均通过内容和词边界门槛计数。重复相邻词使用同一边界规则。'
        '每个词对坐标、词形和两词各自全部 Token 的首写逐条保存。29/29 个可认证的 R1 词对完全同轮写入，普通词对为 80/200。'
        '这是同轮提交与局部重复的关联证据。分母只覆盖当步可验证的相邻位置，同一图中的词对也可能相关。','',
        table(['状态','归档观察数','独立图数','解释'],[
            ('A · 全 MASK，与当轮计划一致',prefix['A_ALL_MASK_PLANNED'],len(seen['A_ALL_MASK_PLANNED']),'K=0，无合法撤销。'),
            ('A · 完整虚拟 Top-1 状态',prefix['A_ALL_MASK_VIRTUAL_ONLY'],len(seen['A_ALL_MASK_VIRTUAL_ONLY']),'仅 4 图有完整预测，用途是观察，可能与上行重合。'),
            ('部分可见但 K=0',prefix['K0_SCHEDULE_ONLY'],len(seen['K0_SCHEDULE_ONLY']),'另一副本尚无完整已提交词。'),
            ('B · 部分提交且 K>0',prefix['B_PARTIAL_COMMITTED'],len(seen['B_PARTIAL_COMMITTED']),'同图同轮多个嵌套周期分别记录。'),
            ('C · 严格映射下已经完成',sum(sum(x.values()) for x in completed.values()),
             sum(bool(x) for x in completed.values()),'首次完整可见的坐标计数。')]),'',
        '本轮从早期状态冻结一个已提交的完整参考副本，以及含合法完整已提交词和当轮仍为 MASK 的目标副本。'
        '单纯功能词及常见强调词的重复被排除。局部周期的词边界必须通过可观察 run 的 Token 回环，标点及换行作为硬边界。'
        '因此尾部解码的文本级 R1/R2 覆盖与严格在线风险使用不同覆盖口径。','',
        '## 冻结面板与 F15 预算验收','',
        f"两张图有 CPU 配额可行的 B 事件。094 曾作为 E13 图像对照，冻结规则优先新图，故执行候选只有 015。"
        f"015 在 F{event['forward']} 目标形成前观察到参考 {event['ref']}，目标中 {event['remask']} 已写入，"
        f"位置 {event['pending']} 仍为 MASK。它预测 pattern，完成相邻两份 the the pattern of。"
        '定位仅依据当轮计划形成的重复。015 的全文此前已出现其它重复（R1 最早 F1，R2 最早 F11），所以这里只测试预防一个尚未形成的局部副本。','',
        table(['图','是否有 B 触发','独立终点文本检查','用途'],[
            (z['case'][-3:],'无',z['text_level_terminal_events'],
             '终点存在 R1，排除为真阴性' if z['text_level_terminal_events'] else '归档无触发且终点无对应词面重复') for z in negatives]),'',
        '008 与 011 的最终 Token run 均未能完整回环。独立解码词面审核发现 008 仍有两处 R1，011 未见对应重复。'
        '008 的结果说明无严格匹配仍可能有词面重复，无法单凭它判定早期 B 是否漏报。两图保留原冻结身份与数据，当前仅一张合格的终点文本阴性图。','',
        table(['图','检测 F','K','触发轮配额','Veto 后可选位置','原生余段累计写入','B2/B3 余段累计写入','B2/B3 配额','GPU 验收'],[
             (r['case'][-3:],r['trigger_forward'],r['k'],r['ordinary_trigger_quota'],r['eligible_after_veto'],r['total_native_slots'],
              r['expected_remask_slots'],r['remask_quota'],r['gpu_gate']) for r in validation]),'',
        'F15 在模型真实预测完成后、自然提交前检查触发。B1 阻止 pending 在该轮提交。B2 撤销三个已提交组件并保留该轮其余正常选择。'
        'B3 同样撤销，并暂时阻止 pending，配额由其余原有 MASK 补足。三个新 MASK 在 F16 才有合法的预测，期间无补算。'
        '从 F16 起两条撤销臂采用相同的剩余配额与原置信度提交规则。目标 EOS 位置不参与干预。'
        '本轮未扩展可选的普通 Span 臂，因而无法单独估计额外 3 个自然写入的作用。','',
        '## E14-B · 局部重复与全文质量','',
        table(['图','臂','状态','撤销数','累计自然写入','额外自然写入','目标首次 F','目标存在步数','终点仍有目标','R1 词覆盖','R2 词覆盖','整句对',
             '逻辑 NFE','实际 Forward','质量'],method_rows),'',
        '逐位轨迹以 F15 时已存在的 ID 和当轮归档 Top-1 为旧 ID。已经提交的位置不进入 MASK 概率统计。'
        '前缀预测、自然提交后和撤销后分别核对目标周期。附加写入仅指本臂置信排序落在原生配额之后的名额。'
        '没有同 K 普通对照，因此 B1/B3 的差异不能拆分成撤销效果和额外写入预算的效果。','',
        *statement,
        ('当前轮次实际语言模型 Forward '+str(actual['actual_forward'])+'，GPU 峰值 '+str(int(actual['peak_reserved_mib']))+
         ' MiB（reserved）。分支秒数及首帧共享口径在结果 CSV，真实与归档前缀均已分列。' if actual else
         '尚无实际 Forward 或新生成结果。上传和 CPU 验收不计入实验完成。'),
        '',
        '质量对照使用同一原图以及无修订的原生全文。A 为旧模式或靶区完全恢复，B 为字面变化而语义冗余仍在，'
        'C 为重复减少但事实或句法损伤。D/E 分别是质量保持型部分改善和完整修复。这里只要保留事实、保持语言质量并减少冗余即可认定 D/E。',
        '',
        '## 统一判断','',
        table(['问题','判断','依据'],[
            ('Q1 · 早期可撤销状态','SUPPORTED（归档个案）','015 的局部周期在 F15 之前未完成，存在 K=3 合法已提交组件。'),
            ('Q2 · 在线可识别','INCONCLUSIVE','当轮可观察触发存在，但仅 2/24 图满足同一严格 B 规则，普通机会覆盖和阴性分母有限。'),
            ('Q3 · Early-span 对比 Veto-only',q3,'015 的 B2 恢复目标，B1 阻止目标形成。' if reviewed else '等待实测。'),
            ('Q4 · 额外延迟的保质收益',q4,'B3 相比 B2 有指定周期预防收益，未见保质改善。' if reviewed else 'B2 和 B3 同 K、配额相同。'),
            ('Q5 · 同 NFE 的保质改善',q5,f'D/E 臂 {len(success)}。' if reviewed else '等待真实 GPU 输出和图像审阅。'),
            ('Q6 · 支持继续方法开发',q6,'须有保质改善且超过 Veto-only，单个开发案例不用于泛化。')]),'',
        ('按停止规则，015 未获得 D/E，结束此次预防性 Remasking 验证。E15 未启动。' if reviewed and not success else
         '先按冻结计划完成可行臂，再按原停止门槛判断。'),'',
        '[逐轮局部重复](e14_local_repetition_timeline.csv) · [普通词机会](e14_commitment_opportunities.csv) · '
        '[冻结状态](e14_early_risk_states.jsonl) · [配额验收](e14_quota_validation.csv) · [四臂结果](e14_preventive_remasking_results.csv) · '
        '[原图质量](e14_quality_review.html) · [逐轮提交与周期](e14_branch_commit_trace.csv) · '
        '[逐位预测和旧 ID 概率](e14_target_prediction_trace.csv) · [运行清单](e14_manifest.json)',''
    ]
    (HERE/'e14_report.md').write_text('\n'.join(text))
    for d,f in SOURCES.items():
        assert sha(BASE/d/f)==p['source_manifests'][d]
    extras=('all_risk_events.json','quality_notes.json','e14_branch_commit_trace.csv','e14_target_prediction_trace.csv',
            'e14_gpu_evidence.tar.gz','e14_gpu_evidence_sha256.txt','trace_logging_receipt.json','scope_analysis.md')
    evidence=HERE/'evidence'
    write('e14_manifest.json',dict(experiment='E14',date_local='2026-11-29',
        status='complete_fixed_scope' if complete else 'ongoing',archive='complete',gpu_stage=phase,
        plan_sha256=sha(HERE/'plan.json'),source_manifests=p['source_manifests'],
        images=p['archive']['native_scope'],state_observations=len(traces),mechanism_positives=len(positive),
        independently_checked_text_negative=sum(z['status']=='ARCHIVED_NEGATIVE_NO_TRIGGER' for z in negatives),
        archive_full_forecast_cases=p['archive']['archived_full_top1'],actual_forwards=actual['actual_forward'] if actual else None,
        quality_supported=len(success) if reviewed else None,prior_params_locked=True,launcher=launch,actual=actual,
        deliverable_sha256={name:sha(HERE/name) for name in FILES},
        supplement_sha256={n:sha(HERE/n) for n in extras if (HERE/n).is_file()},
        evidence_sha256={str(f.relative_to(evidence)):sha(f) for f in sorted(evidence.rglob('*')) if f.is_file()}))
if __name__=='__main__':
    main()
