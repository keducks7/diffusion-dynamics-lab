"""Publish and verify the E7 report and artifact manifest."""
from prepare import HERE, BASE, read, sha, save
from deliver import md

NAMES={'A_native':'Native','B_structured_t2m':'结构 T2M','C_normal_t2m':'同 K 普通 T2M','D_target_t2m':'归档 K1'}

def report():
    a=read(HERE/'detector_audit.json')
    b=read(HERE/'pilot_audit.json')
    plan=read(HERE/'plan.json')
    rows=a['summaries']
    results=b['outcomes']
    new=[x for x in results if x['arm']=='B_structured_t2m']
    assert len(new)==2 and all(x['effective_repair']=='NO_EFFECTIVE_REPAIR' for x in new)
    assert sum(x['remasked_ids_restored'] for x in new)==7
    assert all(x['logical_generation_nfe']==32 and x['remaining_mask']==0 and x['eos']==127 for x in results)
    assert sum(x['gpu_forwards'] for x in b['execution'].values())==71
    page="""# E7 · 提前重复检测与结构化 Remasking

**Soft 检测抓到过提前出现的重复片段，但两张固定图的结构化 T2M 都未消除目标整句。** 两组同 K 普通干预也未修复。结构组撤销的 7 个 Token 全部在下一轮预测并提交原 ID。按停止规则，结束本轮结构化 Pilot。

配置为 LLaDA-V、COCO100、Vanilla L128/B128/S32、温度 0、种子 0。E7-A 复用归档。E7-B 在 A800-80G 的 2、4 号卡各跑一图，共 71 次实际新 Forward，含原生续推验收。E7-C 为设计。E6-B 和 E5-D2 的 `NOT_RUN` 均保留。

## E7-A · 固定七图在线检测回放

旧 D0、D1、D1_high 0.70、D2 与真实写入状态分别记录，七图重现 E6 的全部 1,597 条相关 R3 事件。严格表也保留短周期事件和 D2 当前可见事件。首次告警统计只算该步相对 D0 新出现、且含原 MASK 的 D1／D2 事件。

Soft 冻结为 4–8 个词、至少两个内容词、两副本不重叠。沿用 casefold 与功能词表，标点和换行分段。输入是当步已提交 ID、当步 Top-1 和概率、当步真实提交计划。以完全提交词为锚，至少一处仍为 MASK 的位置参与。整体回环失败时，使用最长 16 Token 的局部窗口，只保留两端边界和局部 ID 回环都可验证的词组。全段可解析、局部可解析和无法解析的证据均留档。低于 0.50、0.50–0.70、至少 0.70 三档用于报告。持续要求同词序列及相同两组坐标连续两轮命中。

"""
    page+=md(('图','整句阳性','D0','D1','D1_high','D2','Soft','持续 Soft','首次实际部分重复','首个完整整句','Soft 独立告警／终点对应'),
        [(s['case'],s['sentence_positive'],s['first_d0'],s['first_d1'],s['first_d1_high'],s['first_d2'],s['first_soft'],
          s['first_persistent'],s['first_actual_any_partial'],s['first_actual_sentence'],
          f"{s['soft_unique_events']} / {s['soft_endpoint_matches']}") for s in rows])
    page+="""
上表给出各请求任意符合定义的事件。下表只对照 Pilot 固定整句。将预测短语与终点整句词序及坐标对应仅用于离线判定，未参与告警生成。

"""
    page+=md(('固定整句','严格 D1','Soft 首次对应','持续 Soft 首次对应','D2 首次部分','实际完整整句'),
        [(s['case'],s['first_fixed_d1'],s['first_soft_fixed_target'],s['first_persistent_fixed_target'],
          s['first_fixed_d2'],s['first_fixed_full']) for s in rows if s['sentence_positive']])
    page+="\n"+md(('图','D1 整段回环失败／分母','失败段有局部证据','Soft 完全不可解析段','Soft 有边界证明的预测位置／分母','持续告警／终点对应'),
        [(s['case'],f"{s['strict_d1_rejected_runs']} / {s['strict_d1_runs']}",s['soft_partial_runs'],
          s['soft_fully_unparseable_runs'],f"{s['soft_supported_provisional_positions']} / {s['provisional_lexical_positions']}",
          f"{s['soft_persistent_unique']} / {s['soft_persistent_endpoint_matches']}") for s in rows])
    page+="""
**在线可用的观察。** 007 在 F6/F7 连续出现 `side of the image`，坐标 [15–18] 和 [122–125]。F7 已满足持续条件，比 F8 的首个实际部分重复早一步。该状态以当步证据单独冻结。它对应另一个部分短语事件，未进入 F17/F24 固定 GPU Pilot。对于 F17 目标整句，F15 的四词风险和 F16 的七词风险分别早两轮和一轮，最低候选概率约 0.277 和 0.454。两轮事件词序和范围不同，按冻结规则直到 F17 才出现持续风险。022 的对应告警在 F24，同步于 D2。现有证据支持在形成期间提前识别局部片段，尚未建立固定整句的可靠提前判定。

**覆盖与误报。** 195/224 个 D1 整段未通过严格回环，每段均挽回了至少一个有边界证明的局部词。Soft 验证了 10,845/14,777 个暂态词法位置（73.39%），其余位置仍未核实。在选定面板上，阳性请求触发 2/2，阴性请求触发 0/5。按未来正式整句这个终点评分，112 个坐标去重事件中只有 18 个对应，94/112 未对应（83.93%）。持续事件中 8/73 对应，65/73 未对应（89.04%）。按另一口径，40/112 个告警短语的精确词与坐标后来可在已提交视图中正式读出。F6/F7 就属于真实局部事件但不对应终点整句。未对应比例是告警中的比例，后台所有可能短语没有可用的真阴性分母。五个固定阴性与两张阳性无法估计泛化误报，引入更多请求前不将该检测器用作自动撤销门槛。

## E7-B · F24/F17 固定结构 T2M

"""
    sel=[]
    for s in plan['states']:
        d=s['e7']; q=d['structured']; c=d['normal']
        sel.append((s['case'],s['forward'],d['reference'],d['forming'],d['committed_copy_words_before'],
                    d['prior_committed'],d['planned'],q['positions'],' '.join(q['words']),c['positions'],
                    ' '.join(c['words']),c['mode'],f"{c['mean_age_gap']:.2f}",c['center_gap'],d['quota']))
    page+=md(('图','F','参考副本','形成副本','旧完整词数／每副本7词','旧提交位置','本步拟提交','撤销坐标','重复跨度','普通坐标','普通跨度','对照类型','提交年龄差','中心距离','续推配额'),sel)
    page+="""
022 在 D2 前已经提交形成副本的 5/8 个 Token，007 为 6/7，均记录了 7 个词中的旧完整词数。D2 事件本身在本步写入后已无 MASK，022 和 007 在事件边界外分别还有 32 和 60 个原生 MASK。选位只接触当步最长的新 D2 事件及其提交状态。撤销集合只包含当步之前已经提交的完整连续词。两个同 K 对照均为连续、合法普通跨度，功能词占比与各自结构组相同。普通对照提交年龄更大，007 的中心还相距 13 个 Token。这个差异和两张图的样本量限制了位置特异性的推断。

每图复算一次触发 Forward 并把原生余程与归档逐步对齐。两张图的原生提交坐标、ID、状态链、终点全部精确一致。022 的提交概率最大差为 0，007 为 0.00398。两干预分支共用触发 Forward，从同一个写入后状态同时将冻结跨度置为 MASK。比原生分别多 3 或 4 个待提交 MASK，原生分配器把新增提交分到最早的 3 或 4 个后续步。全部分支保持逻辑 32 Forward，EOS 始终位于 127，终点剩余 MASK 为 0。此次无额外 Support 探针。GPU2 执行 25 次，GPU4 执行 46 次。逻辑每臂与实际 GPU Forward 的差来自复用原生前缀及分支共用触发步，归档 K1 未重算。显存峰值和同负载耗时保存在清单，跨卡共享负载会影响耗时。

"""
    page+=md(('图','分支','K','原 ID 复原','目标首次可见','目标消除','全文内容 R1/R2/R3','正式整句对','新增整句对','迁移','变化 Token','逻辑 NFE','新算 Forward','剩余续推秒','判定'),
        [(r['case'],NAMES[r['arm']],r['k'],f"{r['remasked_ids_restored']}/{r['k']}" if r['k'] else '—',
          r['target_full_forward'],r['target_r3_eliminated'],'/'.join(str(int(r[key])) for key in ('global_r1','global_r2','global_r3')),
          r['formal_r3_pairs'],r['new_formal_r3_pairs'],r['relocated'],len(r['changes']),r['logical_generation_nfe'],
          r['new_gpu_forwards'],round(r['continuation_wall_seconds'],3) if r['continuation_wall_seconds'] is not None else '归档',
          '原生参考' if r['arm']=='A_native' else ('未修复' if r['effective_repair']=='NO_EFFECTIVE_REPAIR' else r['effective_repair']))
          for r in results])
    page+="""
**022。** 结构组 F25 的原 ID 概率约为 0.9996、0.9993、0.8614，三处当轮全部提交原 ID。目标区暂时有两个共同仍为 MASK 的位置预测改变，目标整句仅从 F27 推迟到 F28。结构组与同 K 普通组最终完全同文，均在目标句之外改变 12 个 Token。对图审阅可见钟面及树木仍被保留，塔身材料与开口信息被泛化删除。新出现 `giving it a stands out against the the sky`，同时有句法退化及新增相邻词重复。

**007。** 结构组在 F18 一次性提交四个原 ID，首轮原 ID 概率约 0.9351、0.9649、0.9715、0.8851。结构组最终与原生完全同 ID，目标在 F32 可见，全文五对正式重复均保留。普通组改了四个 Token，目标仍在，正式整句对总数仍是五，但有四对属于新词序或新位置组合。关键变化是 `left` 改为 `right` 后重新组成重复句，相关主语仍是 `A.`，不能给方向改写授予事实改善。全文仍含原生未覆盖的道路与建筑细节。图文审阅为助手对原图与最终描述的定性配对。

**机制边界。** 两案支持“这一选定已提交跨度在当前上下文中容易被下一轮写回”。冻结的参考副本仍可见，局部语法、本步位置分布、普通跨度调度与前置补偿配额均可能影响预测。尤其 022 的两种干预收敛到同一输出，无法把上下文变化归因于重复跨度特有作用，也无法用本轮区分吸引子、局部可预测性与正常提交竞争。

## E7-C · 自然长度对照设计

| 对照 | 固定与变化 | 输出和有效性 |
| --- | --- | --- |
| 自然生成长度 | 同一固定图组、图像 Prompt、模型、温度与方法。以 L=64/128/256/512 为预先指定长度，B=L 维持完整输出块。主比较保持 Steps/L 固定，独立敏感性比较保持最大 Steps 固定 | 保存 EOS 的候选概率、写入轮次和位置，保存实际 NFE、实际长度及末句闭合。自然 EOS 单独审计 |
| 机械截断 | 只对已经保存的较长输出生成短前缀，按对照有效词数切齐。不把它作为自然模型输出 | 标注纯删除的重复、末句截断和可见事实损失。与自然短输出及长度匹配段分别比较 |
| 配对重复与质量 | 同图配对，分别比较全输出、等长可观察前缀和完整句对。重复出现位置按生成距离及 EOS 距离记录 | 报告内容 R1/R2/R3、每百内容词重复数、可评估完整句分母、图像事实覆盖和新增错误。包含全部图，另列因为输出太短而无法定义指标的分母 |

本轮未启动长度运行。该设计能区分短文本减少重复机会与同等生成长度下重复率改变。E6 的 L128 归档显示 EOS 在首轮固定出现于生成末位，跨 L 对照须重新核查这一行为。

## 综合判断

| 问题 | 判断 |
| --- | --- |
| Q1 · 能否提前识别 | 局部结构 **SUPPORTED**。007 的持续局部告警早于该部分的实际写入。固定整句的可靠提前触发 **INCONCLUSIVE** |
| Q2 · 覆盖与误报 | 局部解析提高，五张选定阴性无请求级告警。对终点整句的事件未对应比例仍高 |
| Q3 · 单点遗漏什么 | 在 D2 前，两案形成副本已有 5、6 个完整词提交。单点只触及原风险位，未改写大部分已在上下文中的相同词 |
| Q4 · 结构 T2M 是否修复 | **NOT_SUPPORTED**。0/2 目标修复，0/2 全文 R3 消除，7/7 被撤 Token 原 ID 恢复 |
| Q5 · 是否优于同 K 普通干预 | **NOT_SUPPORTED**。两者有效修复均为 0/2。007 普通分支产生新整句重复，也存在年龄和位置不平衡 |
| Q6 · 研究方向 | 按停止规则结束当前结构化 T2M Pilot。归档支持把下一个问题放在重复的上游形成，预先分离生成长度、视觉覆盖与局部短语预测 |

[逐步覆盖](e7_detector_coverage.csv) · [Strict 事件](e7_strict_events.csv) · [Soft 候选和拒绝记录](e7_soft_risk_events.csv) · [请求汇总](e7_online_warning_summary.csv) · [阴性对照](e7_negative_controls.csv) · [独立提前状态](early_Vanilla_S32_007.json) · [跨度候选](e7_span_candidates.csv) · [配对审计](e7_span_match_audit.csv) · [逐步干预](e7_interventions.jsonl) · [结果对比](e7_repair_comparison.csv) · [图文审阅](e7_quality_review.html) · [清单](e7_manifest.json)
"""
    (HERE/'e7_report.md').write_text(page)

def manifest():
    a=read(HERE/'detector_audit.json')
    b=read(HERE/'pilot_audit.json')
    p=read(HERE/'plan.json')
    assert sha(BASE/'E6/e6_manifest.json')==p['e6_manifest_sha256']
    assert sha(BASE/'E5-F/e5f_manifest.json')==p['e5f_manifest_sha256']
    assert read(BASE/'E6/e6_structured_gate.json')['status']=='NOT_RUN'
    assert sha(BASE/'E5-D/e5d_repair_gate.json')==p['e5d2_sha256']
    files=[x for x in sorted(HERE.glob('e7_*')) if x.name!='e7_manifest.json']
    evidence={}
    for line in (HERE/'gpu_sha256.txt').read_text().splitlines():
        digest,name=line.split()
        assert sha(HERE/name)==digest
        evidence[name]=digest
    save('e7_manifest.json',dict(
        protocol_sha256=sha(HERE/'protocol.json'),plan_sha256=sha(HERE/'plan.json'),
        configuration=dict(model='LLaDA-V',method='Vanilla',vision='SigLIP2',images='COCO100',L=128,B=128,steps=32,seed=0,temperature=0,
            model_revision='a10ba1790083e10e07cfcab6e7be93e1823f5792',vision_revision='e8e487298228002f3d8a82e0cd5c8ea9c567f57f'),
        source_hashes={key:p[key] for key in ('e6_manifest_sha256','e6_plan_sha256','e5f_manifest_sha256','e5d2_sha256','tokenizer_sha256','source_lock')},
        source_forecasts={s:row['forecast_sha256'] for s,row in read(BASE/'E6/plan.json')['catalog'].items() if row['forecast_path']},
        historical_e6b='NOT_RUN_unchanged',historical_e5d2='NOT_RUN_unchanged',
        e7a=dict(cases=a['cases'],frames=a['frames'],soft_candidate_rows=a['soft_candidate_rows'],strict_reproduced_r3=a['strict_reproduced_r3']),
        e7b=dict(execution=b['execution'],new_actual_gpu_forwards=71,new_diagnostic_forwards=0,
                 scoped_cases=2,structured_effective_repairs=0,same_k_effective_repairs=0,stop_rule='triggered'),
        e7c='DESIGN_ONLY',quality='assistant image-paired qualitative assessment',
        deliverable_sha256={x.name:sha(x) for x in files},
        supplementary_sha256={name:sha(HERE/name) for name in ['early_Vanilla_S32_007.json','protocol.json','plan.json',
           'quality_notes.json','detector_audit.json','pilot_audit.json','gpu_sha256.txt','deployment.tar.gz','gpu_evidence.tar.gz',
           'soft.py','prepare.py','detector.py','worker.py','analyze_pilot.py','report.py']},
        gpu_evidence_sha256=evidence))
if __name__=='__main__':
    report()
    manifest()
