"""Write the E10 Chinese report and bind the exact audited evidence."""
from collections import Counter
import csv
from statistics import mean

from prepare_e10 import BASE, HERE, read, save, sha

LABEL={'full_phrase':'短语','full_sentence':'整句'}
ARMS={'C0':'Full-span','C1':'Full-span + Hold','C2':'Old + Hold','C3':'Native + Hold','C4':'Oracle + Hold','C5':'Ordinary + Hold',
      'partial_span':'Partial-span','full_span':'Full-span','full_span_hold_1':'Full-span + Hold'}
HISTORY={'E9R':'E9-R/e9r_manifest.json','E8':'E8/e8_manifest.json','E9':'E9/e9_manifest.json'}


def table(head,rows):
    return '\n'.join(['| '+' | '.join(head)+' |','| '+' | '.join(['---']*len(head))+' |']+
                     ['| '+' | '.join(str(x).replace('|',r'\|') for x in r)+' |' for r in rows])


def val(x,n=3):
    return '—' if x is None else f'{x:.{n}f}'


def pct(x):
    return '—' if x is None else f'{100*x:.3f}%'


def flag(x):
    return {True:'是',False:'否',None:'未定'}[x]


def repeats(r):
    return '/'.join('✓' if r[k] else '–' for k in ('content_r1','content_r2','content_sentence_r3'))


def run_cost():
    launch=read(HERE/'evidence/launcher_state.json')
    complete=read(HERE/'evidence/run/complete.json')
    assert launch['stage']=='complete' and launch['returncode']==0 and launch['resource_abort'] is None
    calls,shares=Counter(),Counter()
    for x in complete['cases'].values():
        calls.update(x['calls'])
        shares.update(x['shares'])
    assert sum(calls.values())==complete['actual_calls']
    return launch,complete,calls,shares


def make():
    plan=read(HERE/'plan.json')
    states=read(HERE/'e10_anchor_state_validation.json')
    assert len(states['B'])==3 and all(s['status']=='MEASURED' for s in states['B'])
    assert len(states['D'])==4 and all(s['status']=='PASS' for s in states['D'])
    with (HERE/'e10_topk_revision_analysis.csv').open() as f:
        a=list(csv.DictReader(f))
    x=read(HERE/'e10_audit_tables.json')
    b,c,d=(x[k] for k in ('B','C','D'))
    assert tuple(map(len,(b,c,d)))==(15,18,12)
    assert all(r['masks']==0 and r['classification']=='NOT_SUPPORTED' for r in c+d)
    assert sum(r['status']=='REUSED_EXACT_E9R' for r in c)==5
    af=[]
    for case,stage in dict.fromkeys((r['case'],r['stage']) for r in a):
        rows=[r for r in a if (r['case'],r['stage'])==(case,stage)]
        f0=min(int(r['forward']) for r in rows)
        rows=[r for r in rows if int(r['forward'])==f0]
        p=[r for r in rows if r['rank']=='1']
        hist=Counter(r['category'] for r in rows)
        af.append((case[-3:],LABEL[stage],f0,len(p),pct(mean(float(r['old_probability']) for r in p)),
                   sum(r['old_rank']=='1' for r in p),val(mean(float(r['top1_margin']) for r in p)),
                   val(mean(float(r['entropy']) for r in p)),
                   '/'.join(str(hist[k]) for k in ('A','B','C','UNKNOWN')),
                   ', '.join(dict.fromkeys(r['token'].strip() for r in rows if r['category']=='C'))))
    bt=[(r['case'][-3:],LABEL[r['stage']],r['arm'],r['anchor'] or 'MASK',r.get('b0_rank') or '—',
         pct(r.get('b0_original_probability')),pct(r['mean_old_probability']),f"{r['old_is_top1']}/{r['n']}",
         f"{r['flips_vs_B1']}/{r['flips_vs_B4']}",f"{val(r['js_median_vs_B1'])}/{val(r['js_median_vs_B4'])}",
         r['predicted_target'].strip()) for r in b]
    ct=[(r['case'][-3:],LABEL[r['stage']],f"{r['branch']} {ARMS[r['branch']]}",r['logical_nfe'],
         f"{r['restored']}/{r['K']}",r['non_anchor_inside_edited_span'],flag(r['target_repeat_removed']),
         repeats(r),r['sentence_pairs'],flag(r.get('new_r3')),r['review_status'],
         '归档' if r['status'].startswith('REUSED') else val(r['seconds'],2)) for r in c]
    dt=[(r['case'][-3:],r['start_forward']-1,ARMS[r['branch']],r['K'],pct(r['initial_span_mean_old_probability']),
         f"{r['restored']}/{r['K']}",flag(r['target_repeat_removed']),repeats(r),r['sentence_pairs'],
         flag(r.get('new_r3')),r['review_status'],val(r['seconds'],2)) for r in d]
    launch,complete,calls,shares=run_cost()
    assert sum(r['new_forward'] for r in c)==calls['C_native_budget']
    assert sum(r['new_forward'] for r in d)==calls['D_native_budget']
    assert sum(r['exact_state_logit_reuse'] for r in c)==shares['C_native_budget']
    assert sum(r['exact_state_logit_reuse'] for r in d)==shares['D_native_budget']
    assert sum(r['remaining'] for r in plan['D'])==calls['D_native_gate']
    lines=['# E10 · Visual-grounded Internal Anchor 与整段 Remasking','',
           '**固定位置的视觉词能改变其他 MASK 的预测，三条 Oracle 续推均未得到质量保持型修复。** 022 确实改写了锚点周围文本，但出现事实丢失或新错误。007 的即时变化明显，靶段最终只替换了强制词。四张独立图出现了全恢复和低恢复两种情形。','',
           '## E10-A · 已有 Top-5 候选','',
           table(['图','范围','首个去噪 F','位置数','均值旧 ID 概率','旧 ID Top-1 数','平均 Top-1/2 logit 差','平均熵（nat）','A/B/C/UNKNOWN 候选数','C 类举例'],af),'',
           '表内是每个状态的第一帧。完整 CSV 含 535 个候选行、107 个位置×步观测。C 表示可能支撑不同的局部视觉命题。天空等词可能已在描述别处出现，逐词候选不能证明新颖性或完整命题。','',
           '022 的 sky、dark、glow 是夜景相关备选。007 F18 虽有 street、road，首帧仍有 6/7 个位置以旧 ID 为 Top-1。007 完成生成后 K13 的诊断更尖锐，13/13 个位置旧 ID 排名第一，bus 仅在一个位置进入 Top-5。这条 F33 来自 E9-R 生成后额外 4 Forward 的修订（总 NFE 36），只纳入 A。','',
           '## E10-B · 同位置单词反事实','',
           table(['图','范围','臂','词','B0 排名','B0 概率','其余 MASK 平均旧 ID 概率','旧 ID Top-1','翻转数 vs Old/普通','JS 中位数 vs Old/普通（nat）','暂态靶段'],bt),'',
           '022 锚点为生成区零起算位置 91，007 为位置 40。B1/B2/B3/B4 统一为一个 Token，其他输入与视觉几何固定。B0 多一个 MASK。所有靶位置的 B0 Top-5 IDs 与 E9-R 归档一致，旧 ID 概率最大误差为零。统计排除锚点自身，暂态靶段由各位置 Top-1 拼接。','',
           'Oracle 相对 Old 分别翻转 6/7、7/16、3/6 个非锚点 Top-1，相对普通 Anchor 分别是 6/7、9/16、3/6。与 Old 的中位 JS 三态均高于 Native 与普通对照。但 022 整句中，Native 相对 Old 的翻转更多（10/16 对 7/16）。022 短语两者同为 6/7。Oracle 的强变化也伴随 windows windows windows 之类的暂态组合。','',
           'Oracle 的原生排名分别为 309、285、107，概率远低于匹配的普通词。语法槽位和词数相同，词频、概率、词义和词形仍有差异。“分布变化更大”仅支持固定输入的反事实效应，无法单独归因于视觉新颖性。','',
           '## E10-C · 固定原生预算续推','',
           table(['图','范围','分支','逻辑 NFE','旧 ID 恢复','靶内非 Anchor 改动','目标句签名消失','R1/R2/整句 R3','整句对','新增整句','图文核查','续推秒'],ct),'',
           '有 Anchor 的分支共享相同配额与 Hold。强制词占首轮一个真实提交名额，其余靶 Token 首轮维持 MASK，下一轮才允许提交。C0 与两个短语 C1 复用等价 E9-R 轨迹。C0/C1 的靶内改动统计全部撤销位置。所有分支 32 次逻辑生成 Forward、有效长度 127、EOS=127、无残留 MASK。目标句签名与全文整句指标分开统计。','',
           '- **022 短语 Oracle。** 靶段改动了 5 个非锚点 ID，模型写出拱窗与灯光相关内容。原图上方可区分三处发光拱形开口，输出却写成 two arches，并删除原生砌体信息。尖顶、钟面仍在。无 Anchor 对照也消除了原整句签名。',
           '- **022 整句 Oracle。** 13 个非锚点 ID 改变，却写出 windows on the clock face and the arches，把窗洞放在钟面上。保留尖顶与钟面，树木仍被近义复述。其余五条分支也消除了原整句签名。',
           '- **007 短语 Oracle。** 图中确有自行车道，输出的 left side of the lane 却没有可识别的主语。靶段中除 lane 外的 6 个旧 ID 全部恢复，全文仍有一对正式整句重复和多个左右位置模板。','',
           'C 的 18 条分支共 17 种最终输出，质量保持型修复 **0/18**，其中 Oracle **0/3**。由助手逐条对照真实图片、原生全文和候选，记录可见事实、无法核实内容、语法与语义复述。正式 R3 为零仍可存在近义重复。表中“未定”表示缺少可靠的坐标对齐，无法确认某个事件是否为新增。','',
           '## E10-D · 四张独立图的跨度对照','',
           table(['图','冻结于 F','分支','K','首帧均值旧 ID 概率','旧 ID 恢复','目标句签名消失','R1/R2/整句 R3','整句对','新增整句','图文核查','续推秒'],dt),'',
           '固定图来自 E8 L256/B256/S64 整句阳性池，排除 022 和 007，先筛可回环、可恢复真实状态的图，再按剩余预算选前四。撤销当时较晚完整提交的副本；Partial-span 预选最靠右的最长合法 2–4 Token 词片段。四图的原生续推分别验收 37、33、25、9 步，逐步提交位置、Token ID、最终 ID 均一致。12 条分支均为逻辑 NFE 64、EOS=255、无残留 MASK。','',
           'Partial-span 在四图均为 4/4 恢复。Full-span 与 Hold 在 066 均恢复 24/24；059 由 4/11 降到 0/11，055 两者均 4/19，069 由 19/23 降到 9/23。059 和 055 的正式重复签名消失后，仍有事实复述或新错误。066/069 的目标签名仍在。四图只能支持存在恢复分化；由 K 不同的 Partial 与 Full 也无法区分数量和跨度结构的作用。独立图 Anchor 扩展 **NOT_RUN**。','',
           '## 执行与证据边界','',
           f"2026-11-28 在 server22986 的 1 号 A800-SXM4-40GB 执行。原权重、原图、原 Prompt，FP16、SDPA、温度 0。实际语言模型 Forward {complete['actual_calls']} 次，PyTorch 峰值 reserved {complete['peak_reserved_mib']:.0f} MiB。", '',
           table(['类别','本次实际 Forward','同固定状态 logits 复用'],[
              ('B 单帧诊断',calls['B_diagnostic'],shares['B_diagnostic']),
              ('C 原生预算续推',calls['C_native_budget'],shares['C_native_budget']),
              ('D 原生状态验收',calls['D_native_gate'],shares['D_native_gate']),
              ('D 原生预算续推',calls['D_native_budget'],shares['D_native_budget'])]),'',
           '同一图像及同一输入状态的 logits 复用仍计入各分支的逻辑预算。诊断、原生续推验收和实际分支调用分列。续推秒为本机墙钟，归档分支没有本机时长。Oracle 来自预先看图后冻结，属于外加强制输入。','',
           '## 统一判断','',
           table(['问题','判断','依据'],[
               ('Q1 · 完整 Remask 后是否有合理新候选','SUPPORTED','sky/glow、street/road 等有可解释的视觉指向。证据限于候选词。'),
               ('Q2 · 同位视觉词能否影响其他 MASK','SUPPORTED','三个固定状态均有非锚点 Top-1 与分布变化。'),
               ('Q3 · 是否超过 Old 和普通 Anchor','SUPPORTED','在三个固定状态的分布差异上成立，普通词未严格匹配原生概率，不能归因于语义本身。'),
               ('Q4 · Oracle 是否得到保质修复','NOT_SUPPORTED','0/3。022 出现事实错误或丢失，007 最终靶段只换强制词，全文仍重复。'),
               ('Q5 · 原生 Top-5 能否替代 Oracle','INCONCLUSIVE','冻结的 Native 候选可以扰动预测，三条续推均未保质。'),
               ('Q6 · 独立图是否复现两种恢复','SUPPORTED','059/055 低恢复、066 全恢复、069 居中，限四张固定图。'),
               ('Q7 · 是否具备开发自动锚点选择的证据','NOT_SUPPORTED','存在分布扰动，当前未观察到保质的新视觉命题。')]),'',
           '下一步先用已有轨迹检查未撤销的重复副本和区段外语言上下文，分别跟踪旧模板恢复、局部改词、全文复述和可核实的新增事实，再判断是否值得做约束更严的对照。','',
           '[逐候选](e10_topk_revision_analysis.csv) · [冻结候选](e10_anchor_frozen_candidates.csv) · [状态验收](e10_anchor_state_validation.json) · [同位置反事实](e10_same_position_counterfactual.csv) · [非锚点逐位置](e10_non_anchor_prediction_effects.csv) · [固定预算续推](e10_guided_remasking_results.csv) · [独立样本](e10_independent_span_controls.csv) · [图文审阅](e10_visual_fact_review.html) · [运行清单](e10_manifest.json)','']
    (HERE/'e10_report.md').write_text('\n'.join(lines))
    for k,p in HISTORY.items():
        assert sha(BASE/p)==plan['preserved_sha256'][k]
    names=['e10_topk_revision_analysis.csv','e10_anchor_frozen_candidates.csv','e10_anchor_state_validation.json',
           'e10_same_position_counterfactual.csv','e10_non_anchor_prediction_effects.csv','e10_guided_remasking_results.csv',
           'e10_independent_span_controls.csv','e10_visual_fact_review.html','e10_report.md']
    save('e10_manifest.json',dict(date_local='2026-11-28',experiment='E10',status='complete_fixed_scope',
         plan_sha256=sha(HERE/'plan.json'),historical_sha256=plan['preserved_sha256'],seed=plan['seed'],temperature=0,
         source_lock=plan['source_lock'],model_revisions={'LLaDA-V':'a10ba1790083e10e07cfcab6e7be93e1823f5792',
           'SigLIP2':'e8e487298228002f3d8a82e0cd5c8ea9c567f57f'},tokenizer_sha256=plan['tokenizer_sha256'],
         weight_receipt_sha256=sha(HERE/'evidence/weight_verification.json'),
         environment={k:plan['environment'][k] for k in ('python','torch','transformers','cuda','hidden_dtype')},
         runtime=dict(server='server22986',gpu_name='NVIDIA A800-SXM4-40GB',launch=launch,peak_reserved_MiB=complete['peak_reserved_mib']),
         inputs=[{k:s[k] for k in ('case','image','image_sha256','prompt')} for s in plan['original_cases']+plan['D']],
         scope=dict(archived_candidate_rows=len(a),B_states=3,B_arms=len(b),C_arms=len(c),C_exact_hist_reuse=5,
                    D_independent_images=4,D_arms=len(d),independent_anchor='NOT_RUN',E9R_extra_revision_recomputed=False,
                    effective_repairs=sum(r['classification']=='SUPPORTED' for r in c+d)),
         actual_calls=calls,state_logit_reuse=shares,per_image_cost=complete['cases'],
         deliverable_sha256={n:sha(HERE/n) for n in names},
         supplementary_sha256={n:sha(HERE/n) for n in ('evidence_sha256.txt','gpu_evidence.tar.gz','e10_review_notes.json',
                                  'e10_audit_tables.json','independent_eligibility.json','plan.json','seal.json')}))


if __name__=='__main__':
    make()
