"""Publish the archive-only E9 closeout after the user's priority change."""
import base64,csv,html,json
from collections import Counter
from statistics import mean,median
from freeze_e9 import HERE, BASE, IMAGE_DIR, read,save,sha
from deliver import md

def render(plan, archived):
    facts=read(BASE/'E8/review_stats.json')['rows']
    q={(x['case'],x['config']):x for x in facts}
    page=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>E9 原生配对审阅</title>',
          '<style>body{font:16px system-ui;max-width:1050px;margin:2rem auto}img{max-width:min(640px,100%)}pre{white-space:pre-wrap}</style>',
          '<h1>E9 四个冻结案例</h1><p>图像、事实锚点和原生描述均复用 E8。新 B 输出存于逐分支结果，人工图文复审暂停。</p>']
    from analyze_length import TK
    for x in plan['selected']:
        if x['case_study'] is None:continue
        case=x['case']
        source=IMAGE_DIR/x['image']
        assert sha(source)==x['image_sha256']
        data=base64.b64encode(source.read_bytes()).decode()
        page.append(f'<h2>{case} · {x["case_study"]}</h2><img src="data:image/jpeg;base64,{data}" alt="{x["image"]}">')
        for S in (32,64):
            b=archived[case][str(S)]
            y=q[case,f'L256_S{S}']
            page.append(f'<h3>S{S} · {y["num_supported_anchors"]}/5 固定事实</h3><pre>{html.escape(TK.decode(b["ids"],skip_special_tokens=True))}</pre>')
            page.append(f'<p>{html.escape(y["conflicting_claims"])}</p>')
    (HERE/'e9_quality_review.html').write_text('\n'.join(page+['</html>']))

def main():
    a=read(HERE/'analysis_a.json')
    b=read(HERE/'quota_summary.json')
    plan=read(HERE/'plan.json')
    render(plan,read(HERE/'archived_traces.json'))
    val=read(HERE/'e9_native_trajectory_validation.json')
    eq=val['results']
    assert len(eq)==10 and all(x['passed'] for x in eq)
    sb=a['summary']
    rr=a['requests']
    brief="""# E9 · 去噪预算、提交粒度与重复形成

**E9-A 已完成归档分析。** 24 张图的 48 条原生轨迹均纳入。阶段切换前已经结束的原生数值检查、四图全预测复测及 8 图提交配额反事实均原样保存。此处只整理已有输出。E9-C、E9-D 保持 `NOT_RUN_USER_PAUSE`。新研究主线为 E9-R，等待最新版方案。

## E9-A0/A1 · 归档覆盖与首次 Forward

E8 归档保存每步写入前后 ID、原生写入位置及提交置信度。全部未提交位置的预测和熵缺失。在阶段切换前，10 张冻结图已完成两配置首步等价检查，四张预先选择的案例已有两配置全轨迹预测复测。仅在实测步填入未提交预测、熵和预测 R3。

"""
    brief+=md(('案例','全输入 raw logits 哈希一致','生成区 logits 最大差','完整概率一致','Attention Mask / 位置一致','原生首轮配额'),
        [(r['case'],r['fields']['raw_logit_sha256'],r['full_generation_vocab_max_abs'],
          r['fields']['all_probabilities_sha256'],f'{r["fields"]["attention"]} / {r["fields"]["position_ids_sha256"]}',
          f'{len(r["commit_plan_s32"])} / {len(r["commit_plan_s64"])}') for r in eq])
    brief+="""

两配置在实际模型前向结束、首次提交之前完整 raw logits 和 FP64 概率一致。首次可观察差异来自候选写入数量。该结论覆盖这 10 个完全相同初态，请求之间保留独立分母。

## E9-A2 · 时间线和退化形态

"""
    brief+=md(('配置','独立图','实际步数总和','有词 R1 时间线','词重复对同轮完成／可映射分母','首个持续 R1 同轮／分母',
        '同轮相邻 Token／机会数','首个 R1 已提交中位数','整句终态阳性','步中观察到可验证整句'),
       [(f'S{S}',s['n'],sum(r['nfe'] for r in rr if r['S']==S),s['onset_recovered_r1'],
          f'{s["r1_same"]}/{s["r1_den"]}',f'{s["r1_first_same"]}/{s["r1_first_den"]}',
          f'{s["raw_adj"]}/{s["raw_den"]}',s['r1_median_progress'],s['archived_r3'],s['temporal_r3'])
          for S in (32,64) for s in (sb[f's{S}'],)])
    brief+="""

S32 的终态映射 R1 中，76.6% 的相邻同词对在同一轮完整写入。24 张中有 20 张的同轮份额过半。S64 对应比例也有 68.0%，且首个持续 R1 的同轮份额为 23/25。密集写入与更多相邻同写及更早的 R1 同现，S64 的早期 R1 也能同轮形成。当前只对能验证词边界的事件归因，重复词对数不等于独立图数。

S64 的整句在更多轮次中变为完全可见。8 张图的可验证整句首次出现在 F27–F59，形成时已提交 108–236 个 Token，其中 7 张终态整句阳性。另两张终态阳性存在回环或跨步可见性缺口。解释是多个位置逐步补齐了整句，可以观察形成顺序。更频繁局部协调是否产生因果收益仍不确定。预测句对只在八条有全量重放字段的条件中评估，缺失的预测数据未按阴性编码。

整句统计用完整闭合句。局部重复沿原始词边界，标点和换行分隔。对无法整体回环的观察片段只确认可局部验证的词。逐步视觉事实判断保留为缺测，E8 的最终事实审阅作为单独证据。

## E9-A3 · 同实际提交进度

"""
    front=[]
    for n in (32,64,96,128,160,192,224,256):
        pool=[x for x in a['progress'] if x['committed']==n]
        values=[]
        for s in (32,64):
            valid=[r[f'r1r2_coverage{s}'] for r in pool if r[f'r1r2_coverage{s}'] is not None]
            values.append(f'{mean(valid):.1%} ({len(valid)})' if valid else '—')
        front.append((n,len(pool),*values,*(sum(r[f'sentence_pairs{s}'] for r in pool) for s in (32,64))))
    brief+=md(('已提交','配对图','S32 已验证词覆盖','S64 已验证词覆盖','S32 可见整句对','S64 可见整句对'),front)
    brief+="""

已提交 128 个 Token 时是 S32 F16 和 S64 F32。S32 和 S64 的局部词重复覆盖分别为 48.0% 和 7.2%，可见整句对为 0 和 4。已提交 192 时，局部覆盖为 55.4% 和 7.3%，整句对为 0 和 16。进度相等只控制写入数量，两边的可见 Token、内容状态与可解析性不同。轨迹覆盖分母基于当前可验证词，不能与终态 E8 全文覆盖逐值等同。

### EOS 敏感性

主结果保留 017 S64。它先在 F1 提交末位 EOS，F56 提交位置 113 的新 EOS，F57 结束。原生成窗口在 EOS 之后有 31 个 MASK，返回正文无 MASK。移除这一图后，S64 整句阳性为 9/23，终态词重复平均覆盖 8.15%。S32 同图配对排除后的数字见下表。

"""
    sen=[]
    for S in (32,64):
        subset=[r for r in rr if r['S']==S and r['case']!='Vanilla_S32_017']
        good=[r for r in rr if r['S']==S]
        sen.append((S,f'{sum(r["original_sentence_pairs"]>0 for r in good)}/{len(good)}',
          f'{mean(r["original_r1r2_coverage"] for r in good):.2%}',
          f'{sum(r["original_sentence_pairs"]>0 for r in subset)}/{len(subset)}',
          f'{mean(r["original_r1r2_coverage"] for r in subset):.2%}'))
    brief+=md(('S','主结果整句','主结果词覆盖','去掉 017 整句','去掉 017 词覆盖'),sen)
    brief+="""

## E9-B · 阶段切换前已完成的结果

"""
    bb=[]
    for tag in ('native_8_8','conservative_first_4_12','aggressive_first_12_4'):
        rows=[r for r in b['rows'] if r['arm']==tag and r['status']=='MEASURED']
        bb.append((tag,len(rows),sum(x['final_id_differences']>0 for x in rows),
          f'{mean(x["repeat_word_fraction_r1r2"] for x in rows):.2%}',
          sum(x['content_sentence_r3'] for x in rows),sum(x['nfe']==32 and x['final_mask_count']==0 for x in rows)))
    brief+=md(('时序','图数','终态相对原生改变','内容词重复覆盖','整句阳性','原生预算与终态验证'),bb)
    brief+="""

8 图均通过原生固定状态轨迹验收。已完成的分支保留相同初始预测和 32 逻辑 Forward，第二轮后写入总量相同。两种时序分别在 3/8 图改变终态，12+4 新出现两条整句阳性。这里只作保留性归档，不继续追加分支。改变输出的视觉质量保持待审，不据此提报策略收益。

## 统一判断与切换

"""+md(('问题','判断','证据'),[
       ('首次 Forward 是否等价','SUPPORTED','10/10 完整 raw logits 与概率一致'),
       ('密集同轮提交是否参与形成 R1','SUPPORTED（固定面板观察）','S32 映射终态相邻同词对 2053/2680 同轮完成，S64 同样常见'),
       ('多次局部协调是否造成整句复制','INCONCLUSIVE','后续逐步补全可以观测，无法从归档单独隔离因果机制'),
       ('等提交进度是否仍显示形态差异','SUPPORTED','128／192 提交两个截面均同向'),
       ('固定 NFE 的配额时序能否改变重复','SUPPORTED（已完成反事实）','部分同图输出和重复形态变化，质量未复审'),
       ('S48 是否同时缓解两类退化','NOT_RUN','按最新指令暂停'),
       ('是否继续动态调度或扩大验证','NOT_RUN','主线转入 E9-R 的实际修复能力')
    ])+"""

E9-R 按完整 Span Remasking、多轮 Hold 重新预测、Suffix Anchor 反事实、萌芽阶段整段 Remasking 和组合消融的顺序接续。普通 Remasking 的负结果不会作为停止 Hold 或 Anchor 的条件。原生预算内结果与额外 Forward 修订分别记账。

[原生验证](e9_native_trajectory_validation.json) · [每步时间线](e9_commitment_timeline.csv) · [可验证出现事件](e9_repetition_onset.csv) · [请求比较](e9_repetition_mode_comparison.csv) · [同进度配对](e9_progress_pairs.csv) · [已完成 B 结果](e9_quota_results.csv) · [图文案例](e9_quality_review.html) · [清单](e9_manifest.json)
"""
    (HERE/'e9_report.md').write_text(brief)
    evidence={}
    for line in (HERE/'gpu_evidence_sha256.txt').read_text().splitlines():
        digest,name=line.split()
        assert sha(HERE/'remote_evidence'/name)==digest
        evidence[name]=digest
    old_forwards=[read(HERE/part/'run/complete.json')['actual_gpu_forwards'] for part in ('AB0','AB1')]
    save('e9_manifest.json',dict(stage_a='ARCHIVE_ANALYSIS_COMPLETE',stage_b='PREEXISTING_8_CASES_PRESERVED',
      stage_c='NOT_RUN_USER_PAUSE',stage_d='NOT_RUN_USER_PAUSE',e9r='WAITING_FOR_LATEST_USER_PROMPT',
      stage_a_archived_config_requests=48,stage_a_native_initial_gate_cases=10,
      stage_a_reused_complete_forecast_conditions=8,stage_b_completed_fixed_case_count=8,
      previous_actual_gpu_forwards=sum(old_forwards),new_forwards_after_priority_change=0,
      historical_e8_sha256=plan['prior_manifest_sha256'],sealed_experiment_sha256=sha(HERE/'plan.json'),
      evidence_archive_sha256=sha(HERE/'preserved_GPU_AB.tar.gz'),
      gpu_member_sha256=evidence,
      deliverable_sha256={x.name:sha(x) for x in HERE.glob('e9_*') if x.name!='e9_manifest.json'}))
if __name__=='__main__':main()
