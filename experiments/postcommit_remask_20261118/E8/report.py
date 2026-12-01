"""Publish E8 paired length and fixed-state condition results from audited data."""
import csv
import hashlib
import json
from collections import Counter,defaultdict
from math import comb
from statistics import mean,median
from pathlib import Path

from freeze_panel import HERE,BASE,read,sha,save,csv_out
from analyze_length import CODES,COMPARES
from deliver import md

def ratio(n,d):
    return f'{n}/{d}' if d else '—'

def num(value,precision=3):
    return '—' if value is None else f'{value:.{precision}f}'

def avg(elements):
    values=[v for v in elements if v is not None]
    return mean(values) if values else None

def med(elements):
    values=[v for v in elements if v is not None]
    return median(values) if values else None

def pairs(rows,left,right):
    states=Counter((left(r),right(r)) for r in rows)
    n01=states[False,True]
    n10=states[True,False]
    n=n01+n10
    exact=min(1.0,2*sum(comb(n,k) for k in range(min(n01,n10)+1))/(2**n)) if n else 1.0
    return n01,n10,n,exact

def native_summary(length,review):
    out=[]
    for code in CODES:
        rr=[row for row in length['tables'] if row['config']==code]
        vr=[row for row in review['rows'] if row['config']==code]
        eos=[row for row in length['eos'] if row['config']==code]
        assert len(rr)==len(vr)==len(eos)==24
        partial=[z for z in rr if z['partial_r3'] is not None]
        out.append(dict(code=code,n=len(rr),nfe=Counter(r['nfe'] for r in rr),
            effective_range=[min(r['effective_tokens'] for r in rr),max(r['effective_tokens'] for r in rr)],
            effective_median=median(r['effective_tokens'] for r in rr),
            r1=sum(r['content_r1'] for r in rr),r2=sum(r['content_r2'] for r in rr),
            r3=sum(r['content_sentence_r3'] for r in rr),eligible_r3=sum(r['eval_sentence_r3'] for r in rr),
            partial=sum(r['partial_r3'] for r in partial),partial_den=len(partial),
            r3_pairs=sum(r['sentence_pairs'] for r in rr),
            repeat_coverage=avg(r['repeat_word_fraction_r1r2'] for r in rr),
            first_pos=med(r['first_sentence_repeat_token'] for r in rr),
            formation_observed=sum(r['first_visible_repetition'] is not None for r in rr),
            formation_den=sum(r['content_sentence_r3'] for r in rr),
            rate_per100=avg(r['sentence_pairs_per100_lexical_words'] for r in rr),
            eos_f1_end=sum(z['first_committed_eos'] is not None and z['first_committed_eos']['forward']==1 and
                          z['first_committed_eos']['pos']==int(code.split('_')[0][1:])-1 for z in eos),
            eos_at_end=sum(z['eos_at_end'] for z in eos),
            any_eos=sum(z['first_committed_eos'] is not None for z in eos),
            first_eos_med=med(z['first_committed_eos']['forward'] if z['first_committed_eos'] else None for z in eos),
            raw_outside_eos_remaining_mask=sum(r['final_mask_raw']>0 for r in eos),
            anchor_mean=mean(x['num_supported_anchors'] for x in vr),
            anchor_new=mean(x['added_anchor_from_L128'] for x in vr),
            anchor_lost=mean(x['lost_anchor_from_L128'] for x in vr),
            conflicts=sum(x['has_observed_conflict'] for x in vr)))
    return out

def by_arms(length):
    summary=[]
    for name,lo,hi in COMPARES:
        r=[x for x in length['paired'] if x['contrast']==name]
        x=[e for e in r if e['left_prefix']['content_sentence_r3'] is not None and
                           e['right_prefix']['content_sentence_r3'] is not None]
        y=[e for e in r if e['left_prefix']['closed_sentence_r3'] is not None and
                           e['right_prefix']['closed_sentence_r3'] is not None]
        d=dict(contrast=name,first=lo,second=hi,n=len(r),prefix_n=len(x),closed_n=len(y),
            natural_counts=[sum(e[x] for e in r) for x in ('left_natural_sentence_r3','right_natural_sentence_r3')],
            natural=pairs(r,lambda e:e['left_natural_sentence_r3'],lambda e:e['right_natural_sentence_r3']))
        d['prefix_counts']=[sum(e[key]['content_sentence_r3'] for e in x) for key in ('left_prefix','right_prefix')]
        d['prefix']=pairs(x,lambda e:e['left_prefix']['content_sentence_r3'],lambda e:e['right_prefix']['content_sentence_r3'])
        d['closed']=pairs(y,lambda e:e['left_prefix']['closed_sentence_r3'],lambda e:e['right_prefix']['closed_sentence_r3'])
        summary.append(d)
    return summary

def image_summary(image):
    out=[]
    for subset,items in [
        ('S32 全部',[e for e in image['effects'] if not e['supplementary']]),
        ('S32 原尺寸',[e for e in image['effects'] if not e['supplementary'] and not e['resized']]),
        ('S128 补充',[e for e in image['effects'] if e['supplementary']])]:
        for role in sorted({e['role'] for e in items}):
            rows=[e for e in items if e['role']==role]
            out.append(dict(subset=subset,role=role,n=len(rows),images=len({x['source_image'] for x in rows}),
                js=med(x['full_vocab_js_nats'] for x in rows),
                js_noeos=med(x['non_eos_js_nats'] for x in rows),
                js_raw=med(x['raw_unfiltered_full_vocab_js_nats'] for x in rows),
                diff_metric=med(x['absolute_logp_shift_nats'] for x in rows),
                signed=med(x['logp_shift_nats'] for x in rows),
                p0=med(x['original_candidate_probability'] for x in rows),
                p1=med(x['swapped_original_candidate_probability'] for x in rows),
                entropy_change=med(x['entropy_shift_nats'] for x in rows),
                flip=sum(x['top1_changed'] for x in rows)))
    return out

def attention_summary(image):
    roles={(e['state_id'],str(e['query'])):(e['role'],e['supplementary']) for e in image['effects']}
    g=defaultdict(list)
    with (HERE/'e8_image_attention.csv').open() as f:
        for r in csv.DictReader(f):
            if not r['mass']: continue
            role,supplement=roles[r['state_id'],r['query']]
            g[('S128 补充' if supplement else 'S32 主面板',role,r['condition'],int(r['layer']),r['region'],r['state_id'],r['query'])].append(
                (float(r['mass']),float(r['mass_per_key']),int(r['accessible_keys_from_region'])))
    agg=defaultdict(list)
    for k,rows in g.items():
        assert len(rows)==32
        agg[k[:5]].append([mean(r[0] for r in rows),mean(r[1] for r in rows),rows[0][2]])
    return [(*k,len(v),med(x[2] for x in v),med(x[0] for x in v),med(x[1] for x in v)) for k,v in sorted(agg.items())]

def main():
    z=read(HERE/'length_stats.json')
    q=read(HERE/'review_stats.json')
    im=read(HERE/'image_stats.json')
    plan=read(HERE/'panel.json')
    assert len(z['tables'])==120
    summary=native_summary(z,q)
    contrasts=by_arms(z)
    distributions=image_summary(im)
    heads=attention_summary(im)
    csv_out('attention_region_summary.csv',[dict(zip(
        ('cohort','role','condition','layer','region','queries','median_keys','median_headmean_mass','median_headmean_density'),r,strict=True))
            for r in heads])
    save('summary_tables.json',dict(length=summary,contrasts=contrasts,image_distributions=distributions))
    # Content decisions are written after both measured stages are available.
    a_notes=read(HERE/'interpretation.json')
    s0="""# E8 · LLaDA-V 整句重复的长度条件与视觉信息依赖

"""+a_notes['top']+"""

## E8-A0 · 原生归档与 24 图冻结

| 旧面板项目 | 数量 |
| --- | ---: |
| Vanilla L128/B128/S32 独立图像 | 100 |
| 内容整句阳性／阴性 | 4／96 |
| 整句阳性且 Token 回环合法 | 2 |
| 首轮写入末位 EOS | 100/100 |
| 有效长度 127 | 100/100 |
| E8 面板 阳性／匹配阴性／随机阴性 | 2／12／10 |

旧面板确认同 Prompt `Please describe the image in detail.`。图像、哈希、旧轨迹、配对和种子已预先冻结。排除的阳性为 042 和 049，原因是 Token 回环失败。所选阴性匹配视觉展开长度、旧内容词数量及 R1/R2 状态，全程按图配对。该面板不能估计 COCO100 的无偏发生率。

## E8-A1 · 自然输出、重复和 EOS

"""
    s0+=md(('条件','图数','真实 NFE 分布','有效长度范围','R1','R2','整句 R3','可评估完整句重复','可判 Partial R3','整句对',
            '平均 R1/R2 词覆盖','每百词整句对','首见整句形成可定位','首轮提交末位 EOS','有 EOS'),
           [(r['code'],r['n'],dict(r['nfe']),r['effective_range'],r['r1'],r['r2'],r['r3'],r['eligible_r3'],
             ratio(r['partial'],r['partial_den']),r['r3_pairs'],num(r['repeat_coverage']),num(r['rate_per100']),
             ratio(r['formation_observed'],r['formation_den']),ratio(r['eos_f1_end'],r['n']),r['any_eos']) for r in summary])
    s0+="\n"+md(('条件','每图事实锚点均值 / 5','相对 L128 新增锚点均值','相对 L128 丢失锚点均值','含明确事实冲突的描述'),
        [(r['code'],num(r['anchor_mean']),num(r['anchor_new']),num(r['anchor_lost']),ratio(r['conflicts'],r['n'])) for r in summary])
    s0+="""

R1/R2 和覆盖率沿用内容词指标。整句 R3 要求两副本完整闭合且至少四词，按完整句对计数。Partial R3 统计局部回环可验证的共同片段，出现时可以与整句重叠，解析不足且未观测到事件时标缺测。逐样本保留重复出现的字符位置、可验证的 Token 位置，以及归档中第一次形成的 Forward。密度以内容词为分母。

固定锚点审阅按每图五项真图可见事实，先核看图像，后逐条阅读 120 份原始描述。事实冲突是助手定性记录的可见反例，含不确定项的描述另外留档。覆盖是有限锚点，不能替代全部命题级事实标注。审阅只要求关键语义明确表达，允许等价表述。

"""+a_notes['a1']+"""

## E8-A2 · 自然、等长前缀与同 L 不同步数

"""
    s0+=md(('对比 A → B','自然 A/B 整句阳性','自然 0→1、1→0','自然双侧配对 p','等 Token 前缀共同可评估图','前缀 A/B 整句阳性','前缀 0→1、1→0','各自闭句边界共同可评估图'),
           [(x['first']+' → '+x['second'],x['natural_counts'],x['natural'][:2],num(x['natural'][3],4),
             x['prefix_n'],x['prefix_counts'] if x['prefix_n'] else '—',
             x['prefix'][:2] if x['prefix_n'] else '—',x['closed_n']) for x in contrasts])
    s0+="""

表中的双侧精确配对 p 只用于探索性描述，未按多重比较校正。等长前缀截到每图两输出有效 Token 数较短者，另对各自最后一个闭合句重算。少于两个可比较完整句的前缀记作不可评估。机械截取产生的片段不能证明模型避免了重复。固定 L 对比同时改变了最大 Forward 和每步配额，固定 S 时改变生成窗口也会改变每步配额。

"""+a_notes['a2']+"""

## E8-B · 同文本状态的图像替换

"""
    measured=[x for x in im['effects']]
    s0+=md(('状态汇总','数量'),[(k,v) for k,v in im['outcomes'].items()]+[
        ('独立原图',len({e['source_image'] for e in measured})),('逐 Query 配对',len(measured)),
        ('全部原始／替换语言 Forward',str(dict(im['execution']['counts']))),
        ('独立原生多模态预填充',im['execution']['prefill_images'])])
    s0+="\n"+md(('面板','Query 类别','位置数／图数','全词表 JS 中位数','非 EOS JS 中位数','原候选概率 I0 / I1','绝对 log-p 变动','熵差 I1−I0','Top-1 变化'),
           [(x['subset'],x['role'],ratio(x['n'],x['images']),num(x['js'],4),num(x['js_noeos'],4),
             num(x['p0'])+' / '+num(x['p1']),num(x['diff_metric']),num(x['entropy_change']),ratio(x['flip'],x['n'])) for x in distributions])
    mates=im['matching']
    s0+="\n"+md(('重复状态','对照类别','同阶段选择','原概率差','位置差','MASK 数差','JS 重复／对照'),
           [(a['repeat_state'],a['role'],a.get('comparison_state','无同阶段'),num(a.get('confidence_gap')),
             a.get('position_gap'),a.get('mask_count_gap'),num(a.get('js_repeat'))+' / '+num(a.get('js_control'))) for a in mates])
    s0+="\n"+md(('面板','类别','图像','层','注意区域','Query 数','区域键数中位数','注意力质量','每键质量'),
           [(*r[:7],num(r[7],5),num(r[8],7)) for r in heads if r[0]=='S32 主面板' and r[3] in (16,31) and r[1]!='ambiguity_control'])
    s0+="""

每条替换先重做原生视觉编码和多模态预填充，再检查视觉 span、绝对位置、语言 Prompt 和固定文本状态。I0 必须命中原生提交计划及冻结 Query Top-1 才运行 I1。尺寸不一致的供图使用预先定义的等比例覆盖和中心裁剪，输入几何一致性检查照常执行。未调整原始尺寸的配对单列。JS 单位为 nat，完整词表保留原生 mask 位置的禁用词规则，另保存未加禁用规则以及移除 EOS 后重新归一化的结果。注意力由原生 SDPA Q/K 重建，每区域先逐头平均，再统计 Query 中位数。没有可用键的区域为空。

"""+a_notes['b']+"""

## 替代解释与证据边界

"""+a_notes['limits']+"""

## 统一关注点、Idea 与后续计划

"""+md(('问题','判断','证据'),a_notes['answers'])+"""

"""+a_notes['next']+"""

[面板](e8_frozen_panel.csv) · [配置](e8_length_config.csv) · [生成 JSONL](e8_length_generation.jsonl) · [重复逐图](e8_length_repetition.csv) · [等长前缀](e8_equal_prefix_controls.csv) · [图文事实覆盖](e8_visual_fact_coverage.csv) · [EOS 审计](e8_eos_audit.csv) · [固定状态](e8_image_condition_states.csv) · [图像条件逐 Query](e8_image_condition_effects.csv) · [逐头注意力](e8_image_attention.csv) · [图文审阅](e8_case_review.html) · [清单](e8_manifest.json)
"""
    (HERE/'e8_report.md').write_text(s0)

def manifest():
    p=read(HERE/'panel.json')
    fixed=read(HERE/'image_plan.json')
    receipts={}
    for line in (HERE/'gpu_sha256.txt').read_text().splitlines():
        digest,name=line.split()
        assert sha(HERE/name)==digest,name
        receipts[name]=digest
    old={}
    for stage,pattern in [('E6','e6_manifest.json'),('E7','e7_manifest.json')]:
        old[stage]=sha(BASE/stage/pattern)
    outputs={f.name:sha(f) for f in HERE.glob('e8_*') if f.name!='e8_manifest.json'}
    b=read(HERE/'image_stats.json')
    archive=read(HERE/'length_stats.json')
    save('e8_manifest.json',dict(source_manifests=old,
        image_condition_plan_sha256=sha(HERE/'image_plan.json'),panel_sha256=sha(HERE/'panel.json'),
        model=dict(name='LLaDA-V',revision='a10ba1790083e10e07cfcab6e7be93e1823f5792',vision_revision='e8e487298228002f3d8a82e0cd5c8ea9c567f57f',
                   tokenizer_sha256=p['tokenizer_sha256'],source_lock=p['source_lock'],environment=p['environment']),
        stage_a=dict(requests=120,archived=24,new=96,no_residual_returned_mask=True,quality_outputs_reviewed=120,
            actual_native_forwards_in_completed_new_rows=sum(r['nfe'] for r in archive['tables'] if r['config']!='L128_S32'),
            failed_observer_attempt_excluded=True,
            one_raw_suffix_only_residual_mask_after_native_eos=True),
        stage_b=dict(frozen_states=len(fixed['states']),outcomes=b['outcomes'],query_pairs=len(b['effects']),counts=b['execution']['counts']),
        history='E1–E7 preserved',training=False,remasking_interventions=0,server='server22986',
        original_observer_issue='Native topk may include positions outside the generated window for early stop. Preserved failed output directory; skipped 29 valid prior shard-1 rows on bounded observer-only recovery.',
        deliverable_sha256=outputs,gpu_evidence_sha256=receipts,
        source_sha256={f.name:sha(f) for f in HERE.glob('*.py')},
        auxiliary_sha256={name:sha(HERE/name) for name in ['review.tsv','quality_facts.json','quality_facts_seal.json','summary_tables.json',
                                 'attention_region_summary.csv','image_match_audit.csv','interpretation.json']}))
if __name__=='__main__':
    main()
    manifest()
