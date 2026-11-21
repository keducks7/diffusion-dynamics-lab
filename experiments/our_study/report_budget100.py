"""Report absence of observed repeats without claiming universal elimination."""
import argparse
import csv
import json
import math
from pathlib import Path
from experiments.our_study.text_repetition.metrics import aggregate

ROOT=Path(__file__).resolve().parents[2]

def zero_upper(n):
    """Exact one-sided 95% binomial upper bound after zero occurrences."""
    if n<=0:return None
    return 1-math.pow(.05,1/n)

def summarize(rows,expected=100):
    good=[r for r in rows if r['status']=='complete' and r['content_valid'] and not r['refusal_heuristic']]
    return {'planned_n':expected,'completed_n':len(rows),'analyzable_n':len(good),
        'refusal_heuristic_n':sum(r['refusal_heuristic'] for r in rows),
        'invalid_n':sum(not r['content_valid'] for r in rows),
        'raw_completed_statistics':aggregate(rows) if rows else None,
        'analyzable_statistics':aggregate(good) if good else None,
        'actual_forwards_mean':sum(r['actual_forwards'] for r in rows)/len(rows) if rows else None,
        'actual_forwards_range':[min(r['actual_forwards'] for r in rows),max(r['actual_forwards'] for r in rows)] if rows else None,
        'repeat_sample_n':{level:sum(r[level]['arr']>0 for r in good) for level in ['token_level','word_level']},
        'zero_repeat_one_sided_upper95':{level:zero_upper(len(good)) if good and not any(r[level]['arr']>0 for r in good) else None for level in ['token_level','word_level']}}

def paired(low,high,level):
    def good(r):return r['status']=='complete' and r['content_valid'] and not r['refusal_heuristic']
    a={r['id']:r for r in low};b={r['id']:r for r in high}
    ids=sorted(set(a)&set(b));valid=[i for i in ids if good(a[i]) and good(b[i])]
    return {'overlap_n':len(ids),'both_analyzable_n':len(valid),
            'repeat_to_no_repeat_n':sum(a[i][level]['arr']>0 and b[i][level]['arr']==0 for i in valid),
            'no_repeat_to_repeat_n':sum(a[i][level]['arr']==0 and b[i][level]['arr']>0 for i in valid),
            'both_repeat_n':sum(a[i][level]['arr']>0 and b[i][level]['arr']>0 for i in valid),
            'both_no_repeat_n':sum(a[i][level]['arr']==0 and b[i][level]['arr']==0 for i in valid)}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',default='results/budget100');ap.add_argument('--out',default='reports/budget100');a=ap.parse_args()
    cfg=json.loads((ROOT/'configs/our_study/budget100.json').read_text());out=ROOT/a.out;out.mkdir(parents=True,exist_ok=True)
    results={};cases=[]
    for model in cfg['models']:
        base=ROOT/a.root/model;mp=base/'run_meta.json'
        if not mp.exists():results[model]={'status':'not_started'};continue
        meta=json.loads(mp.read_text());p=base/'outputs.jsonl'
        rows=[json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []
        obs=[r for r in rows if r['phase']=='observation'];budgets=cfg['mini_thresholds'] if model=='llada21' else cfg['steps']
        by={b:[r for r in obs if r['budget']==b] for b in budgets}
        results[model]={'status':meta['status'],'error':meta.get('error'),'failed_conditions':meta.get('failures',[]),
            'budgets':{str(b):summarize(by[b]) for b in budgets},
            'paired_low_high':{level:paired(by[budgets[0]],by[budgets[-1]],level) for level in ['token_level','word_level']}}
        cases.extend(obs)
    (out/'statistics.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n')
    with (out/'statistics.csv').open('w',newline='') as stream:
        fields=['model','budget','level','planned_n','completed_n','analyzable_n','ARR_pct','SRR','MRL_max','Distinct1','Distinct2','seq_rep_4','effective_tokens','early_eos_rate','refusal_n','invalid_n','actual_forwards_mean']
        writer=csv.DictWriter(stream,fields);writer.writeheader()
        for model,d in results.items():
            for budget,s in d.get('budgets',{}).items():
                for level in ['token_level','word_level']:
                    st=s['analyzable_statistics'];m=st[level] if st else {}
                    writer.writerow(dict(model=model,budget=budget,level=level,planned_n=100,completed_n=s['completed_n'],analyzable_n=s['analyzable_n'],
                        ARR_pct=m.get('ARR_mean_pct'),SRR=m.get('SRR'),MRL_max=m.get('MRL_max'),Distinct1=m.get('distinct_1_mean'),Distinct2=m.get('distinct_2_mean'),
                        seq_rep_4=m.get('seq_rep_4_mean'),effective_tokens=st['effective_token_length_mean'] if st else None,
                        early_eos_rate=st['early_eos_rate'] if st else None,refusal_n=s['refusal_heuristic_n'],invalid_n=s['invalid_n'],actual_forwards_mean=s['actual_forwards_mean']))
    # Keep text and image raw outputs available without outcome-based sample selection.
    (out/'all_observation_cases.json').write_text(json.dumps(cases,ensure_ascii=False,indent=2)+'\n')
    lines=['# 固定100样本：提高步数/置信度阈值的重复现象对照','',
        '长度128、B32、seed0。文本来自固定版本WritingPrompts测试集的100个不同提示；视觉来自COCO val2014的100张随机图像。样本在推理前固定，不按生成结果筛选。', '',
        'LLaDA/MoE及两个dVLM：总Steps32/64/128（每块8/16/32）。Mini：threshold0.70/0.90/0.95，editing_threshold0.5和max_post_steps16不变，保留原生编辑；阈值不等同固定步数，实际Forward可能不单调。Cache和外部干预关闭。', '',
        '## Word-level 结果','',
        '| 模型 | 状态 | Steps/threshold | 已完成/计划 | 可分析n | ARR | SRR | Distinct2 | 有效Token均值 | 实际Forward均值 | 拒答/无效 |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for model,d in results.items():
        for budget,s in d.get('budgets',{}).items():
            stat=s['analyzable_statistics'];w=stat['word_level'] if stat else None
            vals=[f"{w['ARR_mean_pct']:.2f}%",f"{w['SRR']:.1%}",f"{w['distinct_2_mean']:.3f}",f"{stat['effective_token_length_mean']:.2f}"] if w else ['N/A']*4
            nfe=f"{s['actual_forwards_mean']:.2f}" if s['actual_forwards_mean'] is not None else 'N/A'
            lines.append(f"| {model} | {d['status']} | {budget} | {s['completed_n']}/100 | {s['analyzable_n']} | "+' | '.join(vals)+f" | {nfe} | {s['refusal_heuristic_n']}/{s['invalid_n']} |")
    lines+=['','Token与Word统计分别保存在statistics.json，不能跨Tokenizer混合。表中可分析输出为有正文且未命中预声明拒答启发式的结果；启发式不是完整语义质量评测。原始完成样本指标、拒答率、无效率及EOS同时保存，避免空输出把重复率压低。', '',
        '## 是否消失的判定','',
        '只在已完成的条件内陈述“本批样本未检出相邻重复”；不能由0/n证明总体重复率为零。在二项抽样模型假设下，0/100的单侧95%上界约2.95%，可分析n不足100时上界更高；若n=0则不可判定，不记为0%重复。短语/标点重复仍需结合seq_rep_4、Distinct2与原文查看。', '',
        '低高预算配对结果另存statistics.json：报告两条件均可分析的样本数、重复转为不重复及新出现重复的样本数；若输出长度缩短或拒答/无效率升高，不能把低ARR解释成消除退化。', '',
        '## 配对与高预算原文检查','']
    for model,d in results.items():
        lines.append(f"- {model}，Word低/高预算配对：{d.get('paired_low_high',{}).get('word_level')}")
        budgets=cfg['mini_thresholds'] if model=='llada21' else cfg['steps']
        high=[r for r in cases if r['model']==model and r['budget']==budgets[-1]]
        high=sorted(high,key=lambda r:r['word_level']['seq_rep_4'],reverse=True)[:2]
        for row in high:
            lines.append(f"  - 高预算案例 {row['id']}，Word seq_rep_4={row['word_level']['seq_rep_4']:.3f}；仅按预声明指标排序展示，未改变测试样本。原文：{row['text'][:1200]!r}")
    lines+=['','seq_rep_4非零也可能来自正常措辞复用，不能单凭它认定退化；展示原文用于区分长串重复、合理重用、短输出和拒答。', '',
        '## 最高预算：不同重复口径','',
        '| 模型 | 最高Steps/threshold | 可分析n | Word SRR | Token SRR | 整句重复候选比例 | Word seq_rep4 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for model,d in results.items():
        b=str(cfg['mini_thresholds'][-1] if model=='llada21' else cfg['steps'][-1]);s=d.get('budgets',{}).get(b)
        if s and s['analyzable_statistics']:
            st=s['analyzable_statistics'];lines.append(f"| {model} | {b} | {s['analyzable_n']} | {st['word_level']['SRR']:.1%} | {st['token_level']['SRR']:.1%} | {st['sentence_repeat_sample_rate']:.1%} | {st['word_level']['seq_rep_4_mean']:.3f} |")
    lines+=['','整句候选是精确匹配的辅助诊断，不是语义判分。已经人工检查到LLaDA的wp-095在128步下仍整句循环；相邻词不重复不意味着全部重复消失。Token重复也可能来自200、2077、15000、007等正常数字，不能直接把所有Token SRR都当退化；原指标不扣除这些token。', '',
        '## 图表','',
        '图表从保存统计生成；每条曲线只比较同一模型内部的步数变化，Mini使用独立阈值横轴。分母排除启发式拒答/结构性无效后的可分析数，不构成跨模型排名。', '',
        '![相邻重复随步数变化](figures/steps_repetition.png)', '',
        '![Distinct2随步数变化](figures/steps_distinct2.png)', '',
        '![长度和Forward随步数变化](figures/steps_length_forward.png)', '',
        '![Mini阈值对照](figures/mini_threshold.png)', '',
        '## 运行状态与限制','']
    audit=out/'threshold_saturation_audit.json'
    if audit.exists():
        v=json.loads(audit.read_text())
        lines+=['',f"Mini 0.90→0.95配对核对：{v['paired_n']}条中，{v['identical_raw_output_n']}条原始Token IDs完全相同，额外Forward总数为{v['nfe_difference_total']}。相同的均值指标不应被误读为明显质量提升；详见threshold_saturation_audit.json。",'']
    for model,d in results.items():lines.append(f"- {model}: {d['status']}; error={d.get('error')}; failed_conditions={d.get('failed_conditions',[])}")
    lines+=['','单seed、长度128、任务/模态不同，不能当作模型排名或普遍机制结论。原生等价验证检查接入未改变同一官方函数输出，不是另一独立官方环境的数值复现。Mini依赖关键字适配与Tokenizer容器适配沿用已保存的CPU等价检查。', '',
        '所有统计从保存的逐样本输出重建；未运行、失败或质量验证未通过的条件明确列出，不填零。']
    (out/'BUDGET100_REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:v['status'] for k,v in results.items()}))

if __name__=='__main__':main()
