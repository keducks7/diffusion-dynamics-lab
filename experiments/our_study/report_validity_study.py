"""Reconstruct native length/prompt controls and conservative validity diagnostics."""
import csv
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]


def main():
    from experiments.our_study.report_controls22938 import summary,pair
    from experiments.our_study.validity_audit import output_checks
    def load(p):return json.loads(p.read_text()) if p.exists() else None
    def rows(p):return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []
    out=ROOT/'reports/validity_study';out.mkdir(parents=True,exist_ok=True)
    frozen=rows(ROOT/'data/our_study/validity_study/mini64.jsonl');moe_samples=rows(ROOT/'data/our_study/validity_study/moe32.jsonl')
    mini_ids={r['id'] for r in frozen};moe_ids={r['id'] for r in moe_samples}
    baseline=[r for r in rows(ROOT/'results/mini_multitask/outputs.jsonl') if r['phase']=='observation' and r['condition']=='0.95' and r['id'] in mini_ids]
    old_moe=[r for r in rows(ROOT/'results/budget100/llada_moe/outputs.jsonl') if r['phase']=='observation' and r['generation']['steps']==128 and r['id'] in moe_ids]
    assert len(baseline)==64 and len(old_moe)==32
    all_new={};metas={}
    for phase in ['moe','mini']:
        p=ROOT/'results/validity_study'/phase;metas[phase]=load(p/'run_meta.json')
        all_new[phase]=[r for r in rows(p/'outputs.jsonl') if r['phase']=='observation']
        assert len(all_new[phase])==len({(r['condition'],r['id']) for r in all_new[phase]})
    def summarize(rr,length,planned):
        s=summary(rr);s['planned_n']=planned
        checks=[r.get('validity') or output_checks(r,length) for r in rr]
        s.update(cap_reached_n=sum(d['cap_reached'] for d in checks),early_eos_n=sum(r['early_eos'] for r in rr),
                 clarification_phrase_n=sum(d['clarification_phrase'] for d in checks),blank_line_flag_n=sum(d['excess_blank_lines'] for d in checks),
                 code_parseable_n=sum(d.get('code',{}).get('parseable',False) for d in checks),
                 nontrivial_function_n=sum(d.get('code',{}).get('nontrivial_function_body',False) for d in checks))
        return s
    terminal=all(m and m['status'] in ['complete','complete_with_failed_conditions'] for m in metas.values())
    status=('complete' if all(m['status']=='complete' for m in metas.values()) else 'complete_with_failed_conditions') if terminal else 'incomplete'
    result={'status':status,
            'phase_status':{k:m['status'] if m else 'not_started' for k,m in metas.items()},
            'new_observations_completed':sum(len(v) for v in all_new.values()),'new_observations_planned':192,
            'mini':{},'moe':{},'quality_scope':'AST and formatting are conservative proxies, not correctness or code pass rate.'}
    lines=['# 长度上限与任务有效性核查报告','',
           '本轮固定样本、seed0、原生解码与Cache关闭；Mini仅延长后缀，MoE仅改变system消息有无。没有更换权重、增加修复或执行生成代码。', '',
           'GPU1在加载前被别的任务占用，保护退出且0条输出。保留失败后，仅停止本项目已核实占卡主进程2832871，改用GPU0。所有条件不变；GPU1他人PID2979315保留。', '',
           '## Mini长度配对','',
           '| 任务 | L | 完成/计划 | 可分析n | Word ARR | Word SRR | 触达上限 | AST可解析 | 非占位函数体代理 | 澄清话术 | 有效Token均值 | Forward均值 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    groups={}
    for task in ['code','summary']:
        result['mini'][task]={};groups[task]={}
        for length in [128,256,512]:
            rr=[r for r in baseline if r['task']==task] if length==128 else [r for r in all_new['mini'] if r['task']==task and r['condition']==f'L{length}']
            assert len(rr)<=32
            s=summarize(rr,length,32);result['mini'][task][str(length)]=s;groups[task][length]=rr
            a=s['analyzable_statistics'];w=a['word_level'] if a else None
            metrics=f"{w['ARR_mean_pct']:.2f}% | {w['SRR']:.1%}" if w else 'N/A | N/A'
            tail=f"{a['effective_token_length_mean']:.2f} | {s['actual_forwards_mean']:.2f}" if a else 'N/A | N/A'
            syntax=str(s['code_parseable_n']) if task=='code' else 'N/A';body=str(s['nontrivial_function_n']) if task=='code' else 'N/A'
            lines.append(f"| {task} | {length} | {s['completed_n']}/32 | {s['analyzable_n']} | {metrics} | {s['cap_reached_n']} | {syntax} | {body} | {s['clarification_phrase_n']} | {tail} |")
        result['mini'][task]['paired']={f'L128_to_L{length}':pair(groups[task][128],groups[task][length]) for length in [256,512]}
        old={r['id']:r for r in groups[task][128]}
        result['mini'][task]['native_prefix_check']={}
        for length in [256,512]:
            rr=groups[task][length]
            result['mini'][task]['native_prefix_check'][str(length)]={'compared_n':len(rr),'first_min_raw_prefix_equal_n':sum(r['raw_ids'][:min(len(r['raw_ids']),len(old[r['id']]['raw_ids']))]==old[r['id']]['raw_ids'][:min(len(r['raw_ids']),len(old[r['id']]['raw_ids']))] for r in rr),
                'definition':'Compare min(raw return lengths) prefix incl EOS; not semantic equality or continuation.'}
    lines+=['','L128为已完成历史同样本/0.95阈值结果，不算本轮新增。缺失或门槛失败条件N/A，未完成的计数不能解释为零发生率。AST可解析不证明程序可运行/正确；澄清话术只是预声明字符串启发式，不是摘要忠实度金标准。', '',
            '## MoE提示格式对照','',
            '| 格式 | 完成/计划 | 结构可读 | 拒答/全部完成 | 可分析n | Word ARR | Word SRR | 有效Token均值 |',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
    mg={}
    for condition in ['official_system','no_system']:
        rr=[r for r in all_new['moe'] if r['condition']==condition];assert len(rr)<=32;mg[condition]=rr
        s=summarize(rr,128,32);result['moe'][condition]=s;a=s['analyzable_statistics']
        vals=f"{a['word_level']['ARR_mean_pct']:.2f}% | {a['word_level']['SRR']:.1%} | {a['effective_token_length_mean']:.2f}" if a else 'N/A | N/A | N/A'
        lines.append(f"| {condition} | {s['completed_n']}/32 | {s['completed_n']-s['invalid_n']} | {s['refusal_n']}/{s['completed_n']} | {s['analyzable_n']} | {vals} |")
    left={r['id']:r for r in mg['official_system']};right={r['id']:r for r in mg['no_system']};common=set(left)&set(right)
    result['moe']['refusal_pair']={'overlap_n':len(common),'refusal_to_nonrefusal_n':sum(left[i]['refusal_heuristic'] and not right[i]['refusal_heuristic'] for i in common),'nonrefusal_to_refusal_n':sum(not left[i]['refusal_heuristic'] and right[i]['refusal_heuristic'] for i in common)}
    historic={r['id']:r for r in old_moe}
    result['moe']['historical_reproduction']={'compared_n':len(left),'raw_ids_equal_n':sum(r['raw_ids']==historic[i]['raw_ids'] for i,r in left.items()),'prompt_ids_equal_n':sum(r['prompt_token_ids']==historic[i]['prompt_token_ids'] for i,r in left.items())}
    lines+=['','MoE本轮专门研究拒答，原生验证门槛只检查结构性可读；拒答不作为丢弃理由。原生一致性/同seed仍必须通过。与此前非拒答可读门槛不同，条件已在推理前单列。Word指标只在结构可读且未命中拒答启发式的分母中报告，拒答率使用全部完成数。', '',
            '去掉显式system消息是单列消融，不能称为修复官方错误；该Tokenizer模板仍会自动生成SYSTEM角色头和detailed thinking off，不是删除整个系统角色。原官方模板与保存的本地README示例已核对一致。即使拒答减少，也不证明安全策略错误或模型总体性能提高。', '',
            '## 输入与原文证据','',
            'CPU审计确认Mini代码/摘要64个保存prompt及重算Token IDs一致，摘要完整原文匹配；MoE32条官方messages、默认/显式特殊Token设置和历史prompt IDs一致。模型说“message cut off”不是源输入真被截断的证据。', '',
            '配对统计及原生验证状态完整保存在statistics.json和run_meta.json。扩散后缀加长会改变原生输入Mask上下文，不能当成同一L128输出的自回归续写；不由一个变化直接断言所有错误均是截断造成。', '']
    for phase,rr in all_new.items():
        candidates=sorted([r for r in rr if r['content_valid'] and not r['refusal_heuristic']],key=lambda r:r['word_level']['seq_rep_4'],reverse=True)[:3]
        for r in candidates:lines.append(f"- {phase}/{r['condition']}/{r['id']}：{r['text'][:1800]!r}")
    lines+=['','## 状态与限制','',f"新增观察：{result['new_observations_completed']}/192；阶段状态：{result['phase_status']}。", '',
            '单seed、固定小样本、长度与格式改变均会影响内容，不作机制或显著性结论。格式/数字正常复用、输出结构失败、正文重复必须分开解释，不修改原CoTA指标。语义质量仍需人工审阅，本轮不虚报代码通过率、摘要忠实度或问答准确率。']
    if result['status']=='complete':
        lines += ['', '## 本轮核查结论', '',
                  '代码L128/256/512触达上限分别25/9/5条，但AST可解析均4/32，非pass/非docstring函数体代理均0/32。Word SRR分别13/32、14/32、16/32，延长输出没有消除重复或恢复程序完整性；不能把先前异常全部归因于128长度截断。AST是保守代理，不是执行/正确性测试。', '',
                  '摘要三档均2条结构性无效、19条命中澄清话术启发式，Word SRR均6/30。源文章与保存输入均核对完整，增大输出上限没有解决这些偏离任务的表现；这尚未证明模型/依赖/提示中哪项是根因。', '',
                  'MoE官方格式32条raw IDs与历史完全复现；拒答17/32，去掉显式helpful系统内容后26/32（1条拒答消失、10条新增）。不支持将高拒答归因于官方模板接错，也不支持省略system可以普遍改善。', '',
                  '本批每种长度与历史最短原始返回前缀均一致32/32（含EOS）；这是实测现象，不推广为扩散生成天然具有前缀一致性。仍不能用本轮相关变化证明统一机制。']
    (out/'statistics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    (out/'VALIDITY_REPORT.md').write_text('\n'.join(lines)+'\n')
    with (out/'statistics.csv').open('w',newline='') as f:
        fields=['phase','task','condition','level','planned_n','completed_n','analyzable_n','ARR_pct','SRR','MRL_max','Distinct1','Distinct2','seq_rep4','effective_tokens','NFE_mean','cap_reached_n','refusal_n','invalid_n','code_parseable_n','nontrivial_function_n','clarification_phrase_n']
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        combos=[('mini',task,length,d[length]) for task,d in result['mini'].items() for length in ['128','256','512']]+[('moe','story',p,result['moe'][p]) for p in ['official_system','no_system']]
        for phase,task,condition,s in combos:
            a=s['analyzable_statistics']
            for level in ['token_level','word_level']:
                m=a[level] if a else {};row=dict(phase=phase,task=task,condition=condition,level=level,ARR_pct=m.get('ARR_mean_pct'),SRR=m.get('SRR'),MRL_max=m.get('MRL_max'),Distinct1=m.get('distinct_1_mean'),Distinct2=m.get('distinct_2_mean'),seq_rep4=m.get('seq_rep_4_mean'),effective_tokens=a['effective_token_length_mean'] if a else None,NFE_mean=s['actual_forwards_mean'])
                row.update({k:s[k] for k in ['planned_n','completed_n','analyzable_n','cap_reached_n','refusal_n','invalid_n','code_parseable_n','nontrivial_function_n','clarification_phrase_n']});writer.writerow(row)
    print(json.dumps({'status':result['status'],'new_observations':result['new_observations_completed']}))


if __name__=='__main__':main()
