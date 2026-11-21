"""CPU-only Mini2.0 diagnostics report; no latency scoring or generated-code execution."""
import json
from pathlib import Path
from statistics import mean

ROOT=Path(__file__).resolve().parents[2]
CONDITIONS=['official_auto','native_eager']


def main():
    out=ROOT/'reports/a800_mini20_gpu4';out.mkdir(parents=True,exist_ok=True)
    stats=dict(status='incomplete',model='Mini2.0',planned_diagnostics=32,planned_calls=36,completed_diagnostics=0,completed_calls=0,latency_measured=False,conditions={})
    cases={}
    lines=['# A800-80G Mini2.0原生生成诊断','','同16固定题、两原生后端；独立报告，不与历史Mini2.1混池。L512/B32/steps32（每块原生预算）/threshold.7/temp0/seed0/EOS/Cache关闭；无editing参数，不做时延测试。','',
           '用户授权在显存足够的卡上共用。GPU0首次因Exclusive_Process无法建立CUDA上下文，0输出且未加载权重，失败证据保留；后改用允许共用的GPU4，不改卡模式或其他进程。','',
           '| 后端 | 题组 | 完成/8 | 可分析n | 拒答/无效 | Word ARR | Word SRR | Word MRL最大 | Token SRR | 平均长度 | Forward | AST可解析/代码n |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for condition in CONDITIONS:
        folder=ROOT/'results/a800_mini20_gpu4'/condition
        meta=json.loads((folder/'run_meta.json').read_text()) if (folder/'run_meta.json').exists() else {}
        rows=[json.loads(s) for s in (folder/'outputs.jsonl').read_text().splitlines() if s.strip()] if (folder/'outputs.jsonl').exists() else []
        diagnostic=[r for r in rows if r['phase']=='diagnostic'];assert len({r['id'] for r in diagnostic})==len(diagnostic)
        assert all(r['seconds'] is None for r in rows), 'Latency measurement must be disabled'
        stats['completed_diagnostics']+=len(diagnostic);stats['completed_calls']+=len(rows)
        state=dict(status=meta.get('status','not_started'),backend=meta.get('attention_implementation'),same_seed_equal=meta.get('same_seed_equal'),direct_native_equal=meta.get('direct_native_equal'),error=meta.get('error'),groups={})
        cases[condition]={r['id']:r for r in diagnostic}
        for group in ['simple_positive_control','historical_first4_per_task']:
            rr=[r for r in diagnostic if r['sample_set']==group]
            refusals=[r for r in rr if any(t in r['text'].lower() for t in ["can't assist with that request","cannot assist with that request","can't help with that request","cannot help with that request"])]
            refusal_ids={r['id'] for r in refusals}
            valid=[r for r in rr if r['content_valid'] and r['id'] not in refusal_ids]
            d=dict(completed_n=len(rr),analyzable_n=len(valid),refusal_heuristic_n=len(refusals),invalid_n=sum(not r['content_valid'] for r in rr),
                   code_n=sum(r['task']=='code' for r in rr),ast_parseable_n=sum(r['validity'].get('code',{}).get('parseable',False) for r in rr),
                   nontrivial_function_body_n=sum(r['validity'].get('code',{}).get('nontrivial_function_body',False) for r in rr))
            d.update(cap_reached_or_exceeded_n=sum(r['validity']['cap_reached'] for r in rr),
                     native_length_overshoot_n=sum(r['effective_token_length']>r['generation']['gen_length'] for r in rr),
                     maximum_effective_length=max((r['effective_token_length'] for r in rr),default=None))
            if valid:
                d.update(word_ARR=mean(r['word_level']['arr'] for r in valid),word_SRR=mean(r['word_level']['n_runs']>0 for r in valid),word_MRL_max=max(r['word_level']['mrl'] for r in valid),
                         token_ARR=mean(r['token_level']['arr'] for r in valid),token_SRR=mean(r['token_level']['n_runs']>0 for r in valid),token_MRL_max=max(r['token_level']['mrl'] for r in valid),
                         distinct2=mean(r['word_level']['distinct_2'] for r in valid),seqrep4=mean(r['word_level']['seq_rep_4'] for r in valid))
            if rr:d.update(length_mean=mean(r['effective_token_length'] for r in rr),forward_mean=mean(r['actual_forwards'] for r in rr),early_eos_n=sum(r['early_eos'] for r in rr))
            state['groups'][group]=d
            if valid:
                lines.append(f"| {condition} ({state['backend']}) | {group} | {len(rr)} | {len(valid)} | {len(refusals)}/{d['invalid_n']} | {d['word_ARR']:.2%} | {d['word_SRR']:.1%} | {d['word_MRL_max']:.0f} | {d['token_SRR']:.1%} | {d['length_mean']:.1f} | {d['forward_mean']:.1f} | {d['ast_parseable_n']}/{d['code_n']} |")
            else:lines.append(f'| {condition} | {group} | {len(rr)} | 0 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |')
        stats['conditions'][condition]=state
        if state['error']:lines += ['',f"{condition}失败原因：`{state['error']}`。",'']
    if stats['completed_diagnostics']==32 and stats['completed_calls']==36 and all(d['status']=='complete' and d['same_seed_equal'] and d['direct_native_equal'] for d in stats['conditions'].values()):stats['status']='complete'
    lines[2:2]=[f"状态：{stats['status']}，诊断输出{stats['completed_diagnostics']}/32，总调用{stats['completed_calls']}/36。",'']
    if stats['status']=='complete':
        lines[4:4]=['## 完成后的发现','',
            '两后端各16条全部保存，原生直接/观测及同seed检查均通过，所有seconds为null。逐题复核三道简单算术，两后端均给出-208、42、6；两个简单摘要也生成了可读相关内容。这只涉及固定控制题，不是完整任务准确率。','',
            '本批未见此前Mini2.1原生本地运行中很长的相邻词循环：两后端、两题组的Word MRL最大值均为2；但相邻重复没有完全消失。历史8题Word SRR分别为SDPA 2/8、eager 1/8。Token SRR可达8/8，但MRL仍为2、ARR约0.57%，不能把正常数字、标点或代码格式复用全部称作退化。','',
            '简单代码固定AST规则：SDPA 2/3、eager 3/3；历史代码分别1/4、2/4，不是执行通过率。SDPA的square输出可见return x * x，但围栏写成“``` square”，固定提取规则因此无法解析；历史代码仍有语法、截断与围栏问题。摘要还保留“Borneorneo”等词形损坏，语义忠实度未评分。','',
            '原生长度边界需披露：SDPA历史代码有一条有效长度526，超过请求L512，来源于原生早停返回分支与块取整；保留原文和IDs，未人为裁切。历史代码达到或超过512的数量为SDPA 2/4、eager 3/4，不能一律把这些样本当作完整任务结果。','',
            '**本轮说明这份Mini2.0本地原生运行并非普遍输出乱码，但仍有局部重复、词形与代码问题。由于模型、原生编辑/步数语义、依赖和设备不同，不能据此推断Mini2.0整体优于Mini2.1，也没有证明统一机制。**','']
    for p in sorted((out/'figures').glob('*.png')):lines += ['',f'![Mini2.0原生后端诊断](figures/{p.name})','']
    lines+=['','## 解释边界','','AST可解析或有函数体都不是功能正确率，未执行代码。算术和摘要须看原文，不以少重复代替正确。两后端的浮点数值与输出可能不同；Forward是实际模型调用次数，非时延指标。','',
            'Mini2.0原生log遮罩经当前依赖后保留0/-inf屏蔽语义（CPU合成测试）；早停分支可能含提示词，已保留native_output_ids并提取正文，不将提示词计为生成重复。CPU测试不是完整权重推理。','',
            '每组仅8题且为固定诊断控制。0/8只能称本批未检出，二项单侧95%上界约31.23%。不合并Token/Word，也不据此做模型排名。','','## 原文输出','']
    samples=[json.loads(s) for s in (ROOT/'data/our_study/mini_environment/samples.jsonl').read_text().splitlines()]
    for sample in samples:
        lines += [f"### {sample['id']}",'','输入：','', '> '+sample['prompt'].replace('\n','\n> '),'']
        for condition in CONDITIONS:
            row=cases[condition].get(sample['id'])
            lines += [f'**{condition}**','', '> '+row['text'].replace('\n','\n> ') if row else 'N/A（尚未保存）。','']
    (out/'statistics.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2)+'\n')
    (out/'MINI20_A800_REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:stats[k] for k in ['status','completed_diagnostics','completed_calls']},ensure_ascii=False))


if __name__=='__main__':main()
