"""Incremental evidence reports; incomplete runs never become completed findings."""
import json,sys,statistics,random
from pathlib import Path
from collections import defaultdict,Counter
from common import temporal
P=Path('/root/lkd/dLLM-dVLM-Phenomena')
def mean(a):
    a=list(a);return statistics.mean(a) if a else None
def fmt(x):return 'N/A' if x is None else f'{x:.4f}'
def readlines(p):
    result=[]
    for s in p.read_text().splitlines():
        try:result.append(json.loads(s))
        except json.JSONDecodeError:pass
    return result
def ci(d):
    if not d:return 'N/A'
    rng=random.Random(0);b=sorted(mean(rng.choices(d,k=len(d))) for _ in range(1000));return f'{mean(d):.4f} [{b[24]:.4f},{b[974]:.4f}]'
def p2():
    r=P/'outputs/p2';lines=['# P2 CoTA 在少步并行解码下的有效性','', '状态以 complete.json 与 gate20/gate100 为准；部分结果仅供进度检查，不构成正式结论。','', 'L=128/B=128；Steps32/64/128；seed0；固定100张COCO，先20张全配置验证。原生 top-k 支持每步4/2/1个Token；未修改采样器。CoTA采用released gated+CTEV，CoTA++采用CTAR+DAR+CTEV；具体参数见每组 native/run_meta.json。','', '所有生成均与无轨迹原生调用逐ID、NFE比对。耗时使用无轨迹调用，轨迹开销单列。刷新事件是逐层 adaptive refresh_index 返回值；q_proj token总数包含完整、部分刷新及重投影，不把它等同NFE或全部缓存刷新。','', '|阶段|方法|Steps|n|R1率|R2率|R3率|Distinct2|长度|EOS率|NFE|原生秒|轨迹秒|adaptive事件/样本|q token/样本|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    if (r/'orchestration_changes.json').exists():lines+=['','并行调度记录：','```json',(r/'orchestration_changes.json').read_text()[:3000],'```','多GPU并行后的耗时只表示当时运行条件下的成本，不作为严格受控的单卡速度比较；优先对照NFE与query计算量。','']
    lines+=['','首次重复定位以最终EOS之前的正文位置为范围，报告从原始逐步轨迹重新计算；不将缓冲区EOS后的填充视为正文重复，不改写原始Token/轨迹或原生输出。','']
    groups={};cases=[]
    for phase in ['n20','n100']:
        for d in sorted((r/phase).glob('*')) if (r/phase).exists() else []:
            rows=[json.loads(f.read_text()) for f in sorted((d/'traces').glob('*.json'))]
            if not rows:continue
            for x in rows:x['temporal']=temporal(x['metrics'],x['trace'],126336)
            groups[(phase,rows[0]['method'],rows[0]['steps'])]=rows
            m=lambda k:mean([x['metrics'][k] for x in rows])
            values=[phase,rows[0]['method'],rows[0]['steps'],len(rows),fmt(m('R1')),fmt(m('R2')),fmt(m('R3')),fmt(mean(x['metrics']['distinct']['2'] for x in rows if x['metrics']['distinct']['2'] is not None)),fmt(m('effective_length')),fmt(mean(x['metrics']['termination']['eos'] for x in rows)),fmt(mean(x['nfe'] for x in rows)),fmt(mean(x['reference_seconds'] for x in rows)),fmt(mean(x['traced_seconds'] for x in rows)),fmt(mean(len(x['refresh']) for x in rows)),fmt(mean(sum(y['query_tokens'] for y in x['projections']) for x in rows))]
            lines.append('|'+'|'.join(map(str,values))+'|')
            for x in rows:
                if x['metrics']['R1'] or x['metrics']['R2'] or x['metrics']['R3']:cases.append((d,x))
    lines+=['','## 配对变化','同图相减；95%区间为样本级配对bootstrap，不跨阶段合并。','']
    for (phase,method,steps),rows in groups.items():
        if method=='Vanilla':continue
        base={x['sample_index']:x for x in groups.get((phase,'Vanilla',steps),[])}
        paired=[(x,base[x['sample_index']]) for x in rows if x['sample_index'] in base]
        if paired:lines.append(f'- {phase}/{method}/S{steps} vs Vanilla，配对n={len(paired)}：R1差 {ci([float(x["metrics"]["R1"])-float(y["metrics"]["R1"]) for x,y in paired])}；R2差 {ci([float(x["metrics"]["R2"])-float(y["metrics"]["R2"]) for x,y in paired])}。')
        if paired:lines.append(f'  实际NFE相同 {sum(x["nfe"]==y["nfe"] for x,y in paired)}/{len(paired)}，NFE配对差 {ci([x["nfe"]-y["nfe"] for x,y in paired])}。相同名义Steps保留原生EOS早停；不将NFE不同的配对解释为严格等计算预算。')
        cache={x['sample_index']:x for x in groups.get((phase,'Cache',steps),[])}
        if method in ['CoTA','CoTA++']:
            paired=[(x,cache[x['sample_index']]) for x in rows if x['sample_index'] in cache]
            if paired:lines.append(f'- {phase}/{method}/S{steps} vs Cache，配对n={len(paired)}：R1差 {ci([float(x["metrics"]["R1"])-float(y["metrics"]["R1"]) for x,y in paired])}；原生耗时差 {ci([x["reference_seconds"]-y["reference_seconds"] for x,y in paired])} 秒。')
    lines+=['','## 失败或重复案例','']
    for d,x in cases[:8]:lines += [f'### {d.name} / 图像序号{x["sample_index"]}',x['metrics']['text'][:1800],f'首次观察重复：{x["temporal"]["first_repeat"]}；同一步提交相邻重复对 {sum(z["same_step"] for z in x["temporal"]["adjacent_commit_pairs"])} / {len(x["temporal"]["adjacent_commit_pairs"])}。','']
    lines+=['## 质量与限制','未配置图像描述质量评审；重复率降低不能直接解释为质量提高。EOS、有效长度与真实NFE并列报告。只在相同图像、相同解码参数下计算方法差，不把Vanilla少步重复与Cache增量混为一项。','', '## 下一步机制假说（待证伪）','1. 少步同时提交的重复可能在缓存刷新前已共同形成，因此及时刷新未必足以修复。','2. 局部熵/邻域干预可能对相邻重复更敏感，对长跨度句子回环较弱；须以R2/R3配对证据检验。','3. 需在有质量评审后评估额外计算是否值得，当前只量化成本。']
    dst=P/'reports/P2_COTA_FEWSTEP.md';dst.parent.mkdir(parents=True,exist_ok=True);dst.write_text('\n'.join(lines)+'\n')

def p3():
    r=P/'outputs/p3';lines=['# P3 LLaDA2.1 Editing 与重复生成机制','', '状态：正式结论须以 validation20.passed.json 和 formal164.passed.json 为准；无数据时不填造结果。','', 'L128/B32/seed0；threshold0.70/0.95；On editing_threshold0.5、max_post_steps0/4/8/16；Off editing_threshold1.0。post=0不等于Off。原生steps不控制while预算，严格等NFE的无Editing因果对照尚不受原生API支持；仅报告同样本实际NFE恰好相等的描述性子集，不声称排除了计算混杂。','', '日志只读；每个样本与原生调用逐ID、真实Forward数复核。原生调用耗时与轨迹耗时分列。R1为token相邻重复；R2为2..16 token连续短语循环；R3为去多余空白且不区分大小写的完整句子复现，R3位置基于增量解码字符边界。信号不自动等于语义退化。','', '|模型|阶段|任务|条件|n|R1率|R2率|R3率|长度|EOS|NFE|原生秒|T2T数|','|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    paired_groups={};cases=[]
    for f in sorted(r.glob('startup_attempt*.json')):
        lines+=['',f'启动失败证据 {f.relative_to(P)}：','```json',f.read_text()[:3500],'```','']
    if (r/'repair_history.json').exists():lines+=['','运行修复记录：','```json',(r/'repair_history.json').read_text()[:3500],'```','']
    if (r/'mask_semantics_review.json').exists():lines+=['','Mini2.1正式实验暂停：原生IO与遮罩语义验收未通过，未将其当作可用Editing结果。','```json',(r/'mask_semantics_review.json').read_text()[:3500],'```','']
    diagnostics=r/'attention_diagnostics'
    if diagnostics.exists():
        lines+=['','## 独立注意力兼容诊断','参考 [FlowBlock](https://github.com/Red-EAD/FlowBlock/tree/8f730a2173140792a4324736efdcba27a2bdee75) 的布尔SDPA遮罩处理。用户已允许独立检验；以下不计入正式P3，保留原生失败对照。FlowBlock验证环境为Python3.11/torch2.8.0/transformers4.57.0；当前官方模型接入环境仍单独记录，不能声称两者环境完全相同。未使用FlowBlock波前解码算法。']
        rope_review=diagnostics/'rope_migration_review.json'
        if rope_review.exists():
            rr=json.loads(rope_review.read_text())
            lines += ['RoPE配置迁移异常：检查点声明theta=600000，Transformers5加载后的rope_parameters却是10000。模型实际读取rope_parameters，legacy rope_theta=600000并未生效。隔离分支仅恢复检查点已声明参数，未修改检查点或采样器。','```json',json.dumps({k:v for k,v in rr.items() if 'inv_freq' not in k},ensure_ascii=False,indent=2),'```']
        qualitative=diagnostics/'qualitative_review.json'
        if qualitative.exists():
            q=json.loads(qualitative.read_text());diagnostic_cases=q.pop('tests',[])
            lines += [f"已检查{len(diagnostic_cases)}个固定输入配对案例；UTF-8替换符{sum(x['replacement_character'] for x in diagnostic_cases)}，异常控制字符{sum(x['abnormal_controls'] for x in diagnostic_cases)}，残留mask {sum(x['mask_id_present'] for x in diagnostic_cases)}。字符检查通过不等于语义正常；以下逐例复核优先于自动关键词判定。",'```json',json.dumps(q,ensure_ascii=False,indent=2),'```']
        for gate in sorted(diagnostics.glob('*/io_gate.json')):
            d=json.loads(gate.read_text());env=json.loads((gate.parent/'environment.json').read_text())
            lines += ['',f"诊断 {gate.parent.name}：mode={env['mode']}，GPU={env['gpu']}，完成={d.get('final',False)}，通过={sum(bool(x['passed']) for x in d['samples'])}/{len(d['samples'])}。",'六题为初筛，不能替代逐条输入相关性人工检查及全条件validation20；未通过禁止正式实验。']
            lines += ['此诊断生成参数：`'+json.dumps(d['generation'],ensure_ascii=False)+'`']
            if env.get('checkpoint_rope_restored'):lines += ['此分支恢复检查点RoPE：`'+json.dumps(env['rope_after'],ensure_ascii=False)+'`']
            for x in d['samples']:
                lines += [f"- {x['id']}: passed={x['passed']}，逐ID一致={x['ids_equal']}，NFE一致={x['nfe_equal']}；输出="+json.dumps(x['text'],ensure_ascii=False)]
            lines += ['实际到达attention的mask：`'+json.dumps(d['attention_masks'],ensure_ascii=False)+'`']
            review=gate.parent/'evaluation_review.json'
            if review.exists():lines+=['检查器复核（保留以上原始判定）：`'+review.read_text().replace('\n',' ')+'`']
            case=gate.parent/'code_case_review.json'
            if case.exists():lines+=['逐Token代码退化案例（独立诊断，不能据此作正式统计结论）：','```json',case.read_text(),'```']
    for model in ['mini21','mini20','mini21_compat_diagnostic']:
        for f in [r/model/'blocked.json',r/model/'io_gate.json']:
            if f.exists():lines+=['',f'检查记录 {f.relative_to(P)}：', '```json',f.read_text()[:6000],'```','']
        for phase in ['validation20','formal164']:
            for f in sorted((r/model/phase).glob('*.jsonl')) if (r/model/phase).exists() else []:
                rows=readlines(f)
                for task in ['writing','code','summary']:
                    data=[x for x in rows if x['task']==task]
                    if not data:continue
                    paired_groups[(model,phase,task,f.stem)]=data
                    vals=[model,phase,task,f.stem,len(data),*[fmt(mean(x['metrics'][k] for x in data)) for k in ['R1','R2','R3','effective_length']],fmt(mean(x['metrics']['termination']['eos'] for x in data)),fmt(mean(x['nfe'] for x in data)),fmt(mean(x['reference_seconds'] for x in data)),fmt(mean(sum(len(e['edits']) for e in x['events']) for x in data))]
                    lines.append('|'+'|'.join(map(str,vals))+'|')
                    for x in data:
                        for event in x['events']:
                            if event['edits'] and (any(event['before'].values()) or any(event['editing_only_flags'].values())):cases.append((model,phase,x,event))
    lines+=['','## 配对统计与预算限制','']
    for (model,phase,task,label),rows in paired_groups.items():
        if not label.startswith('on_'):continue
        t=label.split('_')[1];off=paired_groups.get((model,phase,task,'off_'+t),[]);base={x['id']:x for x in off};pairs=[(x,base[x['id']]) for x in rows if x['id'] in base]
        if not pairs:continue
        exact=[(x,y) for x,y in pairs if x['nfe']==y['nfe']]
        lines.append(f'- {model}/{phase}/{task}/{label} vs Off：n={len(pairs)}；R1差 {ci([float(x["metrics"]["R1"])-float(y["metrics"]["R1"]) for x,y in pairs])}；NFE差 {ci([x["nfe"]-y["nfe"] for x,y in pairs])}；恰好同NFE的配对n={len(exact)}（事后子集，仅描述）。')
        aux={x['id']:x for x in paired_groups.get((model,phase,task,'off_'+t+'_p0'),[])}
        matched=[]
        for x in rows:
            choices=[z for z in [base.get(x['id']),aux.get(x['id'])] if z is not None and z['nfe']==x['nfe']]
            if choices:matched.append((x,choices[0]))
        lines.append(f'  合并原生Off post16/post0后，同样本严格同实际NFE的描述性配对n={len(matched)}；R1差 {ci([float(x["metrics"]["R1"])-float(y["metrics"]["R1"]) for x,y in matched])}。未匹配样本不填造等预算结果；后验匹配可能有选择偏差。')
        for kind in ['R1','R2','R3']:
            events=[e for x in rows for e in x['events'] if e['edits'] and not e['eos_truncation']]
            opportunities=[e for e in events if e['before'][kind]];repaired=sum(not e['editing_only_flags'][kind] for e in opportunities)
            clean=[e for e in events if not e['before'][kind]];created=sum(e['editing_only_flags'][kind] for e in clean)
            candidates={(x['id'],e['block'],pos) for x in rows for e in x['events'] for pos in e.get('suspect_'+kind+'_positions',[])}
            touched={(x['id'],e['block'],ed['position']) for x in rows for e in x['events'] for ed in e['edits']}
            lines.append(f'  {kind}：有T2T且编辑前有重复的事件修复 {repaired}/{len(opportunities)}；编辑前无重复事件新增 {created}/{len(clean)}；可疑位置实际被编辑 {len(candidates&touched)}/{len(candidates)}。EOS截断事件单列，不计为内容修复。')
    lines+=['','## 逐Token案例','']
    for model,phase,x,e in cases[:10]:lines += [f'### {model}/{phase}/{x["id"]}/{x["condition"]} forward{e["forward"]}',f'编辑：{json.dumps(e["edits"],ensure_ascii=False)}',f'重复标记：{e["before"]} → {e["after"]}；仅重放T2T：{e["editing_only_flags"]}；EOS截断={e["eos_truncation"]}',x['metrics']['text'][:1200],'']
    lines+=['## 失败归因与质量限制','未触发：可疑位置从未出现在T2T选择集中；编辑失败：发生T2T但相应重复仍存在；范围限制：重复跨越已冻结历史块而原生只编辑当前块。须通过轨迹逐例核对，不能凭最终On/Off差异断言修复。MBPP仅报告语法代理，不执行代码、不声称pass@1；摘要仅ROUGE-L词级代理；WritingPrompts质量仍需人工核查。','', '## 下一步机制假说（非结论）','1. 已冻结历史块的跨块循环可能超出原生Editing作用范围。','2. 高置信度T2T可能将正常token替换为邻近重复；新增率须与mask填充区分。','3. post预算改变的不只是NFE，还改变可用编辑机会；原生API缺少严格等预算控制时，不能将收益单独归因于Editing。']
    dst=P/'reports/P3_EDITING_REPETITION.md';dst.parent.mkdir(parents=True,exist_ok=True);dst.write_text('\n'.join(lines)+'\n')
if __name__=='__main__':p2() if sys.argv[1]=='p2' else p3()
