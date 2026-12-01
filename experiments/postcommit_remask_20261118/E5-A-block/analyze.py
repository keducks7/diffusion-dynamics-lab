"""Audit outputs and compare native-position attention across the three B32 arms."""
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
RUN = HERE/'evidence/run'
METHODS = {
    'vanilla_b32':'B32 Vanilla',
    'dllm_cache_b32':'B32 dLLM-Cache',
    'prefix_kv_b32':'B32 前缀 KV',
}
REGIONS = ('image','prompt_text','previous_blocks','current_mask','current_committed','future_blocks','self_key')


def read(path):
    return json.loads(path.read_bytes())


def table(headers, rows):
    return '\n'.join(
        '| '+' | '.join(str(item) for item in row)+' |'
        for row in [headers,['---']*len(headers),*rows]
    )


def group_mean(records, field):
    by_case = defaultdict(list)
    for row in records:
        v = row.get(field)
        if v is not None:
            by_case[row['case']].append(v)
    return mean(mean(rows) for rows in by_case.values()) if by_case else None


def numeric(value, scale=1):
    return f'{scale*value:.3f}' if value is not None else '—'


def main():
    evidence=HERE/'evidence'
    hashes=read(evidence/'remote_hashes.json')
    for name,expected in hashes.items():
        assert hashlib.sha256((evidence/name).read_bytes()).hexdigest()==expected,name
    state=read(evidence/'launcher_state.json')
    assert state['stage']=='complete' and state['returncode']==0
    complete=read(RUN/'complete.json')
    config=complete['config']
    assert (config['L'],config['B'],config['S'])==(128,32,32) and config['forced_full_budget']
    assert len(complete['methods'])==3 and all(len(x)==7 for x in complete['methods'].values())
    assert complete['formal_forwards']==3*7*32 and complete['validation_forwards']==96
    rows=[]
    geometry=[]
    eos_by_method={}
    full_outputs={}
    for method,cases in complete['methods'].items():
        folder=RUN/method
        assert read(folder/'gate.json')['pass_ids_nfe_trace']
        eos_by_method[method]={}
        full_outputs[method]={}
        assert {f.name.removesuffix('.json.gz') for f in folder.glob('*.json.gz')}==set(cases)
        for case,expected in cases.items():
            with gzip.open(folder/(case+'.json.gz'),'rt') as stream:data=json.load(stream)
            assert (data['method'],data['case'],data['nfe'])==(method,case,32)
            assert len(data['ids'])==128 and data['ids']==data['trace'][-1]['after'] and 126336 not in data['ids']
            eos_by_method[method][case]=data['first_eos']
            full_outputs[method][case]=data['ids']
            assert len(data['attention'])==expected and len(data['geometry'])==60
            by_call=Counter((r['forward'],r['layer']) for r in data['attention'])
            for call in data['geometry']:
                assert by_call[call['forward'],call['layer']]==32*call['sampled_queries']
                geometry.append(dict(method=method,case=case,**call))
            for row in data['attention']:
                assert abs(sum(row[f'{r}_mass'] for r in REGIONS)-1)<.002
                assert sum(row[f'{r}_keys'] for r in REGIONS)==row['visible_keys']
                if method=='prefix_kv_b32':
                    assert row['future_blocks_keys']==0 and row['future_blocks_mass']==0
                assert row['query']%32 in config['query_offsets']
                rows.append(dict(method=method,case=case,**row))
    assert len({(r['method'],r['case'],r['forward'],r['layer'],r['head'],r['query']) for r in rows})==len(rows)
    for name,records,opener in (
        ('attention.csv.gz',rows,gzip.open),('geometry.csv',geometry,open),
    ):
        with opener(HERE/name,'wt',newline='') as out:
            writer=csv.DictWriter(out,fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)

    cube=defaultdict(dict)
    for row in rows:
        key=tuple(row[k] for k in ('case','block','step','layer','head','query'))
        cube[key][row['method']]=row
    matched=[cell for cell in cube.values() if len(cell)==3 and len({p['query_masked'] for p in cell.values()})==1]
    paired={method:[cell[method] for cell in matched] for method in METHODS}
    paired_blocks={
        method: {block:[r for r in selected if r['block']==block] for block in range(4)}
        for method,selected in paired.items()
    }
    missing_queries=Counter()
    for call in geometry:
        missing_queries[call['method'],call['block']]+=2-call['sampled_queries']
    block_table=[]
    for block in range(4):
        for method in METHODS:
            selected=paired_blocks[method][block]
            block_table.append([
                METHODS[method],block+1,len(selected),len({r['case'] for r in selected}),
                numeric(group_mean(selected,'image_mass'),100),
                numeric(group_mean(selected,'previous_blocks_mass'),100),
                numeric(group_mean(selected,'current_mask_mass'),100),
                numeric(group_mean(selected,'current_committed_mass'),100),
                numeric(group_mean(selected,'future_blocks_mass'),100),
                numeric(group_mean(selected,'previous_blocks_enrichment')),
            ])
    per_layer=[]
    for method,selected in paired.items():
        for layer in config['layers']:
            wanted=[r for r in selected if r['layer']==layer and r['block']>0]
            per_layer.append([METHODS[method],layer,len(wanted),
                              numeric(group_mean(wanted,'image_mass'),100),
                              numeric(group_mean(wanted,'previous_blocks_mass'),100),
                              numeric(group_mean(wanted,'previous_blocks_enrichment'))])
    qk=[]
    for method in METHODS:
        for block in range(4):
            for step in (0,3,7):
                selected=[r for r in geometry if r['method']==method and r['block']==block and r['step']==step]
                qk.append([METHODS[method],block+1,step+1,
                           f"{min(r['query_count'] for r in selected)}–{max(r['query_count'] for r in selected)}",
                           f"{min(r['key_count'] for r in selected)}–{max(r['key_count'] for r in selected)}",
                           sum(r['sampled_queries'] for r in selected),2*len(selected)])
    alignment=[
        [METHODS[method],len({r['case'] for r in rows if r['method']==method}),
         sum(r['method']==method for r in rows),
         ', '.join(f'{position+1}（{count}/{len(eos_by_method[method])} 图）'
                   for position,count in sorted(Counter(
                       pos for pos in eos_by_method[method].values() if pos is not None
                   ).items())),
         sum(full_outputs[method][case]==ids for case,ids in full_outputs['vanilla_b32'].items())]
        for method in METHODS
    ]
    totals = {
        'attention_rows':len(rows),
        'matched_queries_heads':len(matched),
        'per_method':{
            method:{'rows':sum(r['method']==method for r in rows),
                    'cases_with_eos':sum(v is not None for v in eos_by_method[method].values()),
                    'missing_query_layer_positions':{str(block+1):missing_queries[method,block] for block in range(4)},
                    'first_eos_position_zero_based':eos_by_method[method],
                    'paired_mass_pct':{region:100*v if (v:=group_mean(selected,f'{region}_mass')) is not None else None
                                       for region in REGIONS},
                    'paired_previous_mass_pct_blocks_2_to_4':
                        {str(block+1):100*v if (v:=group_mean(paired_blocks[method][block],'previous_blocks_mass')) is not None else None
                         for block in (1,2,3)}}
            for method,selected in paired.items()
        },
        'formal_forwards':complete['formal_forwards'],'observer_validation_forwards':complete['validation_forwards'],
    }
    (HERE/'summary.json').write_text(json.dumps(totals,indent=2,ensure_ascii=False)+'\n')
    report=[
        '# E5-A 扩展 · 分块生成与缓存的注意力对照','',
        '使用同一组 7 张 COCO 图、同一描述提示词、LLaDA-V 固定权重、FP16 以及温度 0。'
        '三组均为 L128、B32、S32，每块 8 次 Forward，每次提交 4 个位置。固定跑完四块，以记录每个块的注意力，另记录首次 EOS。'
        '单块 Vanilla B128 的 E5-A 使用了不同的 Query 选样规则，保留为定性参照。','',
        'Vanilla 和 dLLM-Cache 沿用原生采样器，后者参数为 prompt 刷新 25、生成区刷新 7、transfer ratio 0.25。'
        '前缀 KV 组复用项目已有的 PrefixSampler 注意力实现，接入相同的原生 S32 提交调度。每块首步用可见上下文重建前缀 KV，'
        '同块后续步重用前缀 KV 并重算当前块。未来块不进入该组的输入，所测差异同时包含缓存和可见范围变化。','',
        'B32 Vanilla 和前缀 KV 用实际 SDPA 的 Q/K/Mask 重建 FP32 概率。dLLM-Cache 直接记录乘 V 前的实际权重，并使用原生 q_index 映射回绝对位置。'
        '未计算的 Query 留空，物理上未输入的未来 Key 的权重总量为 0。逐臂固定首图通过采集开关的输出、提交轨迹、NFE 一致性对照。'
        f'运行共 {complete["formal_forwards"]} 次正式 Forward，另有 {complete["validation_forwards"]} 次一致性对照。','',
        table(['条件','图数','逐头注意力行','首个 EOS 的 Token 位次','与 B32 Vanilla 完整序列相同的图数'],alignment),'',
        '前缀 KV 组在 7 张图中均于第 32 个 Token 出现 EOS，因此第 2–4 块是为观测而继续计算的状态。'
        '关于自然停机前的三组可比结论，以下以第 1 块为主。两个全窗口组的首个 EOS 均出现在第 128 个 Token。','',
        '## 主要观察','',
        '- Vanilla 和 dLLM-Cache 在第一块仍对后续三个 MASK 块分配注意力，匹配首块样本的平均总量分别为 9.363% 和 9.473%。前缀 KV 的可见窗口止于当前块，未来块没有可访问 Key。',
        '- 两个全窗口组在第一块分配给图像的注意力总量相近，分别为 41.462% 和 41.014%。前缀 KV 为 44.607%，并把更多权重分给当前块的 MASK 和已提交 Token。去除未来 Key 会改变归一化分母，权重占比的变化同时反映可见范围。',
        '- dLLM-Cache 的局部刷新可只有 32 行 Query，K 仍覆盖完整输入。32 行 Query 的绝对位置取决于刷新选择。第 3 和第 4 块首步的两个预选 Query 均未被重算。前缀 KV 在块内复用时也只有 32 行 Query，全部来自当前块。','',
        '## 分区权重','',
        f'共有 {len(matched):,} 个图像、块、步、层、头和绝对 Query 位置在三组同时出现，且 Query 的 MASK 状态一致。'
        '各指标先在每张图片内部平均，再对可比图片取均值。总量单位为百分比。上一块区域包括所有已完成块。'
        'Enrichment 是区域密度与全可见 Key 平均密度的比值。','',
        table(['条件','块','匹配头×Query','匹配图数','图像 %','之前各块 %','当前 MASK %','当前已提交 %','未来块 %','之前各块 enrichment'],block_table),'',
        '## 分层对照','',
        '以下只统计第 2–4 块。完整逐头分区权重及可访问 Key 数见 [attention.csv.gz](attention.csv.gz)。','',
        table(['条件','层','匹配头×Query','图像 %','之前各块 %','之前各块 enrichment'],per_layer),'',
        '## Q/K 形状','',
        '第 1、4、8 个块内 Forward 的 Q/K 长度范围覆盖全部图片及所选层。缺失的 Query 来自该步骤的缓存计算路径。','',
        table(['条件','块','块内 Forward','Q 长度','K 长度','有效 Query','计划 Query'],qk),'',
        '同一图像在各臂的生成 Token 可能不同。位置及 MASK 状态配对控制了可观测 Query 的差异，剩余差异仍包含不同去噪状态。'
        '这 7 张图用于机制诊断，注意力变化不提供重复率或生成质量的总体估计。','',
    ]
    (HERE/'report.md').write_text('\n'.join(report))
    print(json.dumps(totals,ensure_ascii=False))


if __name__=='__main__':
    main()
