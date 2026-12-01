"""Audit the full-suffix rerun against the frozen B32 comparison."""
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
OLD = HERE.parent/'E5-A-block/evidence'
NAMES = {
    'vanilla_b32': 'Vanilla',
    'dllm_cache_b32': 'dLLM-Cache',
    'prefix_kv_b32': '前缀 KV，后缀不可见',
    'prefix_kv_full_suffix_b32': '前缀 KV，后缀可见',
    'dual_kv_full_suffix_b32': 'Dual Cache，后缀可见',
}
NEW = tuple(NAMES)[-2:]
FULL = tuple(name for name in NAMES if name!='prefix_kv_b32')
REGIONS = ('image','previous_blocks','current_mask','current_committed','future_blocks','prompt_text','self_key')


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect_evidence(folder):
    for name,digest in read(folder/'remote_hashes.json').items():
        assert sha(folder/name)==digest,name
    state=read(folder/'launcher_state.json')
    assert state['stage']=='complete' and state['returncode']==0
    proof=read(folder/'run/complete.json')
    config=proof['config']
    assert (config['L'],config['B'],config['S'])==(128,32,32)
    assert config['forced_full_budget'] and config['snapshots_in_each_block']==[1,4,8]
    assert config['layers']==[0,8,16,24,31] and config['query_offsets']==[8,24]
    return proof


def load(method, folder, proof, calls, cube):
    arm=folder/'run'/method
    assert read(arm/'gate.json')['pass_ids_nfe_trace']
    expected_cases=proof['methods'][method]
    assert len(expected_cases)==7 and {p.name.removesuffix('.json.gz') for p in arm.glob('*.json.gz')}==set(expected_cases)
    eos = {}
    outputs = {}
    for case,expected in expected_cases.items():
        with gzip.open(arm/(case+'.json.gz'),'rt') as stream:
            data=json.load(stream)
        assert (data['method'],data['case'],data['nfe'])==(method,case,32)
        assert len(data['ids'])==128 and len(data['trace'])==32
        assert data['ids']==data['trace'][-1]['after'] and 126336 not in data['ids']
        assert all(row['block']==i//8 and len(row['positions'])==4 for i,row in enumerate(data['trace']))
        assert len(data['attention'])==expected and len(data['geometry'])==60
        first_eos=data['ids'].index(126348) if 126348 in data['ids'] else None
        assert first_eos==data['first_eos']
        eos[case]=first_eos+1 if first_eos is not None else None
        outputs[case]=data['ids']
        observed_calls=Counter((r['forward'],r['layer']) for r in data['attention'])
        full_keys=data['geometry'][0]['key_count']
        for call in data['geometry']:
            assert observed_calls[call['forward'],call['layer']]==32*call['sampled_queries']
            if method in NEW:
                expected_queries=full_keys if not call['step'] else (
                    32 if method==NEW[1] else 128-32*call['block'])
                assert call['key_count']==full_keys and call['query_count']==expected_queries
                assert call['sampled_queries']==2
            calls.append(dict(case=case,method=method,**call))
        for row in data['attention']:
            assert abs(sum(row[f'{region}_mass'] for region in REGIONS)-1)<.002
            assert sum(row[f'{region}_keys'] for region in REGIONS)==row['visible_keys']
            expected_future=32*(3-row['block']) if method in FULL else 0
            assert row['future_blocks_keys']==expected_future
            key=(case,row['block'],row['step'],row['layer'],row['head'],row['query'])
            assert method not in cube[key]
            cube[key][method]=row
    return dict(eos=eos,outputs=outputs,rows=sum(expected_cases.values()))


def selected_rows(cube, methods, block, runs):
    def before_eos(method,key):
        eos=runs[method]['eos'][key[0]]
        return eos is None or key[-1]+1 < eos
    return [(key,rows) for key,rows in cube.items()
            if key[1]==block and all(m in rows and before_eos(m,key) for m in methods)
            and len({rows[m]['query_masked'] for m in methods})==1]


def mass(selected, method, region):
    by_case=defaultdict(list)
    for key,rows in selected:
        by_case[key[0]].append(rows[method][region+'_mass'])
    return 100*mean(mean(v) for v in by_case.values()) if by_case else None


def comparisons(cube, methods, blocks, runs):
    rows=[]
    for block in blocks:
        selected=selected_rows(cube,methods,block,runs)
        for method in methods:
            row=dict(method=method,block=block+1,images=len({key[0] for key,_ in selected}),
                     matched_head_queries=len(selected))
            row.update({f'{r}_pct':mass(selected,method,r) for r in REGIONS})
            rows.append(row)
    return rows


def table(headers, rows):
    return '\n'.join('| '+' | '.join(map(str,line))+' |' for line in [headers,['---']*len(headers),*rows])


def fmt(value):
    return f'{value:.2f}' if value is not None else '—'


def eos_text(items):
    counts=Counter(items.values())
    parts=[f'{pos}（{counts[pos]}/{len(items)} 图）' for pos in sorted(p for p in counts if p is not None)]
    if None in counts:
        parts.append(f'未出现（{counts[None]}/{len(items)} 图）')
    return '、'.join(parts)


def main():
    calls=[]
    cube=defaultdict(dict)
    runs={}
    provenance={}
    old=inspect_evidence(OLD)
    for name in NAMES:
        folder=HERE/'evidence'/name if name in NEW else OLD
        proof=inspect_evidence(folder) if name in NEW else old
        if name in NEW:
            assert proof['config']['visibility']=='full_suffix'
            assert proof['formal_forwards']==224 and proof['validation_forwards']==32
            deployment=read(folder/'deployment.json')
            assert deployment['ssh_host']=='server22986' and deployment['method']==name
            source_files=('worker.py','prefix_sampler.py') + (('dual_cache.py',) if name==NEW[1] else ())
            assert all(sha(HERE/file)==deployment['source_sha256'][file] for file in source_files)
            provenance[name]=dict(gpu=deployment['card'],peak_reserved_mib=proof['peak_reserved_MiB'])
        runs[name]=load(name,folder,proof,calls,cube)
    assert all(set(r['eos'])==set(runs[NEW[0]]['eos']) for r in runs.values())
    initial=[row for key,row in cube.items() if key[1:3]==(0,0)]
    assert len(initial)==7*2*5*32
    initial_delta=max(abs(row[NEW[0]][r+'_mass']-row[NEW[1]][r+'_mass'])
                      for row in initial for r in REGIONS)
    assert initial_delta < 1e-6
    first=comparisons(cube,tuple(NAMES),[0],runs)
    blocks=comparisons(cube,FULL,range(4),runs)
    for filename,records in (('first_block.csv',first),('full_suffix_blocks.csv',blocks),('geometry.csv',calls)):
        with (HERE/filename).open('w',newline='') as out:
            writer=csv.DictWriter(out,fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    eos_rows=[[NAMES[name],runs[name]['rows'],eos_text(runs[name]['eos']),
               sum(seq==runs['vanilla_b32']['outputs'][case] for case,seq in runs[name]['outputs'].items())]
              for name in NAMES]
    report=[
        '# E5-A 修正 · 后缀可见的前缀 KV 与 Dual Cache','',
        '上一版的前缀 KV 只看前缀和当前块，7/7 图在第 32 个 Token 出现 EOS。'
        '此次复用原来 7 张 COCO 图、LLaDA-V 权重和提示词，在 server22986 补跑后缀可见的前缀 KV 和 Dual Cache。'
        '两组分别使用 GPU 0 和 GPU 1，三条参考条件来自 A800-80G 归档。','',
        '统一使用 L128、B32、S32、FP16 和温度 0。每块 8 次 Forward，每次提交 4 个位置。'
        '为覆盖四块，固定跑满预算并记录首个 EOS。前缀 KV 在块首构建缓存，后续重算当前块和未来块。'
        'Dual Cache 是 Fast-dLLM v1 双缓存思路的 LLaDA-V 适配，块首刷新整个序列的 KV，块内更新当前块并复用前缀和未来块的 KV。'
        '两组 Key 均覆盖完整输入。逐头权重用实际 SDPA 的 Q/K 和掩码重建。'
        f'两组固定首图通过采集开关一致性检查。首次 Forward 的分区权重最大绝对差为 {initial_delta:.3g}。'
        '共新增 448 次正式 Forward 和 64 次一致性检查。 [Fast-dLLM v1 实现](https://github.com/NVlabs/Fast-dLLM/blob/main/v1/llada/generate.py)','',
        '## EOS 与输出','',
        table(['条件','逐头注意力行','首个 EOS 的 Token 位次','与 Vanilla 完整序列相同的图数'],eos_rows),'',
        '## 第一块注意力对照','',
        '按图片、块内 Forward、层、Head、绝对 Query 位置和 Query 的 MASK 状态配对。'
        '仅统计各组首个 EOS 之前的 Query 位置。每张图内平均后再对图片平均。','',
        table(['条件','图数','共同头×Query','图像 %','当前 MASK %','当前已提交 %','未来块 %'],
              [[NAMES[r['method']],r['images'],r['matched_head_queries'],fmt(r['image_pct']),
                fmt(r['current_mask_pct']),fmt(r['current_committed_pct']),fmt(r['future_blocks_pct'])] for r in first]),'',
        '## 后缀可见条件的四块对照','',
        table(['块','条件','图数','共同头×Query','图像 %','之前各块 %','未来块 %'],
              [[r['block'],NAMES[r['method']],r['images'],r['matched_head_queries'],
                fmt(r['image_pct']),fmt(r['previous_blocks_pct']),fmt(r['future_blocks_pct'])] for r in blocks]),'',
        '两组在块首都计算完整输入。块内复用时，前缀 KV 在四个块分别重算 128、96、64、32 行 Query，'
        'Dual Cache 每块重算当前块的 32 行，两组 Key 数相同。权重比较同时受各组生成内容和去噪状态影响。'
        '结论限于这 7 张图的 EOS 与注意力分布。','',
        '[首块配对表](first_block.csv) · [四块配对表](full_suffix_blocks.csv) · [Q/K 覆盖](geometry.csv)',
    ]
    (HERE/'report.md').write_text('\n'.join(report)+'\n')
    summary=dict(provenance=provenance,first_forward_prefix_dual_max_mass_delta=initial_delta,
                 eos={name:r['eos'] for name,r in runs.items()},first=first,blocks=blocks,
                 new_attention_rows=sum(runs[m]['rows'] for m in NEW))
    (HERE/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:summary[k] for k in ('provenance','new_attention_rows','eos','first')},ensure_ascii=False))


if __name__=='__main__':
    main()
