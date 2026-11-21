"""Audit finished full-suffix conditions and compare against the frozen previous experiment."""
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT=Path('/root/likeda')
OLD=ROOT/'visual_prefix_20261117'
W=ROOT/'visual_suffix_20261119'
sys.path.insert(0,str(OLD))
from vendor_content_metrics import content_metrics


def sha(data):
    return hashlib.sha256(data).hexdigest()


def audit(task,condition):
    out=W/'results'/task/condition
    execution=json.loads((out/'execution.json').read_text())
    marker=json.loads((out/'generation_complete.json').read_text())
    analysis=json.loads((out/'repetition_analysis.json').read_text())
    docs=json.loads((OLD/'data'/task/'manifest.json').read_text())
    assert execution['visibility']=='full_suffix'
    assert execution['extra_gpu_validation']==0 and execution['condition']['block']==32
    assert marker['n']==analysis['n']==analysis['expected_n']==docs['n']
    responses=[json.loads(x) for x in (out/'responses.jsonl').read_text().splitlines()]
    assert [str(r['pid']) for r in responses]==docs['ids']
    for r in responses:
        blob=(out/'samples'/f"{r['pid']}.json.gz").read_bytes()
        x=json.loads(gzip.decompress(blob))
        assert sha(blob)==analysis['sources'][str(r['pid'])]
        assert x['ids']==r['ids'] and x['full_ids']==r['full_ids'] and x['nfe']==r['nfe']
        assert len(x['trace'])==x['nfe'] and 0<x['nfe']<=x['condition']['length']
        assert all(e['visible_end']==x['condition']['length'] for e in x['trace'])
        assert all(e['position'] in range(e['block_start'],e['block_end']) for e in x['trace'])
        assert len({e['position'] for e in x['trace']})==x['nfe']
    return responses,analysis


def main():
    previous=json.loads((W/'reference_hashes.json').read_text())
    rows=[]
    for task in ('llavabench','scienceqa'):
        for cond in ('block32_nocache','block32_prefix'):
            prior=(W/'reference'/f'{task}_{cond}.jsonl').read_bytes()
            assert sha(prior)==previous[f'{task}_{cond}.jsonl']
            old=[json.loads(line) for line in prior.splitlines()]
            new,metrics=audit(task,cond)
            assert [str(x['pid']) for x in old]==[str(x['pid']) for x in new]
            for a,b in zip(old,new,strict=True):
                assert (a['input_image_sha256'],a['prompt_sha256'])==(b['input_image_sha256'],b['prompt_sha256'])
            flags=[(content_metrics(a['text']),content_metrics(b['text'])) for a,b in zip(old,new,strict=True)]
            paired={}
            for metric in ('R1','R2','R3'):
                paired[metric]=dict(old_positive=sum(a[metric] for a,b in flags),
                    new_positive=sum(b[metric] for a,b in flags),
                    positive_to_negative=sum(a[metric] and not b[metric] for a,b in flags),
                    negative_to_positive=sum(not a[metric] and b[metric] for a,b in flags))
            eos_at_31=sum(bool(r['eos_found']) and r['eos_position']==31 for r in new)
            rows.append(dict(task=task,condition=cond,n=len(new),paired=paired,eos_at_first_block_end=eos_at_31,
                mean_tokens=metrics['mean_tokens'],mean_nfe=metrics['actual_nfe']/metrics['n'],
                raw_token=metrics['raw_token'],paper_layout_filtered_token=metrics['paper_layout_filtered_token'],
                eos_count=metrics['eos_count'],length_limit_count=metrics['length_limit_count']))
    result=dict(conditions=rows,source_code_visibility='full_suffix',
                compare='frozen prior prefix_current, identical input/seed/sampler/EOS budget',
                interpretation='paired outcome; model-correctness and semantic quality deferred',
                all_fixed_ids_and_source_hashes_verified=True)
    temp=W/'analysis.json.tmp';temp.write_text(json.dumps(result,indent=2));temp.replace(W/'analysis.json')
    lines=['# 未来 MASK 可见的 B32 对照实验','',
        '本实验使用原始题目与模型，当前块可见全部未来 MASK。旧对照只看前缀与当前块。','',
        '|数据集|缓存|样本|原 R3|可见未来 MASK R3|阳转阴 / 阴转阳|EOS 在位置31|平均 Token / NFE|',
        '|---|---|---:|---:|---:|---|---:|---|']
    for r in rows:
        pair=r['paired']['R3']
        lines.append(f"|{r['task']}|{r['condition']}|{r['n']}|{pair['old_positive']}|{pair['new_positive']}|"
            f"{pair['positive_to_negative']} / {pair['negative_to_positive']}|{r['eos_at_first_block_end']}|"
            f"{r['mean_tokens']:.2f} / {r['mean_nfe']:.2f}|")
    lines.extend(['','ScienceQA L256，LLaVA-Bench L512。题目、模型、停止规则与预算沿用原实验。'
        '同题 R3 统计须结合输出长度，正确性和视觉质量待评。实验使用 Prefix Cache 适配，'
        '对照中的特征可见范围与仓库原生 forward 一致，缓存路径及采样实现有独立适配。'])
    tmp=W/'REPORT.md.tmp';tmp.write_text('\n'.join(lines)+'\n');tmp.replace(W/'REPORT.md')
    print('SUFFIX_ANALYSIS_COMPLETE',flush=True)


if __name__=='__main__':
    while True:
        state=json.loads((W/'state.json').read_text())
        if state['fatal']:
            print('SUFFIX_ANALYSIS_BLOCKED_PRESERVED_FAILURE',flush=True)
            break
        if state['stage']=='complete':
            main()
            break
        time.sleep(15)
