"""CPU-only reconstruction of matched controls; preserve all original metrics."""
import argparse
import csv
import json
from pathlib import Path
from experiments.our_study.text_repetition.metrics import aggregate

ROOT=Path(__file__).resolve().parents[2]

def summary(rows):
    valid=[r for r in rows if r['content_valid'] and not r['refusal_heuristic']]
    return {'planned_n':100,'completed_n':len(rows),'analyzable_n':len(valid),
        'refusal_n':sum(r['refusal_heuristic'] for r in rows),'invalid_n':sum(not r['content_valid'] for r in rows),
        'analyzable_statistics':aggregate(valid) if valid else None,
        'raw_completed_statistics':aggregate(rows) if rows else None,
        'exact_sentence_repeat_n':sum(bool(r['sentence_level']['repeated_sentences']) for r in valid),
        'actual_forwards_mean':sum(r['actual_forwards'] for r in rows)/len(rows) if rows else None,
        'actual_forwards_range':[min(r['actual_forwards'] for r in rows),max(r['actual_forwards'] for r in rows)] if rows else None}

def pair(left,right):
    a={r['id']:r for r in left};b={r['id']:r for r in right}
    ids=[i for i in sorted(set(a)&set(b)) if all(r['content_valid'] and not r['refusal_heuristic'] for r in [a[i],b[i]])]
    delta=lambda key:sum(b[i][key]-a[i][key] for i in ids)/len(ids) if ids else None
    return {'both_analyzable_n':len(ids),'word_repeat_to_no_repeat_n':sum(a[i]['word_level']['arr']>0 and b[i]['word_level']['arr']==0 for i in ids),
        'word_no_repeat_to_repeat_n':sum(a[i]['word_level']['arr']==0 and b[i]['word_level']['arr']>0 for i in ids),
        'both_word_repeat_n':sum(a[i]['word_level']['arr']>0 and b[i]['word_level']['arr']>0 for i in ids),
        'effective_tokens_mean_delta':delta('effective_token_length'),
        'actual_forwards_mean_delta':delta('actual_forwards')}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',default='reports/controls22938');a=ap.parse_args();out=ROOT/a.out;out.mkdir(parents=True,exist_ok=True)
    reports={};cases=[]
    for name in ['llada_blocks','mini_editing']:
        base=ROOT/'results/controls22938'/name;mp=base/'run_meta.json'
        if not mp.exists():reports[name]={'status':'not_started'};continue
        meta=json.loads(mp.read_text());p=base/'outputs.jsonl'
        rows=[json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []
        obs=[r for r in rows if r['phase']=='observation'];c=meta['config']
        by={condition['name']:[r for r in obs if r['condition']==condition['name']] for condition in c['conditions']}
        for condition,rr in by.items():
            if len(rr)!=len({r['id'] for r in rr}):raise RuntimeError(f'Duplicate observation {name}/{condition}')
            if len(rr)>100:raise RuntimeError('More than preregistered sample size')
        report={'status':meta['status'],'error':meta.get('error'),'torch':meta.get('torch'),'transformers':meta.get('transformers'),
            'gpu_index':c['gpu_index'],'conditions':{condition:summary(rr) for condition,rr in by.items()}}
        if name=='llada_blocks':report['paired']={f'B32_to_B128_S{s}':pair(by[f'b32_s{s}'],by[f'b128_s{s}']) for s in [32,128]}
        else:report['paired']={'editing_on_to_off':pair(by['editing_on'],by['editing_off'])}
        reports[name]=report;cases.extend(obs)
    (out/'statistics.json').write_text(json.dumps(reports,ensure_ascii=False,indent=2)+'\n')
    (out/'all_observation_cases.json').write_text(json.dumps(cases,ensure_ascii=False,indent=2)+'\n')
    with (out/'statistics.csv').open('w',newline='') as f:
        fields=['study','condition','level','completed_n','analyzable_n','ARR_pct','SRR','MRL','Distinct1','Distinct2','seq_rep4','exact_sentence_repeat_n','effective_tokens','early_eos_rate','NFE_mean','refusal_n','invalid_n']
        writer=csv.DictWriter(f,fields);writer.writeheader()
        for name,d in reports.items():
            for condition,s in d.get('conditions',{}).items():
                stat=s['analyzable_statistics']
                for level in ['token_level','word_level']:
                    m=stat[level] if stat else {}
                    writer.writerow(dict(study=name,condition=condition,level=level,completed_n=s['completed_n'],analyzable_n=s['analyzable_n'],
                        ARR_pct=m.get('ARR_mean_pct'),SRR=m.get('SRR'),MRL=m.get('MRL_max'),Distinct1=m.get('distinct_1_mean'),Distinct2=m.get('distinct_2_mean'),
                        seq_rep4=m.get('seq_rep_4_mean'),exact_sentence_repeat_n=s['exact_sentence_repeat_n'],effective_tokens=stat['effective_token_length_mean'] if stat else None,
                        early_eos_rate=stat['early_eos_rate'] if stat else None,NFE_mean=s['actual_forwards_mean'],refusal_n=s['refusal_n'],invalid_n=s['invalid_n']))
    lines=['# 22938同环境匹配对照','',
        '同一批固定100条WritingPrompts，L128、seed0、temperature0、Cache关闭。LLaDA比较块长×步数；Mini固定mask threshold0.95，比较原生editing_threshold0.5与1.0。1.0关闭原生编辑，是原生参数消融，不与Vanilla主结果混池。', '',
        '用户最终安排两组在GPU3串行；GPU2的Dream任务保留。所有观察按条件/id唯一核对，恢复后的verify_resume不计入100观察分母；旧中断及恢复元数据保留。', '',
        '| 对照 | 条件 | 已完成 | 可分析n | Word ARR | Word SRR | Word Distinct2 | Word seq_rep4 | 整句重复样本数 | 有效Token均值 | Forward均值 | 拒答/无效 | 提前EOS |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name,d in reports.items():
        for condition,s in d.get('conditions',{}).items():
            stat=s['analyzable_statistics'];w=stat['word_level'] if stat else None
            vals=[f"{w['ARR_mean_pct']:.2f}%",f"{w['SRR']:.1%}",f"{w['distinct_2_mean']:.3f}",f"{w['seq_rep_4_mean']:.3f}",str(s['exact_sentence_repeat_n']),f"{stat['effective_token_length_mean']:.2f}",f"{s['actual_forwards_mean']:.2f}"] if w else ['N/A']*7
            eos=f"{stat['early_eos_rate']:.1%}" if stat else 'N/A'
            lines.append(f"| {name} | {condition} | {s['completed_n']}/100 | {s['analyzable_n']} | "+' | '.join(vals)+f" | {s['refusal_n']}/{s['invalid_n']} | {eos} |")
    lines+=['','## 配对与状态','']
    for name,d in reports.items():
        lines.append(f"- {name}: {d['status']}; error={d.get('error')}; torch={d.get('torch')}; transformers={d.get('transformers')}; paired={d.get('paired')}")
    lines+=['','## 重复分类与局限','',
        '原CoTA的Token/Word ARR、SRR、MRL、Distinct1/2均原样保留在JSON/CSV。正常数字（例如200、2077、007）可能触发Token相邻重复，不能自动认作退化；不删除这些token来改指标。Word ARR=0也不排除短语或整句循环。', '',
        '整句诊断沿用exact normalized sentence重复（casefold、空白归一、标点分句、至少4词），seq_rep4也可能包含合理措辞复用，需结合原文。不将自动匹配当作语义质量金标准。', '',
        '可分析分母为有正文且未命中预声明拒答启发式的输出，不等于计划100；拒答和结构性无效另列机器统计。未完成/质量验证失败条件不填0。Mini比较必须同时核查有效长度、EOS和实际Forward，不能把短输出造成的低重复率解释为改善。', '',
        '两组各在本服务器同环境内匹配，不能与22648不同PyTorch环境直接混合估计因果效果。只有单seed和长度128；原生接入等价验证不是独立官方完整环境的数值复现。', '',
        '相邻重复0/n仅表示本批未检出。在二项抽样假设下单侧95%上界为1-0.05**(1/n)，0/100约2.95%；不能据此证明总体重复率为零。', '',
        '## 指标排序的原文核查','']
    for name in reports:
        selected=[r for r in cases if (r['model']=='llada')==(name=='llada_blocks')]
        selected=sorted(selected,key=lambda r:r['word_level']['seq_rep_4'],reverse=True)[:3]
        for r in selected:lines.append(f"- {name}/{r['condition']}/{r['id']}: {r['text'][:1300]!r}")
        normal=[r for r in cases if (r['model']=='llada')==(name=='llada_blocks') and r['content_valid'] and not r['refusal_heuristic'] and r['effective_token_length']>=32 and r['word_level']['seq_rep_4']==0 and r['word_level']['arr']==0]
        if normal:
            r=sorted(normal,key=lambda r:(r['condition'],r['id']))[0]
            lines.append(f"- 相邻重复与seq_rep4均未检出的对照原文（不是语义质量金标准） {name}/{r['condition']}/{r['id']}: {r['text'][:1300]!r}")
    if all(d['status']=='complete' for d in reports.values()):
        lines+=['','## 对照图','',
            '![LLaDA块长与步数对照](figures/llada_block_control.png)','',
            '![Mini原生编辑参数对照](figures/mini_editing_control.png)']
    (out/'MATCHED_CONTROLS_REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:v['status'] for k,v in reports.items()}))

if __name__=='__main__':main()
