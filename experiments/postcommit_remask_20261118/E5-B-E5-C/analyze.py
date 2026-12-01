"""Build report tables from frozen E5-B archives and verified GPU output."""
from collections import Counter, defaultdict
import csv
import hashlib
import html
import json
from statistics import mean
import sys

from freeze import BASE, HERE, IMAGES, e1, detect, sha

sys.path.insert(0, str(BASE/'E5-A'))
from prediction import signature

EVIDENCE=HERE/'evidence_retry1'
KINDS=('R1','R2','Partial_R3','Sentence_R3')
SELECTORS=('risk-only','JS-only','risk+JS','risk+attention','low-confidence','random')


def read(path):
    return json.loads(path.read_bytes())


def write_json(name,data):
    (HERE/name).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def table(name,fields,rows):
    with (HERE/(name+'.csv')).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key:json.dumps(value,ensure_ascii=False) if isinstance(value,(dict,list)) else value
                             for key,value in row.items()})


def mdtable(headers,rows):
    def row(items):
        return '| '+' | '.join(str(item) for item in items)+' |'
    return '\n'.join([row(headers),row(['---']*len(headers)),*(row(r) for r in rows)])+'\n'


def fmt(value):
    return '未测' if value is None else f'{value:.5g}'


def candidate_row(score,key,case,frame,planned,final):
    pos=score['pos']
    risk=score['risk_kinds']
    v0=score['views']['V0']
    v1=score['views']['V1']
    row=dict(**key,pos=pos,risk_kinds=risk,delta_repeat=score['delta_repeat'],
             js_view=v1['js_vs_v0'],top1_flip=v1['top1_flip'],confidence=v0['p_top1'])
    row['eventual']=sorted({e['kind'] for e in final if pos in e['first']+e['second']})
    row['committed_now']=sorted({e['kind'] for e in planned if pos in e['first']+e['second']})
    values=[a['future_enrichment'] for a in frame['attention']
            if a['view']=='V0' and a['layer']==24 and a['pos']==pos and a['future_enrichment'] is not None]
    row['future_enrichment_L24']=mean(values) if values else None
    row['random_key']=hashlib.sha256(f'E5B-fixed-v1:{case}:{frame["forward"]}:{pos}'.encode()).hexdigest()
    return row


def compare(candidates,final_positive,first_event):
    results=[]
    for kind in (*KINDS,'any'):
        def flagged(kinds):
            return bool(kinds) if kind=='any' else kind in kinds
        for selector in SELECTORS:
            supported=selector in ('risk-only','low-confidence','random') or any(
                r['js_view'] is not None for rows in candidates.values() for r in rows)
            selected=[]
            for rows in candidates.values():
                if not supported:
                    continue
                eligible=rows
                if selector in ('risk-only','risk+JS','risk+attention'):
                    eligible=[r for r in rows if flagged(r['risk_kinds'])]
                if selector=='risk+attention':
                    eligible=[r for r in eligible if r['future_enrichment_L24'] is not None]
                if not eligible:
                    continue
                rank={
                    'risk-only':lambda r:r['pos'],
                    'JS-only':lambda r:-r['js_view'],
                    'risk+JS':lambda r:-r['js_view'],
                    'risk+attention':lambda r:-r['future_enrichment_L24'],
                    'low-confidence':lambda r:r['confidence'],
                    'random':lambda r:r['random_key'],
                }[selector]
                selected.append(min(eligible,key=lambda r:(rank(r),r['pos'])))
            calls={r['case'] for r in selected}
            positives={case for case,tags in final_positive.items() if flagged(tags)}
            negatives=set(final_positive)-positives
            tp=len(calls&positives)
            fp=len(calls&negatives)
            positive_hits=[r for r in selected if flagged(r['eventual'])]
            by_request=defaultdict(list)
            for row in selected:
                by_request[row['case']].append(flagged(row['eventual']))
            lead=[]
            for case in calls&positives:
                relevant=[t for label,t in first_event[case].items() if kind=='any' or label==kind]
                alarms=[r['forward'] for r in positive_hits if r['case']==case]
                if relevant and alarms:
                    lead.append(min(relevant)-min(alarms))
            probes=(len(candidates) if selector in ('risk+JS','JS-only') else 0) if supported else None
            results.append(dict(kind=kind,selector=selector,status='measured' if supported else 'unmeasured',
                requests=len(final_positive),positive=len(positives),
                negative=len(negatives),alerted=len(calls) if supported else None,
                tp=tp if supported else None,fp=fp if supported else None,
                precision=tp/len(calls) if calls else None,
                recall=tp/len(positives) if supported and positives else None,
                fpr=fp/len(negatives) if supported and negatives else None,
                selected=len(selected) if supported else None,eventual=len(positive_hits) if supported else None,
                committed_now=sum(flagged(r['committed_now']) for r in selected) if supported else None,
                request_macro_token_hit=mean(map(mean,by_request.values())) if by_request else None,
                positive_lead_requests=sum(n>0 for n in lead) if supported else None,max_lead=max(lead,default=None),
                mean_candidates_per_request=len(selected)/len(final_positive) if supported and final_positive else None,
                extra_probe_forwards=probes))
    return results


def gpu_evidence():
    if not (EVIDENCE/'remote_hashes.json').exists():
        return {},{},{}
    for name,expected in read(EVIDENCE/'remote_hashes.json').items():
        assert sha(EVIDENCE/name)==expected,name
    cases={p.stem:read(p) for p in (EVIDENCE/'run').glob('*.json')
           if p.stem not in ('complete','attention_validation')}
    validation=EVIDENCE/'run'/'attention_validation.json'
    return cases,read(validation) if validation.exists() else {},read(EVIDENCE/'launcher_state.json')


def main():
    cfg=read(HERE/'input.json')
    gpu,validation,status=gpu_evidence()
    complete=status.get('stage')=='complete' and len(gpu)==len(cfg['states'])
    tk=e1.Tokenizer.from_file(str(e1.TOKENIZER))
    special={i for i,t in tk.get_added_tokens_decoder().items() if t.special}|{e1.MASK,e1.EOS,126081,126080,126346,126347}
    state_rows=[]
    distributions=[]
    attention=[]
    event_rows=[]
    risk_rows=[]
    controls=[]
    candidates={}
    known_final={}
    first_event={}
    review=[]
    eos_recovered=0
    for record in cfg['eos']:
        if record['method']!='vanilla_b32' or record['case'] not in gpu:
            continue
        evidence=next((r for r in gpu[record['case']]['eos_v0']
                       if r['pos']==record['position']-1 and r['forward']==record['forward']),None)
        if evidence:
            record['raw_logit']=evidence['raw_logit']
            record['replay_probability']=evidence['probability']
            eos_recovered+=1
    for case, s in cfg['states'].items():
        final,invalid=detect(tk,s['ids'],special)
        kinds=sorted({e['kind'] for e in final})
        results={r['forward']:r for r in gpu.get(case,{}).get('states',[])}
        assert not results or set(results)=={1,8,9,16,17,24,25,32}
        known_final[case]=kinds
        first_event[case]={}
        final_keys={signature(x) for x in final}
        for frame in s['trace']:
            detected,_=detect(tk,frame['after'],special)
            for e in detected:
                if signature(e) in final_keys:
                    first_event[case].setdefault(e['kind'],frame['forward'])
        for row in s['trace']:
            if (row['forward']-1)%8+1 not in (1,8):
                continue
            f=row['forward']
            key=dict(case=case,forward=f,block=row['block']+1)
            branch=results.get(f)
            state_rows.append(dict(**key,image=s['image'],prompt=s['prompt'],stratum=s['stratum'],g0=s['g0'],
                 current_masks=row['before'][row['block']*32:(row['block']+1)*32].count(e1.MASK),
                 positions=row['positions'],ids=row['proposed'],source=s['source'],source_sha256=s['source_sha256'],
                 state_sha256=hashlib.sha256(json.dumps(row['before'],separators=(',',':')).encode()).hexdigest(),
                 status='measured' if branch else 'unmeasured'))
            if branch is None:
                before,rejected_before=detect(tk,row['before'],special)
                after,rejected_after=detect(tk,row['after'],special)
                already={signature(e) for e in before}
                planned=[e for e in after if signature(e) not in already]
                for phase,events,rejected in (('D0',before,rejected_before),('D1',None,None),('D2',planned,rejected_after)):
                    event_rows.append(dict(**key,phase=phase,events=events,invalid_chunks=rejected,
                                           provenance='archived_commits' if events is not None else 'unmeasured'))
                sample=[]
                for pos,confidence in zip(row['positions'],row['confidence'],strict=True):
                    now=sorted({e['kind'] for e in planned if pos in e['first']+e['second']})
                    eventual=sorted({e['kind'] for e in final if pos in e['first']+e['second']})
                    sample.append(dict(**key,pos=pos,risk_kinds=now,committed_now=now,eventual=eventual,
                        confidence=confidence,js_view=None,delta_repeat=None,top1_flip=None,
                        future_enrichment_L24=None,high_sensitivity=None,random_key=hashlib.sha256(
                            f'E5B-fixed-v1:{case}:{f}:{pos}'.encode()).hexdigest()))
                risk_rows.extend(sample)
                candidates[case,f]=sample
                continue
            assert branch['positions']==row['positions'] and branch['pre_state']==row['before']
            assert branch['confidence_delta']<.003
            assert len(branch['scores'])==4
            for field in ('D0','D1','D2'):
                event_rows.append(dict(**key,phase=field,events=branch['events'][field],
                                      invalid_chunks=branch['events']['roundtrip_invalid'][int(field[1])],
                                      provenance='fixed_state_view_replay'))
            sample=[candidate_row(score,key,case,branch,branch['events']['D2'],final) for score in branch['scores']]
            for rank, candidate in enumerate(sorted(sample,key=lambda r:(-r['js_view'],r['pos']))):
                candidate['high_sensitivity']=rank<2
            risk_rows.extend(sample)
            candidates[case,f]=sample
            for score in branch['scores']:
                for view,metrics in score['views'].items():
                    distributions.append(dict(**key,pos=score['pos'],view=view,risk_kinds=score['risk_kinds'],
                            delta_repeat=score['delta_repeat'] if view=='V1' else None,
                            historical_forward=branch['history_forward'] if view in ('V2','V3') else None,
                            historical_state_sha256=branch['history_state_sha256'] if view in ('V2','V3') else None,**metrics))
            attention.extend(dict(**key,**a) for a in branch['attention'])
        controls.append(dict(case=case,image=s['image'],stratum=s['stratum'],events=kinds,
                             unmapped_final_chunks=invalid,measured_states=len(results),
                             risk_candidates=sum(bool(r['risk_kinds']) for r in risk_rows if r['case']==case)))
        review.append((case,s,final,results))
    output_tables=[
        ('e5b_fixed_states','case forward block image prompt stratum g0 current_masks positions ids source source_sha256 state_sha256 status',state_rows),
        ('e5b_repetition_risk','case forward block phase events invalid_chunks provenance',event_rows),
        ('e5b_view_sensitivity','case forward block pos risk_kinds delta_repeat js_view top1_flip confidence eventual committed_now future_enrichment_L24 random_key high_sensitivity',risk_rows),
        ('e5b_attention_features','case forward block view pos layer head query_rows key_rows visible_keys future_keys future_mass future_density future_enrichment cross_copy_keys cross_copy_mass cross_copy_enrichment image_mass',attention),
        ('e5b_negative_controls','case image stratum events unmapped_final_chunks measured_states risk_candidates',controls),
        ('e5b_repair_candidates','case forward position selected_by K status',[]),
        ('e5b_eos_records','method case position forward argmax_probability rank raw_logit first_eos_committed_forward forwards_after_first_eos source source_sha256 replay_probability',cfg['eos']),
    ]
    columns='case forward block pos view risk_kinds delta_repeat historical_forward historical_state_sha256 v0_candidate_id v0_candidate_probability raw_candidate_logit v0_candidate_rank original_token_id p_original_token top1 p_top1 margin entropy_nats js_vs_v0 kl_v0_to_view top1_flip'
    output_tables.extend([
        ('e5b_visibility_effects',columns,[r for r in distributions if r['view'] in ('V0','V1')]),
        ('e5b_cache_staleness',columns,[r for r in distributions if r['view'] in ('V2','V3')]),
    ])
    comps=compare(candidates,known_final,first_event)
    output_tables.append(('e5b_metric_comparison',list(comps[0]),comps))
    for name,fields,rows in output_tables:
        table(name,fields.split() if isinstance(fields,str) else fields,rows)
    frozen_counts=Counter(k for row in controls for k in row['events'])
    assert frozen_counts['Sentence_R3']==0
    decision='固定 B32 面板整句 R3 阳性为 0/15，未达到独立正例覆盖条件'
    (HERE/'e5b_repair_results.jsonl').write_text(json.dumps({'record_type':'stage_status','stage':'E5-B3',
                                                           'status':'not_run','reason':decision},ensure_ascii=False)+'\n')
    failed_gate=None
    if status.get('stage')=='failed_preserved' and not gpu:
        worker_log=EVIDENCE/'worker.log'
        if worker_log.is_file():
            last_line=worker_log.read_text().splitlines()[-1]
            if 'archive confidence' in last_line:
                failed_gate=dict(failed_check='V0 archived commit confidence',limit=.003,
                    stderr=last_line,v0_summary_toggle_logits_equal=True,
                    v0_plan_positions_equal=True,v0_plan_token_ids_equal=True,
                    language_model_forwards={'V0':2,'V1':0,'V2':0,'V3':0},
                    peak_reserved_mib=None,forward_seconds=None)
    write_json('e5b_attention_validation.json',dict(execution=status,complete=complete,
        measurement=validation,states_measured=sum(r['status']=='measured' for r in state_rows),states_planned=len(state_rows),
        frozen_layers=cfg['policy']['layers'],observed_attention_rows=len(attention),failed_gate=failed_gate))
    csv.field_size_limit(16*1024*1024)
    for name,_,rows in output_tables:
        assert sum(1 for _ in csv.reader((HERE/(name+'.csv')).open()))==len(rows)+1,name
    write_reports(cfg,gpu,status,complete,decision,frozen_counts,eos_recovered,distributions,risk_rows,attention,comps)
    write_review(tk,review)
    paths=sorted(p for p in HERE.glob('e5*') if p.is_file() and p.name!='e5b_manifest.json')
    initial=HERE/'evidence_initial'/'remote_hashes.json'
    weights=EVIDENCE/'weight_verification.json'
    write_json('e5b_manifest.json',dict(input_sha256=sha(HERE/'input.json'),policy=cfg['policy'],
        sources=cfg['source_lock'],statuses={'B0':'archive_audited','B1':'complete' if complete else 'partial_or_blocked',
        'B2':'primary_gate_unmet','B3':'not_run','C':'not_run'},reason=decision,host='server22986',
        evidence={'initial':read(initial) if initial.exists() else {},
                  'retry1':read(EVIDENCE/'remote_hashes.json') if (EVIDENCE/'remote_hashes.json').exists() else {}},
        weights=read(weights) if weights.exists() else None,
        environment={'torch':'2.4.1+cu121','transformers':'4.39.3','cuda':'12.1','precision':'FP16'},
        tables={name:len(rows) for name,_,rows in output_tables},
        output_sha256={p.name:sha(p) for p in paths}))


def write_review(tk,rows):
    parts=['<!doctype html><meta charset="utf-8"><title>E5-B 固定状态案例</title>',
           '<h1>E5-B 固定状态案例</h1><p>历史 B32 输出及检测命中。位置从 0 开始。视觉事实质量未审阅。</p>']
    for case,s,events,results in rows:
        source=IMAGES/s['image']
        parts.append(f'<section><h2>{html.escape(case)}</h2><img src="{html.escape(source.as_uri())}" width="240" loading="lazy" alt="">')
        parts.append(f'<p>{s["stratum"]} · {len(results)}/8 个状态已测</p>')
        ids=s['ids'][:s['ids'].index(e1.EOS)] if e1.EOS in s['ids'] else s['ids']
        parts.append(f'<p>{html.escape(tk.decode(ids))}</p><ul>')
        for e in events:
            parts.append(f'<li>{e["kind"]} <mark>{html.escape(" ".join(e["words"]))}</mark> {e["first"]} · {e["second"]}</li>')
        parts.append('</ul></section>')
    (HERE/'e5b_case_review.html').write_text('\n'.join(parts)+'\n')


def write_reports(cfg,gpu,status,complete,decision,counts,eos_recovered,distributions,risk,attention,comps):
    archived_methods=('vanilla_b32','dllm_cache_b32','prefix_kv_b32','prefix_kv_full_suffix_b32','dual_kv_full_suffix_b32')
    eos_table=[]
    for method in archived_methods:
        rows=[r for r in cfg['eos'] if r['method']==method]
        assert len(rows)==7 and all(r['rank']==1 for r in rows)
        pos=sorted({r['position'] for r in rows})
        fw=sorted({r['forward'] for r in rows})
        aft=sorted({r['forwards_after_first_eos'] for r in rows})
        lo=min(r['argmax_probability'] for r in rows)
        hi=max(r['argmax_probability'] for r in rows)
        eos_table.append((method,len(rows),'/'.join(map(str,pos)),'/'.join(map(str,fw)),
                          '1',f'{lo:.12g}–{hi:.12g}', '/'.join(map(str,aft)),
                          f'{sum(r["raw_logit"] is not None for r in rows)}/{len(rows)}'))
    headers=('B32 方法','独立图像','首 EOS 位置（从 1 开始）','提交该 EOS 的 Forward（从 1 开始）',
             'EOS 排名','归档概率范围','首个 EOS 提交后的 Forward','可验收原始 logit')
    audit_table=mdtable(headers,eos_table)
    eos_text="""# E5-B0 · EOS、位置与缓存语义

## EOS 归档结果

"""+audit_table+"""
35 条归档均通过完整状态链检查。生成区初始 128 个位置均为 MASK 126336。归档 EOS 对应模型 Top-1，且可在对应步的选中位置、提交前后 Token ID 中逐条核对。原生采样器先对 logits 取 argmax，再按置信度选位置，把预测 Token 写入生成区。已核对的生成入口未传入停止字符串或追加后缀。固定生成长度限制了采样窗口，代码未在第 32 或第 128 个位置硬写 EOS 126348。模型预测 EOS 的证据是提交轨迹，原始 logits 在归档中没有保存，概率无法唯一反推 raw logit。逐图位置、时间和 SHA256 见 [EOS 记录](e5b_eos_records.csv)。

后缀不可见 Prefix 在这 7 张图中均于第 1 次 Forward 提交第 32 位置的 EOS，此后仍执行 31 次模型调用。它们属于该诊断入口的完整生成轨迹。按首 EOS 截断后，后 96 个位置不作为自然可见答案计入质量分析。其余四条路径都在第 25 次 Forward 提交第 128 位置的 EOS，之后仍执行 7 次。

## 位置和 KV 审计

"""
    eos_text+=mdtable(('历史路径','真实 Query 范围','真实 Key 范围','缓存与位置'),[
        ('Full-window Vanilla','全输入','全输入','自然预览均可见。绝对位置从 0 开始，RoPE 作用于 Q/K'),
        ('dLLM-Cache','按刷新与选择策略改变','全输入','原有特征缓存路径，采样位置保留全局索引'),
        ('Prefix 后缀不可见','块首 0 到当前块末，块内仅当前块','0 到当前块末','块首写历史前缀 KV，按绝对 offset 计算旋转位置'),
        ('Prefix 后缀可见','块首全输入，块内当前及未来块','全输入','从同一块首状态保留前缀 KV，未来部分刷新'),
        ('Dual 后缀可见','块首全输入，块内仅当前块','全输入','块首保存完整旋转后 K/V，块内更新当前块切片'),
    ])
    eos_text+="""
提示词与图像先由同一扩展入口准备。归档首个例子的展开提示占 2,113 个位置，生成区的绝对位置为 2,113–2,240。各图实际提示长度见 [固定状态表](e5b_fixed_states.csv)。缓存实现将绝对 position IDs 传给 RoPE，并在 SDPA 前拼装或更新 K/V。历史后缀不可见实现没有物理提供未来块 K/V。两种后缀可见路径使用完整 Key 长度。V1 代码保留完整绝对布局，计划只给当前块 Query 的未来块 Key 加遮挡，其他 Query 仍可能传递间接影响。

历史 Query/Key 样本来自 [原始几何](../E5-A-block/geometry.csv) 和 [后缀可见几何](../E5-A-block-full-suffix/geometry.csv)。观察到的 EOS 差异同时涉及可见性、计算路径与自然状态演化。以下游首 EOS 的位置差异单独识别未来 MASK 的因果作用仍缺同状态对照。
"""
    (HERE/'e5b_eos_audit.md').write_text(eos_text)
    panels=[]
    for split in ('original_panel','archive_pool'):
        sample=[r for r in cfg['classifications'] if r['split']==split]
        panels.append(('既有 7 图' if split=='original_panel' else '可用补充轨迹池',len(sample),
                       *[sum(k in r['event_counts'] for r in sample) for k in KINDS],
                       sum(not r['event_counts'] for r in sample)))
    with (HERE/'e5b_negative_controls.csv').open() as stream:
        clean=sum(not json.loads(row['events']) for row in csv.DictReader(stream))
    panels.append(('冻结面板',len(cfg['states']),*[counts[k] for k in KINDS],clean))
    offline_table=mdtable(('样本来源','独立图像','R1','R2','部分句 R3','整句 R3','四类均阴性'),panels)
    attempted=[]
    for run in ('initial','retry1'):
        base=HERE/('evidence_'+run)
        if (base/'launcher_state.json').exists():
            launch=read(base/'launcher_state.json')
            error=next((line for line in reversed((base/'worker.log').read_text().splitlines())
                        if 'AssertionError' in line),'未记录')
            attempted.append((run,launch['card']['index'],launch['stage'],error.replace('|','\\|')))
    attempts_table=mdtable(('尝试','GPU','结束状态','实际失败'),attempted)
    selector_table=mdtable(('目标','选择器','状态','触发请求','Precision','Recall','FPR',
                            '最终事件命中/选中位置','请求宏平均位置命中','提前请求'),[
        (r['kind'],r['selector'],r['status'],'未测' if r['selected'] is None else r['alerted'],
         fmt(r['precision']),fmt(r['recall']),fmt(r['fpr']),
         '未测' if r['selected'] is None else f'{r["eventual"]}/{r["selected"]}',fmt(r['request_macro_token_hit']),
         '未测' if r['positive_lead_requests'] is None else r['positive_lead_requests']) for r in comps])
    nstates=sum(len(r['states']) for r in gpu.values())
    forward_counts=Counter()
    for r in gpu.values():
        forward_counts.update(r['forwards'])
    detail=f'{nstates}/120 状态，{len(distributions)} 行视图预测，{len(attention)} 行注意力观测。'
    log=(EVIDENCE/'worker.log').read_text() if (EVIDENCE/'worker.log').is_file() else ''
    stopped_confidence='archive confidence' in log
    if stopped_confidence and not nstates:
        detail+=' 首个状态中已成功调用 V0 两次，带摘要与不带摘要的 logits 逐值一致，四个提交位置和候选 ID 与归档一致。概率验收随后失败，未进入 V1/V2/V3。初次和重试各 2 次模型 Forward，合计 4 次，均用于资格检查。进程在写入完整计时和峰值显存前退出。'
    report="""# E5-B / E5-C · 上下文视图与选择性 Remasking

**E5-B0 离线轨迹审计完成。E5-B1 数值验收中止。E5-B2 仅完成归档风险诊断。E5-B3 和 E5-C 未启动。**

## E5-B0 · EOS 与缓存语义

"""+audit_table+"""
首次 EOS 的位置和提交时点来自真实轨迹。无后缀 Prefix 的第 32 位置 EOS 由模型预测，历史实现仍继续跑完整 32 次。后缀可见 Prefix 与 Dual 都于第 25 次 Forward 提交第 128 位置的 EOS。这组历史观察同时改变了可见范围和计算路径。原始 EOS logit 缺失，分界原因仍待同状态实测。位置编码和缓存语义详见 [EOS 专项审计](e5b_eos_audit.md)。

## E5-B1 · 固定状态视图反事实

"""+offline_table+"""
类别可重叠。补充例按冻结的哈希规则从归档选定 4 个部分句 R3 阳性和 4 个四类均阴性样本，无新增原生生成。每图固定取四块的块首和末步，合计 120 个状态。位置从原生计划中读取，每状态 4 个候选。

"""+attempts_table+'\n'+detail+"""

初次回放将隐藏状态切片后送入输出层。重试恢复原生完整序列投影，偏差仍为 0.0034544794272666213，高于 0.003 阈值。数值根因未确认，GPU1 已释放。历史 KV 方案从真实块首状态重建，块内 V2 刷新当前块与后缀，V3 只写当前块。由于前置比对失败，缓存重建的本轮 GPU 数值和逐层注意力无可验收结果。空表是缺测。详见 [信号验证](e5b_attention_validation.json)。

## E5-B2 · 可复核的归档风险诊断

"""+selector_table+"""
D0 只读取当前已提交内容。D2 使用归档中的本步提交位置和 ID 重构计划，并比较提交前后的重复结构。D1 需要所有活跃 MASK 的候选，在现有归档中缺测。risk-only 使用 D2，参与最终重复的标签只用于事后评估。D2 与本步事件的重合由定义产生，无法作为预测验证。词和句的计划风险仅检查通过词面和 Token 边界映射的片段。15 张独立图片共 480 个位置。

低置信度和 Random 每状态选一位，风险法可弃权。表中请求触发率和位置精度用于描述选择覆盖，无法直接判断同触发预算下的优劣。Attention 排序、JS、Delta、Top-1 翻转、高低风险×敏感性分层均未测。单次视图诊断的设计要求多做一次 V1 Forward，低成本代理和额外探针的实测延迟都还缺证据。

## E5-B3 / E5-C · 阶段决定

"""+mdtable(('实验','执行状态','依据'),[
        ('E5-B3','未启动',decision+'。固定状态视图也未通过数值验收'),
        ('E5-C','只保留设计','缺少可靠的视图排序、真实 T2M 收益与预算和质量校验'),
    ])+"""
## 统一判断

"""+mdtable(('问题','判断','证据边界'),[
        ('Q1 · Future-MASK 是否改变重复候选的预测','INCONCLUSIVE','自然轨迹的 EOS 差异已证实。同状态 V1 分布未测'),
        ('Q2 · KV 陈旧是否特别关联重复','INCONCLUSIVE','历史 KV 的刷新范围已核查。V2/V3 对固定状态的偏差未测'),
        ('Q3 · JS 加到风险排序是否提供增量','INCONCLUSIVE','归档可算 D2。视图分数未测，整句 R3 阳性 0/15'),
        ('Q4 · Attention 是否解释分布差异','INCONCLUSIVE','观察路径在首个 V0 无数值扰动。跨副本和未来 MASK 对照未完成'),
        ('Q5 · 高分位置是否更适合 Remasking','INCONCLUSIVE','未执行固定 K 和剩余预算的干预'),
        ('Q6 · 是否存在零额外 Forward 的视图代理','INCONCLUSIVE','归档风险可离线计算，缺少代理对照视图敏感性的证据'),
        ('Q7 · 是否足以进入 VSR 验证','NOT_SUPPORTED','当前执行门槛未满足，算法效果未评估'),
    ])+"""
当前关注点是先判定数值差异来自归档与同机原生模型之间，还是来自固定状态构建过程。只有相同状态的 V0/V1 可稳定比对、且面板存在独立的整句 R3 正例时，才可判断 JS 是否有增量价值。原生 P2/P5-V 数据、权重与配置均沿用。

[固定案例图文](e5b_case_review.html) · [逐状态风险和事件](e5b_repetition_risk.csv) · [完整指标对照](e5b_metric_comparison.csv) · [执行清单](e5b_manifest.json) · [VSR 未执行设计](e5c_algorithm.md)
"""
    (HERE/'e5b_report.md').write_text(report)
    (HERE/'e5c_algorithm.md').write_text("""# E5-C · View-aware Selective Remasking（设计，未执行）

状态为未启动。Gate 1 固定状态数值验收失败，Gate 2 缺少独立整句 R3 阳性，因此没有获得固定 K 的 T2M 收益或视觉审阅证据。

1. 用原生 Forward 的已提交上下文和候选计算重复风险。
2. 从已提交的可编辑位置挑选最多 K 个高风险位置。仅在经验证的零额外 Forward 代理可用时用它作排序。
3. 把选中位置重新设为 MASK，并通过原生配额函数分配剩余步骤。保留原 EOS 语义并记录实际 NFE。
4. 对照 Native、同 K Random、同 K 低置信度与同 K Risk-only。相同位置干预复用结果。评价目标重复、全文重复、迁移、EOS、视觉事实和信息完整性。
5. 将双视图版本单列为 `VSR_extra_probe`。逐条计入 V1 额外 Forward 和延迟。B32 与 B128 分开报告。

视觉质量结论需由原图对照的匿名事实审阅支持。当前没有在线干预实测数据。
""")


if __name__=='__main__':
    main()
