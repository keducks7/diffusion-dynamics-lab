"""Validate and summarize E5-D evidence without model calls."""
from collections import defaultdict
import csv
import hashlib
import html
import json
from math import sqrt
from pathlib import Path
from statistics import mean, median
import sys

from freeze import BASE, HERE, ROOT, EOS, MASK, e1, read, sha

sys.path.insert(0,str(BASE/'e2b'))
from judgment import assess

RUNTIME=HERE/'evidence'
OUT=RUNTIME/'run'


def get(name,default=None):
    p=OUT/name
    return read(p) if p.is_file() else default


def save(name,payload):
    (HERE/name).write_text(json.dumps(payload,ensure_ascii=False,allow_nan=False,indent=2)+'\n')


def csv_out(name,fields,rows):
    for row in rows:
        assert set(row)<=set(fields),set(row)-set(fields)
    with (HERE/name).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in row.items()})


def md(headers,rows):
    def line(items):
        return '| '+' | '.join(str(x).replace('|','\\|').replace('\n',' ') for x in items)+' |'
    return '\n'.join([line(headers),line(['---']*len(headers)),*[line(row) for row in rows]])+'\n'


def f(x):
    return '—' if x is None else f'{x:.5g}'


def ranks(values):
    out=[None]*len(values)
    ordered=sorted(range(len(values)),key=lambda p:values[p])
    start=0
    while start<len(values):
        stop=start+1
        while stop<len(values) and values[ordered[stop]]==values[ordered[start]]:
            stop+=1
        mid=(start+1+stop)/2
        for i in ordered[start:stop]:
            out[i]=mid
        start=stop
    return out


def correlation(x,y):
    if len(x)!=len(y) or len(x)<4 or len(set(x))<3 or len(set(y))<3:
        return None
    a,b=ranks(x),ranks(y)
    am,bm=mean(a),mean(b)
    nom=sum((u-am)*(v-bm) for u,v in zip(a,b,strict=True))
    den=sqrt(sum((u-am)**2 for u in a)*sum((v-bm)**2 for v in b))
    return nom/den if den else None


def split_by_query(items):
    groups=defaultdict(list)
    for row in items:
        groups[row['case'],row['i'],row['condition']].append(row)
    return groups


def heatmap(support):
    extent=max((abs(x['support_logprob']) for x in support),default=1.) or 1.
    body=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>E5-D 定向 Support 热图</title>',
          '<style>body{font:16px system-ui;margin:2rem auto;max-width:1000px;padding:0 1rem}'
          'table{width:100%;border-collapse:collapse}th,td{padding:.35rem .6rem;border:1px solid #ddd;text-align:right}'
          'th:first-child,td:first-child{text-align:left}.number{font-variant-numeric:tabular-nums}'
          '</style><h1>E5-D 定向 Support</h1>']
    body.append(f'<p>全图共用色标 ±{extent:.4g} nat。橙色表示正 Support，蓝色表示负 Support。'
                '位置是生成区下标，从 0 开始。</p>')
    for (case,i,condition),rows in split_by_query(support).items():
        body.append(f'<h2>{html.escape(case)} · i={i} · {condition}</h2>'
                    '<table><thead><tr><th>提交位置和文本</th><th>位置类别</th><th>Attention</th>'
                    '<th>Support (nat)</th><th>概率下降 (pp)</th></tr></thead><tbody>')
        for r in sorted(rows,key=lambda x:x['j']):
            value=r['support_logprob']
            color=f'rgba({("201,83,0" if value>=0 else "29,110,184")},{.8*abs(value)/extent:.3f})'
            body.append(f'<tr><td>{r["j"]} {html.escape(r["token_text"])}</td><td>{r["selection_category"]}</td>'
                        f'<td>{r["deep_attention"]:.5f}</td><td class="number" style="background:{color}">'
                        f'{value:+.5f}</td><td class="number">{r["delta_p_repeat_pp"]:+.3f}</td></tr>')
        body.append('</tbody></table>')
    body.append('</html>')
    (HERE/'e5d_support_heatmap.html').write_text('\n'.join(body)+'\n')


def repair_rows(plan,gate,tok):
    outcomes=[]
    detailed=[]
    for state in plan['states']:
        name=state['case']
        result=get(name+'_D2.json')
        if result is None:
            continue
        saved=read(ROOT/state['source'])['trace']
        original=saved[-1]['after']
        text=tok.decode(original[:original.index(EOS)],skip_special_tokens=True)
        events=e1.spans(text)
        e1.map_events(events,e1.align(tok,text,original[:original.index(EOS)],True))
        target=next(e for e in events if e['type']=='S' and
                    [e['first_legal_positions'],e['later_legal_positions']]==state['copy_ranges'])
        task=dict(original_text=text,events=events,target=target,eos_position=original.index(EOS))
        for arm,p in dict(Native=None,**result['picks']).items():
            r=result['baseline'] if p is None else result['branches'][str(p)]
            ids=r['final_ids']
            stop=ids.index(EOS)
            body=tok.decode(ids[:stop],skip_special_tokens=True)
            valid=r['generation_scope_valid'] and ids.count(MASK)==0 and stop==127
            repeated=e1.content_metrics(body)
            assessment=assess(tok,task,dict(raw_ids_after=ids,metrics_after={'text':body})) if valid else {}
            unchanged=ids==original
            item=dict(case=name,arm=arm,j=p,unique_trajectory='Native' if p is None else str(p),
                j_restored=r['old_j_restored'],i_restored=r['old_i_restored'],
                target_sentence_eliminated=assessment.get('target_sentence_repeat_eliminated'),
                global_r1=repeated['R1'] if valid else None,global_r2=repeated['R2'] if valid else None,
                global_r3=repeated['R3'] if valid else None,repeat_relocated=assessment.get('same_sentence_repeat_relocated'),
                new_r1=assessment.get('new_r1'),new_r2=assessment.get('new_r2'),new_r3=assessment.get('new_r3'),
                ids_changed=not unchanged,valid_completion=valid,body_length=stop,eos_position=stop,remaining_masks=r['remaining_masks'],
                generation_nfe=r['generation_total_nfe'],remaining_nfe=r['remaining_nfe'],
                extra_probe_forward=result['extra_offline_probe_forward'] if arm=='Directed Support' else 0,
                latency_seconds=r['wall_seconds'],visual_quality='identical_ids' if unchanged else ('pending' if valid else 'invalid'),
                information_loss='none_by_identity' if unchanged else 'pending')
            outcomes.append(item)
            detailed.append(dict(record_type='intervention',summary=item,trajectory=r,original_text=text,final_text=body,
                visual_image=str(BASE/'sources/images/images'/state['image'])))
    markers= [dict(record_type='stage_status',stage='D2',status=gate['status'])] if not detailed else []
    (HERE/'e5d_repair_interventions.jsonl').write_text(''.join(
        json.dumps(x,ensure_ascii=False)+'\n' for x in markers+detailed))
    return outcomes


def main():
    manifest=read(RUNTIME/'remote_hashes.json')
    for name,h in manifest.items():
        assert sha(RUNTIME/name)==h,name
    plan=read(HERE/'plan.json')
    assert sha(HERE/'plan.json')==read(HERE/'seal.json')['plan_sha256']
    assert sha(HERE/'plan.json')==read(RUNTIME/'deployment.json')['plan_sha256']
    sources=get('environment.json',{})
    stage=read(RUNTIME/'launcher_state.json')
    execution=get('complete.json',{})
    decomp=[]
    state_checks={}
    for state in plan['d0']:
        name=f'D0-{state["case"]}-{state["forward"]}.json'
        found=get(name)
        if found is None:
            continue
        assert found['validation']['same_view_exact'] and (found['validation']['image_embedding_sha256']==state['ebr_embedding'])
        state_checks[name]=found['validation']
        for raw in found['rows']:
            shared={k:v for k,v in raw.items() if k not in ('sampler','full_vocabulary')}
            for definition in ('sampler','full_vocabulary'):
                m=raw[definition]
                assert abs(m['js_full']-m['js_eos_binary_term']-m['js_remainder_weighted'])<1e-11
                decomp.append(dict(**shared,probability_definition=definition,**m))
    frozen=get('D1_candidates.json',dict(rows=[],targets=[]))
    rows=frozen['rows']
    targets=frozen['targets']
    support=[]
    proofs={}
    for row in plan['states']:
        c=row['case']
        src=ROOT/row['source']
        assert sha(src)==row['source_sha256']
        proofs[c]=get(c+'_reference.json')
        actual=get(c+'_D1.json')
        if actual:
            assert actual['candidate_sha256']==sha(OUT/'D1_candidates.json')
            support.extend(actual['effects'])
    complete=get('D1_support.json')
    if complete:
        assert complete['rows']==support
    measured={(r['case'],r['i'],r['j']) for r in support}
    assert len(measured)==len(support)
    frozen_keys={(r['case'],r['i'],r['j']) for r in rows}
    assert measured<=frozen_keys
    if stage['stage']=='complete':
        assert len(decomp)==64
        assert all(proofs[r['case']]['archived_plan_match'] for r in plan['states'] if r['scope']=='primary')
        assert len(support)==len(rows)
        assert execution['counts']['D1_probe']==len({(r['case'],r['j']) for r in support})
    gate=get('D2_gate.json',dict(status='NOT_RUN',reason='D1 or gate not complete',above_threshold={}))
    if 'd1_sha256' in gate:
        assert gate['d1_sha256']==sha(OUT/'D1_support.json')
    criteria=gate.get('frozen_policy',{})
    strong_unmatched=[r for r in support if r['scope']=='primary' and r['condition']=='repeat'
                      and r['support_logprob']>=criteria.get('support_nats',.1)
                      and r['support_without_eos']>=criteria.get('require_support_without_EOS_nats',.1)
                      and (r['delta_p_repeat_pp']>=criteria.get('minimum_probability_drop_pp',1.) or r['top1_flip'])
                      and r['matched_error'] and not r['matched_error']['eligible']]
    gate['strong_effects_without_valid_match']=[
        {k:r[k] for k in ('case','i','j','support_logprob','support_without_eos','delta_p_repeat_pp',
                          'matched_control','matched_error')} for r in strong_unmatched]
    if gate['status']=='NOT_RUN' and not gate.get('permits_native_preflight') and complete:
        gate['reason']='Both primary images had positive support, but no candidate met all frozen effect and matching criteria.'
    save('e5d_repair_gate.json',gate)
    prior=get('prior_signal.json',[])
    save('e5d_state_validation.json',dict(d0=state_checks,d1=proofs,prior_signal=prior,environment=sources,
        execution=execution,server_launcher=stage,inventory=plan['inventory'],
        earlier_ebr_same_machine_evidence_sha256=plan['previous_manifest_sha256'],
        candidate_sha256=sha(OUT/'D1_candidates.json') if rows else None,
        d1_sha256=sha(OUT/'D1_support.json') if complete else None))
    tk=e1.Tokenizer.from_file(str(e1.TOKENIZER))
    rm=repair_rows(plan,gate,tk)
    write_tables(decomp,rows,targets,support,rm)
    heatmap(support)
    write_report(plan,decomp,proofs,targets,support,prior,gate,rm,execution,stage)
    save('e5d_manifest.json',dict(host='server22986',physical_gpu=stage.get('card',{}).get('index'),
        plan_sha256=sha(HERE/'plan.json'),frozen_config=plan['policy'],server_hashes=manifest,
        source_lock=plan['source_lock'],weight_receipt_sha256=sha(RUNTIME/'weight_verification.json'),
        earlier_ebr_sha256=plan['previous_manifest_sha256'],execution=execution,
        status={'D0':'complete' if len(decomp)==64 else 'partial','D1':'complete' if complete else 'partial',
                'D2':gate['status'],'D3':'feature_diagnostic_only'},
        local_output_sha256={p.name:sha(p) for p in HERE.glob('e5d_*') if p.is_file() and p.name!='e5d_manifest.json'}))


def write_tables(decomp,cands,targets,support,rm):
    eos_columns='case stratum forward block pos absolute_pos right_edge_distance future_keys candidate_id repeat_risk probability_definition'
    eos_columns+=' js_full p_eos_v0 p_eos_v1 delta_p_eos js_eos_binary_term js_remainder_weighted js_non_eos_conditional'
    eos_columns+=' top1_v0 top1_v1 top1_involves_eos non_eos_top1_v0 non_eos_top1_v1 non_eos_top1_flip delta_logp_current'
    csv_out('e5d_eos_js_decomposition.csv',eos_columns.split(),decomp)
    tgt='case scope i condition forward native_candidate candidate_probability candidate_source risk invalid_chunks status'
    csv_out('e5d_target_panel.csv',tgt.split(),targets)
    raw='case scope forward i j absolute_j condition selection_category region is_fixed_anchor token_id token_text token_type commit_forward commit_age commit_confidence already_committed absolute_distance signed_distance matched_control matched_error max_attention_control_group deep_attention shallow_attention attention_by_layer attention_per_head attention_rank'
    csv_out('e5d_committed_candidates.csv',raw.split(),cands)
    effects='p_repeat_before p_repeat_after delta_p_repeat_pp support_logprob support_without_eos top1_before top1_after top1_flip entropy_before entropy_after repeat_rank_before repeat_rank_after p_eos_before p_eos_after baseline_top1_margin j_original_token_prediction j_original_token_probability j_original_token_rank probe_forward_seconds'
    cols=[k for k in raw.split() if k!='attention_per_head']+effects.split()
    export=[{k:r[k] for k in cols} for r in support]
    csv_out('e5d_directed_support.csv',cols,export)
    csv_out('e5d_normal_controls.csv',cols,[r for r in export if r['condition']=='normal'])
    acols=['case','scope','i','j','condition','layer','head','attention','deep_attention','attention_rank',
           'support_logprob','support_rank','commit_age','commit_confidence','absolute_distance','region']
    arows=[]
    for _,subset in split_by_query(support).items():
        order=ranks([-x['support_logprob'] for x in subset])
        for r,rank in zip(subset,order,strict=True):
            shared={k:r[k] for k in acols if k in r}
            for k,weights in r['attention_per_head'].items():
                arows.extend(dict(**shared,layer=int(k),head=h,attention=w,support_rank=rank) for h,w in enumerate(weights))
    csv_out('e5d_attention_support.csv',acols,arows)
    cols='case arm j unique_trajectory j_restored i_restored target_sentence_eliminated global_r1 global_r2 global_r3 repeat_relocated new_r1 new_r2 new_r3 ids_changed valid_completion body_length eos_position remaining_masks generation_nfe remaining_nfe extra_probe_forward latency_seconds visual_quality information_loss'
    csv_out('e5d_repair_comparison.csv',cols.split(),rm)


def proxy_summary(groups):
    rows=[]
    for (case,i,cond),items in groups.items():
        value=[r['support_logprob'] for r in items]
        for label,key in [('deep_attention','deep_attention'),('shallow_attention','shallow_attention'),
                          ('commit_age','commit_age'),('commit_confidence','commit_confidence'),
                          ('token_distance','absolute_distance')]:
            x=[r[key] for r in items]
            rows.append(dict(case=case,i=i,condition=cond,feature=label,query_candidates=len(items),
                             spearman_sign=correlation(x,value),spearman_magnitude=correlation(x,list(map(abs,value)))))
    csv_out('e5d_proxy_rank.csv',list(rows[0]) if rows else
            ['case','i','condition','feature','query_candidates','spearman_sign','spearman_magnitude'],rows)
    return rows


def write_report(plan,d0,proofs,targets,support,prior,gate,rm,execution,stage):
    groups=split_by_query(support)
    summary=proxy_summary(groups)
    sections=[]
    all_vocabulary=[r for r in d0 if r['probability_definition']=='full_vocabulary']
    early=[r for r in all_vocabulary if r['future_keys']]
    late=[r for r in all_vocabulary if not r['future_keys']]
    focus=next((r for r in early if r['case']=='P4_B32_000000053748' and r['pos']==95),None)
    eos_sum=sum(r['js_eos_binary_term'] for r in early)
    js_sum=sum(r['js_full'] for r in early)
    largest_quote=''
    if focus:
        largest_quote=(
          f'固定例 053748 的位置 95 距第 3 块右边界 0 个 Token。'
          f' EOS 概率由 {focus["p_eos_v0"]:.9g} 升至 {focus["p_eos_v1"]:.9g}。'
          f'完整 JS 为 {focus["js_full"]:.7f} nat，EOS 二元项占 {100*focus["js_eos_binary_term"]/focus["js_full"]:.5f}%，'
          f'而条件非 EOS JS 仍为 {focus["js_non_eos_conditional"]:.5f} nat，且非 EOS Top-1 也翻转。')
    table0=md(('图像','Forward','位置','距右边界','完整 JS','EOS p(V0)','EOS p(V1)','EOS 二元项',
               '条件非 EOS JS','翻转涉及 EOS','非 EOS Top-1 翻转','Δlogp(V0−V1)'),
              [(r['case'],r['forward'],r['pos'],r['right_edge_distance'],f(r['js_full']),f(r['p_eos_v0']),
                f(r['p_eos_v1']),f(r['js_eos_binary_term']),f(r['js_non_eos_conditional']),
                '是' if r['top1_involves_eos'] else '否','是' if r['non_eos_top1_flip'] else '否',
                f(r['delta_logp_current']) if r['repeat_risk'] else '—') for r in all_vocabulary])
    report=f"""# E5-D · 定向重复支持归因

在 server22986 的 GPU 1 上完成 D0、D1。D2 的冻结筛选门槛未通过，阶段状态为 **{gate['status']}**。

## D0 · EOS 与视图敏感性分解

{table0}

E5-B-R 只保存这些状态的分布摘要。因此本轮复测原四图的八个状态，复用相同图像、绝对位置、状态 SHA 和提交位置。原生过滤概率的 JS 与此前结果一致，四个末块的 logits 均逐值一致。表为未屏蔽词表的口径，采样器过滤口径也保存于 [完整分解表](e5d_eos_js_decomposition.csv)。

{largest_quote}

在 {len(early)} 个有未来 MASK 的位置中，{sum(r['top1_involves_eos'] for r in early)} 个完整 Top-1 翻转涉及 EOS，{sum(r['non_eos_top1_flip'] for r in early)} 个位置的条件非 EOS Top-1 翻转。{len(late)} 个末块位置全部为零差异。EOS 二元项约占有未来 MASK 位置完整 JS 总和的 {100*eos_sum/js_sum if js_sum else 0:.2f}%。该总和按位置汇总，作用是描述这个固定面板。

完整 JS 可以分解为 EOS/非 EOS 二元项加上按混合分布权重计算的剩余项。去除 EOS 并让两边分别重新归一化得到的条件 JS 使用另一组权重，不能直接从完整 JS 中相减。053748:93 和 053748:94 的较大差异几乎完全保留在非 EOS 分布中。EOS 竞争解释了部分边界位置。对照只改变当前块 Query 可直达的未来 Key，本轮没有续推最终文本。

## D1 · 定向支持与普通目标

"""
    status_rows=[]
    by_case={r['case']:r for r in plan['states']}
    for row in plan['inventory']:
        p=proofs.get(row['case'])
        sample=by_case.get(row['case'])
        status_rows.append((row['case'],row['mapped'],sample['forward'] if sample else '—',
          sample['i'] if sample else '—',sample['j'] if sample else '—',
          sample['anchor_commit']['forward'] if sample else '—',
          p['archived_plan_match'] if p else '—',row['status']))
    report+=md(('归档图像','映射合法','Forward','目标 i','副本锚点 j','j 提交 Forward','提交计划与归档一致','面板依据'),status_rows)
    report+='\n'+md(('图像','Forward','目标','目标分层','V0 当前 ID','V0 当前概率','D1 预测重复','D2 本步拟提交重复'),
        [(t['case'],t['forward'],t['i'],t['status'],t['native_candidate'],f(t['candidate_probability']),
          ', '.join(t['risk']['D1']) or '—',', '.join(t['risk']['D2']) or '—') for t in targets])
    report+="""
D1 归因实验与采样器的 D1 预测检测是两个不同层级。两张主图都在当步提交计划判出部分句重复。两个 S128 补充状态依据已归档整句确定位置，当前检测器未标记重复，因此只作回顾性机制探针。所有目标 Token 均取自当步真实 V0。每个 Probe 只把一个已经提交的位置 j 置为 MASK，所有其他位置、图像、绝对位置保持不变。

主案例的普通目标来自同一帧的合法原生提交计划。重复与普通目标共用同一批 j，因此每个干预输入只算一次，两种结果是同输入的配对读出。两组的距离、Token 角色和目标置信度分布仍可能不同。普通组里的 C1–C4 表示为原重复目标选定的候选类别，普通目标的实际区域和匹配误差另行保存。

"""
    for (case,i,condition),rows in groups.items():
        report+=f'### {case} · i={i} · {condition}\n\n'
        report+=md(('j','文本片段','选取类别','实际区域','历史提交步','深层 Attention','Support (nat)','下降 (pp)',
                    '去 EOS Support','Top-1 翻转','匹配控制通过'),[
                    (x['j'],x['token_text'].strip(),x['selection_category'],x['region'],x['commit_forward'],
                     f(x['deep_attention']),f(x['support_logprob']),f(x['delta_p_repeat_pp']),
                     f(x['support_without_eos']),'是' if x['top1_flip'] else '否',
                     x['matched_error']['eligible'] if x['matched_error'] else '—')
                     for x in sorted(rows,key=lambda r:r['j'])])+'\n'
    report+='### 定向效应与注意力排序\n\n'
    report+=md(('图像','查询分组','数量','正 / 负 / 近零','Support 中位数','最大 Support 位置及区域',
               '翻转数','深层 Attention 对有符号 Support ρ','深层 Attention 对 |Support| ρ',
               '浅层 Attention 对有符号 Support ρ'),[
        (case,cond,len(rows),
         f"{sum(x['support_logprob']>1e-5 for x in rows)}/{sum(x['support_logprob']<-1e-5 for x in rows)}/{sum(abs(x['support_logprob'])<=1e-5 for x in rows)}",
         f(median(x['support_logprob'] for x in rows)),
         f"{best['j']} {best['token_text'].strip()} · {best['region']} ({f(best['support_logprob'])})",
         sum(x['top1_flip'] for x in rows),
         f(sub['deep_attention']['spearman_sign']),f(sub['deep_attention']['spearman_magnitude']),
         f(sub['shallow_attention']['spearman_sign']))
        for (case,i,cond),rows in groups.items()
        for best in [max(rows,key=lambda x:x['support_logprob'])]
        for sub in [{x['feature']:x for x in summary if (x['case'],x['i'],x['condition'])==(case,i,cond)}]
    ])
    repeated=[r for r in support if r['condition']=='repeat']
    anchors=[r for r in repeated if r['is_fixed_anchor'] and r['scope']=='primary']
    local_max=sorted((max(rows,key=lambda r:r['support_logprob']) for (_,_,cond),rows in groups.items()
              if cond=='repeat' and rows[0]['scope']=='primary'),key=lambda r:r['case'])
    normals=[r for r in support if r['condition']=='normal']
    primary=[r for r in repeated if r['scope']=='primary']
    eos_non_effect=f(max((abs(r['support_logprob']-r['support_without_eos']) for r in primary),default=None))
    small_summary='，'.join(f"{r['case'].split('_')[-1]} 的 j={r['j']}（{r['token_text'].strip()}，{r['support_logprob']:+.5f} nat）"
                           for r in anchors)
    strongest='，'.join(f"{x['case'].split('_')[-1]} 的 j={x['j']} 为 {x['support_logprob']:.5f} nat"
                        for x in local_max)
    normal_best=max((r['support_logprob'] for r in normals),default=None)
    repeat_best=max((r['support_logprob'] for r in repeated),default=None)
    report+=f"""
近零区定义为绝对值不超过 1e-5 nat。主案例固定副本锚点分别为 {small_summary}。两个主案例的最大正向效应都来自邻接位置，{strongest}。少数普通或远距离位置也产生正向 Support。两个主案例的定向 Support 与去 EOS 后 Support 的最大差为 {eos_non_effect} nat。该比较检验 EOS 竞争的贡献。

{len(repeated)} 个重复目标位置读数中 Top-1 翻转 {sum(x['top1_flip'] for x in repeated)} 个。普通对照最大正向 Support 为 {f(normal_best)} nat，重复目标最大为 {f(repeat_best)} nat。007 普通目标的 j=30 探针也引发 Top-1 翻转。在主案例中，同一处 j 对两个查询可能有不同方向的影响。两张配对图的对照只界定语法或语义补全的替代解释，不能确定重复特异性。

Attention 聚合预先固定为第 16、24、31 层各头等权平均，浅层对照为第 0 层。相关系数逐查询计算。被测候选在同一状态内相关，统计单位仍为图像。高 Attention 候选中出现负向 Support，低 Attention 或匹配控制中也有正向 Support。完整的逐 Head 结果与候选清单同时保存。

## D2 · 固定 K1 启动判据

"""
    gate_stats=[]
    for name,ps in gate.get('positive_primary',{}).items():
        subset=[r for r in primary if r['case']==name]
        high=[r for r in subset if r['support_logprob']>=.1 and r['support_without_eos']>=.1 and
              (r['delta_p_repeat_pp']>=1 or r['top1_flip'])]
        gate_stats.append((name,len(ps),len(high),sum(bool(x['matched_error'] and x['matched_error']['eligible']) for x in high),
                          len(gate['above_threshold'][name])))
    report+=md(('图像','正向候选','过效应与去 EOS 门槛','高效应中匹配合格','全部合格'),gate_stats)
    if rm:
        report+=md(('图像','臂','j','原重复消除','续推 NFE','额外归因 Forward','视觉审阅'),
            [(x['case'],x['arm'],x['j'],x['target_sentence_eliminated'],x['generation_nfe'],
              x['extra_probe_forward'],x['visual_quality']) for x in rm])
    else:
        report+="""
两张主图都有正向候选。启动要求同一个候选的 Support 至少 0.1 nat、比合法同 K 匹配对照至少高 0.1 nat、去 EOS 后仍过门槛，且旧候选概率下降至少 1 个百分点或 Top-1 翻转。单点效应最大的邻接候选在冻结池内缺少合格匹配。没有候选过完整门槛。原生续推验收和 Remasking 对照均未启动，视觉事实和信息保真没有本轮输出可评。
"""
        report+='\n'+md(('图像','j','Support (nat)','最接近对照 j','绝对距离差','粗词类相同'),[
            (r['case'],r['j'],f(r['support_logprob']),r['matched_control'],
             r['matched_error']['distance_gap'],r['matched_error']['type_match'])
            for r in gate.get('strong_effects_without_valid_match',[])])
    report+="""
## D3 · 低成本代理与时序

"""+md(('图像','目标','上一个 Forward','历史计划一致','上一步预测重复','上一步拟提交重复','上一步 Top-1'),[
    (p['case'],p['target'],p['forward'],p['passed_archive_plan'],p['risk']['D1'] if p['risk'] else '未测',
     p['risk']['D2'] if p['risk'] else '未测',p['then_top1']) for p in prior])
    report+=f"""
主案例在前一 Forward 都未检测到目标的合法重复信号。现有检测器在当步提交计划出现部分句标签，此时取得定向 Support 还需要额外的 MASK 探针。如要重跑同一个 Forward，探针和重跑都必须计入端到端开销。

另保存提交年龄、历史提交置信度、距离和浅层 Attention 对 Support 的逐查询排序相关。Top-1 margin 和重复风险在同一目标内对每个 j 相同，无法用于对 j 排序。本轮无拟合的 Head 权重或在线选择器。离线定向分数可测，低成本代理仍缺独立验证。

共执行 {execution.get('actual_forward','未记录')} 次语言模型 Forward。D0 复测 24 次，D1 正常与重复查询共用 {execution.get('counts',{}).get('D1_probe','未记录')} 次单位置探针，D1 基准与同视图核验共 8 次，前一步风险复算 2 次。图像 embedding 准备 {execution.get('image_preparations','未记录')} 次，显存峰值保留 {f(execution.get('peak_reserved_mib'))} MiB。诊断用时含回放和插桩，无法用作在线算法的延迟收益。

## 统一判断

"""+md(('问题','判断','证据边界'),[
    ('Q1 · B32 高 JS 是否主要由 EOS 边界解释','INCONCLUSIVE',
     '位置 95 的全词表 JS 几乎由 EOS 解释，其他多个高 JS 位置仍有内容重排。固定四图不足以推广为普遍结论'),
    ('Q2 · 已提交 Token 能正向支持重复候选','SUPPORTED',
     '两个当步有部分句重复信号的主案例都有正向效果，均以当前 V0 候选计算'),
    ('Q3 · 支持来自副本还是局部','INCONCLUSIVE',
     '两个主案例最大效应都来自局部，两个指定副本锚点方向相反。补充例效应大小和来源不同'),
    ('Q4 · Attention 能否预测强度和方向','INCONCLUSIVE',
     '不同目标的秩相关差异明显，高 Attention 也出现负 Support。未在独立图像验证排序'),
    ('Q5 · 定向效应是否区别于普通补全','INCONCLUSIVE',
     '普通目标也有强 Support 与翻转。共享干预集控制成本，未完全匹配相对距离和词义'),
    ('Q6 · Support 选择能否实际修复','NOT_RUN' if not rm else 'INCONCLUSIVE',
     '同 K 匹配优势门槛未通过' if not rm else '最低规模试验仍需视觉和信息保真审阅'),
    ('Q7 · 是否已有无需额外 Forward 的方法','NOT_SUPPORTED',
     '定向 Support 使用额外 Probe，两个前一 Forward 均缺目标风险信号。低成本代理潜力仍未确定'),
])+"""
当前可复核的路径是先扩大独立的已保存状态覆盖，在计算前一起冻结等距、同词类的普通 j 对照，并检查前一 Forward 的触发。要从定向依赖推进到修复，需要让同 K 匹配筛选、原生续推和视觉审阅都通过。

[逐位置概率](e5d_eos_js_decomposition.csv) · [目标](e5d_target_panel.csv) · [候选与匹配误差](e5d_committed_candidates.csv) · [定向 Support](e5d_directed_support.csv) · [普通对照](e5d_normal_controls.csv) · [逐 Head 注意力](e5d_attention_support.csv) · [热图](e5d_support_heatmap.html) · [启动判据](e5d_repair_gate.json) · [执行清单](e5d_manifest.json)
"""
    (HERE/'e5d_report.md').write_text(report)


if __name__=='__main__':
    main()
