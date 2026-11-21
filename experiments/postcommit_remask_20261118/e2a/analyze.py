"""Audit saved E2-A interventions and render the fixed-panel comparison."""
from collections import Counter, defaultdict
from html import escape
from itertools import combinations
import json
from pathlib import Path
from statistics import median
import sys

from prepare import read, sha, write

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0,str(BASE))
from e1 import align, map_events, spans, write_csv, MASK, EOS, TOKENIZER
from tokenizers import Tokenizer

ROLES = {'start':'Start','middle':'Middle','end':'End',
    'lowest_current_old_probability':'Low-confidence','random_in_target':'Random',
    'visual_lexeme_candidate':'Visual-word'}
TYPES = {'S':'完整句子','W':'词 / 短语','P':'标点 / 换行','H':'普通幻觉候选'}
METRICS = ['final_ids_changed','original_token_restored','changed_token_count','valid_completion',
           'target_repeat_eliminated','global_same_type_repeat_free','repeat_relocated',
           'same_signature_elsewhere','new_r1','new_r2','new_r3','new_punctuation_repeat']


def signature(event):
    if event['type']=='P':
        units=event['matched_text'].replace('\r\n','\n').replace('\r','\n')
        return event['kind'],tuple(c for c in units if c not in ' \t')[:1]
    return event['kind'],tuple(event['words'])


def anchors(event):
    if event['type']=='P':
        return tuple(event['run_legal_positions'])
    return tuple(event['first_token_overlaps']),tuple(event['later_token_overlaps'])


def overlap(before,after):
    if before['type']=='P':
        return bool(set(anchors(before))&set(anchors(after)))
    return all(set(a)&set(b) for a,b in zip(anchors(before),anchors(after)))


def reliable(event):
    return bool(event['run_legal_positions']) if event['type']=='P' else event['mapped']


def target_metrics(candidate, case, after, mapped, before):
    kind=candidate['target_type']
    target=candidate['target']
    matches=[e for e in after if e['type']==kind and signature(e)==signature(target)]
    same_anchor=[e for e in matches if reliable(e) and overlap(target,e)]
    known=bool(mapped and reliable(target) and all(reliable(e) for e in matches))
    eliminated=not same_anchor if known else None
    elsewhere=any(not overlap(target,e) for e in matches) if known else None
    added=any(not any(e['type']==kind and signature(e)==signature(old) and overlap(old,e)
                       for old in before if reliable(old))
              for e in matches if reliable(e) and not overlap(target,e))
    result=dict(target_repeat_eliminated=eliminated,global_same_type_repeat_free=not any(e['type']==kind for e in after),
                repeat_relocated=(bool(eliminated and added) if known else None),
                same_signature_elsewhere=elsewhere,
                target_mapping='same_anchor_rechecked' if known else 'unknown_after_roundtrip_or_event_alignment')
    for key in ('R1','R2','R3','P'):
        left=[e for e in before if e['type']=='P'] if key=='P' else [e for e in before if e['kind']==key]
        right=[e for e in after if e['type']=='P'] if key=='P' else [e for e in after if e['kind']==key]
        certain = not right or not left or (mapped and all(reliable(e) for e in [*left,*right]))
        novel=any(not any(signature(e)==signature(old) and overlap(old,e) for old in left) for e in right)
        result['new_punctuation_repeat' if key=='P' else f'new_{key.lower()}']=novel if certain else None
        result['new_p_presence' if key=='P' else f'new_{key.lower()}_presence']=bool(right) and not left
    return result


def group_stats(rows):
    known=[r for r in rows if r.get('target_repeat_eliminated') is not None]
    eligible=[r for r in rows if r['disposition']=='eligible']
    valid=[r for r in rows if r.get('valid_completion') is True]
    novel=['new_r1','new_r2','new_r3','new_punctuation_repeat']
    return dict(candidates=len(rows),eligible=len(eligible),valid=len(valid),target_assessable=len(known),
        target_eliminated=sum(r['target_repeat_eliminated'] for r in known),
        global_free=sum(r['global_same_type_repeat_free'] for r in valid),
        original_restored=sum(r['original_token_restored'] for r in valid),
        changed=sum(r['final_ids_changed'] for r in valid),
        relocated=sum(r['repeat_relocated'] is True for r in known),
        any_new_repeat=sum(any(r[k] is True for k in novel) for r in valid),
        novel_assessable=sum(any(r[k] is True for k in novel) or all(r[k] is False for k in novel) for r in valid),
        independent_states=len({r['case_id'] for r in valid}),
        independent_images=len({r['image_id'] for r in valid}))


def truth(x):
    return '是' if x is True else '否' if x is False else '未知'


def outcome(successes):
    if not successes: return 'unknown'
    if all(successes): return 'all_tested_successful'
    if not any(successes): return 'all_tested_unsuccessful'
    return 'within_target_position_disagreement'


def main():
    plan=read(HERE/'input.json')
    original=(BASE/'e1_cases.jsonl').read_bytes()
    assert sha(original)==plan['panel_sha256']
    all_cases={r['case_id']:r for r in map(json.loads,original.splitlines())}
    run=HERE/'run'
    state=read(HERE/'launcher_state.json')
    complete=read(run/'complete.json') if (run/'complete.json').exists() else None
    gate1=read(run/'e2a_native_validation.json') if (run/'e2a_native_validation.json').exists() else None
    gate2=read(run/'gate2.json') if (run/'gate2.json').exists() else None
    if complete:
        assert state['stage']=='complete' and gate1['passed'] and gate2['passed']
    tk=Tokenizer.from_file(str(TOKENIZER))
    saved={}
    # Gate 1 provisional rows are never promoted if either requested gate fails.
    if gate1 and gate2 and gate1['passed'] and gate2['passed']:
        for path in sorted((run/'interventions').glob('*.json')):
            data=path.read_bytes()
            r=json.loads(data)
            ident=r['intervention_id']
            assert ident not in saved
            r['artifact_sha256']=sha(data)
            saved[ident]=r
    results=[]
    review={}
    registered={i['intervention_id']:i for i in plan['interventions']}
    assert set(saved)<=registered.keys()
    for ident,result in saved.items():
        item=registered[ident]
        case=all_cases[item['state_id']]
        before=case['raw_ids']
        after=result['raw_ids_after']
        ctrl=read(run/'controls'/f"{case['case_id']}.json")
        assert before==result['raw_ids_before']==ctrl['raw_ids_before']==ctrl['raw_ids_after']
        pos=item['position']
        assert result['positions']==[pos] and pos in case['token_mapping']['legal_positions']
        assert result['actual_forward']==len(result['forward_states'])==len(result['native_forward_calls'])==4
        assert result['initial_remasked_ids']==[MASK if i==pos else x for i,x in enumerate(before)]
        history=[before,result['initial_remasked_ids'],result['trace'][0]['ids'],after]
        assert [s['input_ids'] for s in result['forward_states']]==history
        commits=[edit for step in result['trace'] for edit in step['commits']]
        assert [(edit['position'],edit['old'],edit['new']) for edit in commits]==[(pos,MASK,after[pos])]
        vision=read(run/'vision'/f"{case['case_id']}.json")
        assert vision['image_sha256']==case['image_sha256']
        assert all(call['use_cache'] is False and not (
            call['attention_mask'] or call['position_ids'] or call['past_key_values'])
            and call['shape'][:2]==[1,128+vision['expanded_prompt_tokens']]
            for call in result['native_forward_calls'])
        assert len(after)==len(before)==128 and MASK not in after
        assert after[pos] not in (EOS,MASK,126081,126080,126346,126347)
        assert all(a==b for i,(a,b) in enumerate(zip(before,after)) if i!=pos)
        assert after[case['eos_position']:]==before[case['eos_position']:]
        output_text=tk.decode(after[:case['eos_position']],skip_special_tokens=True)
        assert output_text==result['metrics_after']['text']
        result.update(valid_completion=True,final_ids_changed=after!=ctrl['raw_ids_after'],
            original_token_restored=after[pos]==before[pos],changed_token_count=int(after[pos]!=before[pos]),
            image_id=case['image_id'],original_text=case['original_text'],final_text=output_text)
        post=align(tk,output_text,after[:case['eos_position']],True)
        after_events=spans(output_text)
        map_events(after_events,post)
        result['targets_evaluated']=[]
        for idx in item['targets']:
            candidate=plan['candidates'][idx-1]
            assert candidate['candidate_id']==idx
            metrics=target_metrics(candidate,case,after_events,post['roundtrip_exact'],case['events'])
            result['targets_evaluated'].append(dict(candidate_id=idx,**metrics))
        result.update(final_token_roundtrip=post['roundtrip_exact'],output_events=after_events,
                      visual_quality='pending_review' if result['final_ids_changed'] else 'unchanged_text')
        if result['final_ids_changed']:
            lo,hi=case['token_mapping']['layout_offsets'][pos]
            review[ident]=dict(case_id=case['case_id'],image=case['image'],image_sha256=case['image_sha256'],
                original_text=case['original_text'],final_text=output_text,position=pos,
                old_token_decoded=tk.decode([before[pos]]),new_token_decoded=tk.decode([after[pos]]),
                affected_original_chars=[lo,hi],visual_facts='pending_review')
        results.append(result)
    with (HERE/'e2a_results.jsonl').open('w') as stream:
        for result in results:
            stream.write(json.dumps(result,ensure_ascii=False,allow_nan=False)+'\n')

    candidates=[]
    summaries=[]
    by_target=defaultdict(list)
    for row in plan['candidates']:
        c={k:v for k,v in row.items() if k!='target' and k not in METRICS}
        c['image_id']=all_cases[c['case_id']]['image_id']
        result=saved.get(c['intervention_id'])
        if result:
            c['status']='measured'
            metric=next(x for x in result['targets_evaluated'] if x['candidate_id']==c['candidate_id'])
            for key in METRICS:
                c[key]=metric.get(key,result.get(key))
            c.update(target_mapping=metric['target_mapping'],actual_forward=result['actual_forward'],
                latency_seconds=result['latency_seconds'],peak_allocated_MiB=result['peak_allocated_MiB'],
                peak_reserved_MiB=result['peak_reserved_MiB'],
                visual_quality=result['visual_quality'],token_position=result['position'])
        elif c['disposition']=='eligible':
            ident=c['intervention_id']
            failure=run/'branch_failures'/f'{ident}.json'
            c['status']='exception_preserved' if failure.exists() else 'not_run_or_gate_not_passed'
        else:
            c['status']=c['disposition']
        candidates.append(c)
        summaries.append(c)
        by_target[(c['case_id'],c['target_type'],c['target_chars'])].append(c)
    base_fields=tuple(k for k in summaries[0] if k not in METRICS)
    write_csv(HERE/'e2a_candidates.csv',candidates,base_fields)
    write_csv(HERE/'e2a_position_summary.csv',summaries,base_fields+tuple(METRICS))
    strategy=[]
    for internal,label in ROLES.items():
        subset=[c for c in candidates if internal in c['role'].split('|')]
        strategy.append(dict(role=label,**group_stats(subset)))
    fields=tuple(strategy[0])
    write_csv(HERE/'e2a_strategy_summary.csv',strategy,fields)
    type_stats={kind:group_stats([c for c in candidates if c['target_type']==kind]) for kind in TYPES}
    role_pairs=[]
    for left,right in combinations(ROLES,2):
        pairs=[]
        same_position=0
        for group in by_target.values():
            l=next((c for c in group if left in c['role'].split('|') and c.get('target_repeat_eliminated') is not None),None)
            r=next((c for c in group if right in c['role'].split('|') and c.get('target_repeat_eliminated') is not None),None)
            if l is None or r is None:continue
            if l['intervention_id']==r['intervention_id']:
                same_position+=1
            else:
                pairs.append((l['target_repeat_eliminated'],r['target_repeat_eliminated']))
        role_pairs.append(dict(left=ROLES[left],right=ROLES[right],distinct_positions=len(pairs),shared_position=same_position,
            left_only=sum(a and not b for a,b in pairs), right_only=sum(b and not a for a,b in pairs),
            both=sum(a and b for a,b in pairs), neither=sum(not a and not b for a,b in pairs)))
    write_csv(HERE/'e2a_within_target_role_pairs.csv',role_pairs,tuple(role_pairs[0]))

    targets=[]
    for (case_id,kind,location),members in by_target.items():
        outcomes=[r['target_repeat_eliminated'] for r in members if r.get('target_repeat_eliminated') is not None]
        targets.append(dict(case_id=case_id,kind=kind,target_location=location,
            tested_positions=sum(r.get('valid_completion') is True for r in members),
            assessable_positions=len(outcomes),oracle_success=any(outcomes) if outcomes else None,
            outcome=outcome(outcomes) if len(outcomes)==sum(r.get('valid_completion') is True for r in members) else 'partly_unknown'))
    write_csv(HERE/'e2a_tested_oracle.csv',targets,tuple(targets[0]))
    oracle_by_state=defaultdict(list)
    for t in targets:
        if t['oracle_success'] is not None:oracle_by_state[t['case_id']].append(t['oracle_success'])
    oracle_strategies=[]
    for internal,label in ROLES.items():
        matches=[]
        for group in by_target.values():
            chosen=next((r for r in group if internal in r['role'].split('|')
                        and r.get('target_repeat_eliminated') is not None),None)
            if chosen is None:continue
            oracle=any(r.get('target_repeat_eliminated') is True for r in group)
            matches.append((chosen['target_repeat_eliminated'],oracle))
        oracle_strategies.append(dict(role=label,targets=len(matches),successful=sum(x for x,_ in matches),
            oracle_successful=sum(y for _,y in matches),additional_oracle_success=sum(y and not x for x,y in matches)))
    write_csv(HERE/'e2a_oracle_vs_strategy.csv',oracle_strategies,tuple(oracle_strategies[0]))
    write(HERE/'e2a_pending_visual_review.json',dict(records=review,reviewed=0))
    manifest=make_manifest(plan,state,gate1,gate2,complete,results,targets,review)
    if gate1:write(HERE/'e2a_native_validation.json',gate1)
    else:write(HERE/'e2a_native_validation.json',dict(passed=False,launcher_stage=state['stage'],
                  error=read(run/'failed.json') if (run/'failed.json').exists() else state.get('stop')))
    render_html(plan,all_cases,candidates,saved)
    render_report(manifest,gate1,complete,candidates,strategy,type_stats,role_pairs,
                  targets,oracle_strategies,oracle_by_state,review,saved)
    manifest['deliverable_sha256']={p.name:sha(p.read_bytes()) for p in sorted(HERE.glob('e2a_*'))
                                   if p.is_file() and p.name!='e2a_manifest.json'}
    write(HERE/'e2a_manifest.json',manifest)


def make_manifest(plan,state,gate1,gate2,complete,results,targets,review):
    run=HERE/'run'
    hashes={p.name:sha(p.read_bytes()) for p in [HERE/'input.json',HERE/'worker.py',HERE/'prepare.py',
          HERE/'launch.py',HERE/'verify_weights.py',HERE/'analyze.py']}
    manifest=dict(model='GSAI-ML/LLaDA-V',model_revision=plan['model_revision'],vision_revision=plan['vision_revision'],
        e1_panel_sha256=plan['panel_sha256'],frozen_candidate_sha256=plan['candidates_sha256'],
        p5v_executed_core_sha256=plan['archived_repair_core_sha256'],p5v_historical_analysis_sha256=plan['p5v_analysis_sha256'],
        candidate_rows=len(plan['candidates']),interventions_registered=len(plan['interventions']),
        candidate_status_counts=dict(Counter(c['disposition'] for c in plan['candidates'])),
        measured_interventions=len(results),measured_states=len({r['case_id'] for r in results}),
        candidate_scope_images=len({r['image_id'] for r in plan['states'].values()}),
        role_labels=sum(len(c['role'].split('|')) for c in plan['candidates']),
        eligible_role_labels=sum(len(c['role'].split('|')) for c in plan['candidates'] if c['disposition']=='eligible'),
        extra_budget_per_branch=4,remask_count=1,batch=1,model_seed=plan['model_seed'],
        selection_seed=plan['selection_seed'],image_condition='Real Image',source_length=128,source_block=128,
        source_steps=[32,64],source_temperature=0,source_state='post-commit terminal state',
        no_native_generation_replayed=True,weights_changed=False,training=False,
        native_cache_restored=False,model_input_full_context_recomputed=True,no_extra_e2b_e3=True,
        gate1_passed=bool(gate1 and gate1['passed']),gate2_passed=bool(gate2 and gate2['passed']),
        launcher=state,complete=complete,vision_review_pending=len(review),sha256=hashes,
        deployment=read(HERE/'deployment.json'),
        cpu_startup_recovered_without_model_calls=(HERE/'preserved_cpu_startup.log').is_file(),
        weight_verification=read(HERE/'weight_verification.json') if (HERE/'weight_verification.json').exists() else None,
        environment=read(run/'environment.json') if (run/'environment.json').exists() else None)
    if complete:
        assert complete['interventions']==manifest['measured_interventions']==manifest['interventions_registered']
        assert complete['intervention_forward']==4*manifest['measured_interventions']
        assert complete['states']==complete['vision_preparations']==manifest['measured_states']
        assert complete['control_forward']==4*manifest['measured_states']
        assert complete['repeat_gate_forward']==4
    return manifest


def render_html(plan,cases,candidates,results):
    sections=[]
    for case_id in dict.fromkeys(c['case_id'] for c in candidates):
        state=cases[case_id]
        by_case=[c for c in candidates if c['case_id']==case_id]
        rows=[]
        for c in by_case:
            r=results.get(c['intervention_id'])
            outcome_text='待执行或无合法候选'
            if r:
                outcome_text=f'原 ID 恢复 {truth(c["original_token_restored"])}，目标消失 {truth(c["target_repeat_eliminated"])}，同类全无 {truth(c["global_same_type_repeat_free"])}'
            target=''.join(escape(ch) for ch in c['target_text'])
            rows.append(f'<article><b>{escape(c["role"])}</b> · {escape(c["mask_positions"])}'
                f' · {escape(c["status"])}<p><mark>{target}</mark></p><p>{outcome_text}</p>'
                + (f'<pre>{escape(r["final_text"])}</pre>' if r else '')+'</article>')
        image=f'<img src="../{escape(state["image_path"])}" alt="{escape(state["image"])}">' if state['image_path'] else ''
        sections.append(f'<section><h2>{escape(case_id)}</h2>{image}<p>{escape(state["prompt"])}</p><h3>原文</h3>'
                        f'<pre>{escape(state["original_text"])}</pre>{"".join(rows)}</section>')
    html='<!doctype html><meta charset="utf-8"><title>E2-A 单 Token 图文审阅</title>'
    html+='<style>body{font:16px system-ui;max-width:1050px;margin:32px auto;padding:0 16px;color:#172233}section{padding:24px 0;border-bottom:1px solid #ced6e0}img{max-width:min(100%,400px);height:auto}pre{white-space:pre-wrap;background:#eff3f8;padding:12px;border-radius:6px;font:inherit}article{border-left:3px solid #5776a8;padding-left:12px;margin:18px 0}mark{white-space:pre-wrap}</style>'
    html+='<h1>E2-A 单 Token 图文审阅</h1><p>每条保留冻结的重复目标及角色。视觉事实审阅待完成。</p>'
    (HERE/'e2a_case_review.html').write_text(html+''.join(sections)+'\n')


def render_report(m,gate,complete,candidates,strategy,types,pairs,targets,oracle,oracle_by_state,review,saved):
    def table(rows,fmt):
        return '\n'.join(fmt(r) for r in rows)
    def div(a,b):
        return f'{a}/{b}' if b else '—'
    def ab(r):
        return (f"| {r['candidates']} | {r['eligible']} | {r['valid']} | {div(r['target_eliminated'],r['target_assessable'])} | "
                f"{div(r['global_free'],r['valid'])} | {div(r['original_restored'],r['valid'])} | "
                f"{div(r['relocated'],r['target_assessable'])} | {div(r['any_new_repeat'],r['novel_assessable'])} |")
    measured=m['measured_interventions']
    measured_states=m['measured_states']
    dose=m['candidate_status_counts']
    start=[
        '# E2-A · LLaDA-V 单 Token Remasking 位置反事实','',
        (f"冻结 E1 面板共 32 个状态、31 张图。本轮登记 {m['candidate_rows']} 行、{m['role_labels']} 个角色标签。"
         f"其中 {m['interventions_registered']} 个唯一位置可执行，{dose['missing_visual_word']} 行缺少已确认的视觉词位置，"
         f"{dose['pending_control_fact_review']} 行普通视觉幻觉候选尚待事实核验。"
         f"已通过审计的实际干预为 **{measured} 次 / {measured_states} 个状态**。"),'',
        '原始状态来自固定 P2 COCO100 的 L128/B128 完整最终 IDs，执行样本来自 S32/S64。'
        '每个位置仅在原 Real 图下遮盖一个已提交 Token，严格分配四次完整上下文 Forward。'
        '预算由一次未遮盖 probe、两次重建 Forward 和一次末态 audit 构成。'
        '原始生成阶段的 KV 未保存，本轮使用原生类完整重算。模型权重与原始 P2/P5-V 文件保持原样。','',
        '|阶段|状态|实测|','|---|---|---|']
    if gate:
        start += [f"|Gate 1|通过|NoEdit 4 次，首位置两次共 8 次。两次结果、轨迹和概率一致。历史 Real 未遮盖概率最大绝对差 {gate['historical_real_probe_max_abs_delta']:.3g}。|"]
    else:
        start += [f"|Gate 1|未通过或未启动|{m['launcher']['stage']}，详情见验收文件与原始日志。|"]
    start += [
        f"|Gate 2|{'通过' if m['gate2_passed'] else '未通过或未启动'}|两处冻结位置检查结果落盘与同状态 NoEdit probe。|",
        f"|Gate 3|{'齐备' if complete else '未齐备'}|已审计 {measured}/{m['interventions_registered']} 次唯一位置干预。|",
        '', '## A · 同一状态、同一重复目标的逐位置结果','',
        '|状态 / 类型|位置及角色|原 ID 恢复|目标消失|全文同类全无|迁移|新增重复|',
        '|---|---|---|---|---|---|---|']
    for row in candidates:
        if row['status']!='measured':continue
        label='/'.join(ROLES[x] for x in row['role'].split('|'))
        novel_values=[row[k] for k in ('new_r1','new_r2','new_r3','new_punctuation_repeat')]
        novel=True if any(x is True for x in novel_values) else False if all(x is False for x in novel_values) else None
        start.append(f"|{row['case_id']} / {row['target_type']}|{row['token_position']} · {label}|"
                     f"{truth(row['original_token_restored'])}|{truth(row['target_repeat_eliminated'])}|"
                     f"{truth(row['global_same_type_repeat_free'])}|{truth(row['repeat_relocated'])}|{truth(novel)}|")
    if not measured:start.append('|—|—|—|—|—|—|—|')
    known=[t for t in targets if t['oracle_success'] is not None]
    tally=Counter(t['outcome'] for t in known)
    disagreed=[t for t in known if t['outcome']=='within_target_position_disagreement']
    changed=sum(r['final_ids_changed'] for r in saved.values())
    changed_not_repaired=sum(r.get('final_ids_changed') is True and r.get('target_repeat_eliminated') is False for r in candidates)
    moved=sum(r.get('repeat_relocated') is True for r in candidates)
    restored=sum(r['original_token_restored'] for r in saved.values())
    multi_known=sum(t['assessable_positions']>1 for t in known)
    start+=['',
        f"可判定 {len(known)} 个状态·目标，其中 {multi_known} 个有至少两个可判定位置。"
        f"既有成功位置也有失败位置的目标 {len(disagreed)} 个，已测位置全失败 "
        f"{tally['all_tested_unsuccessful']} 个，全成功 {tally['all_tested_successful']} 个，"
        f"另有 {tally['partly_unknown']} 个目标含不可判定位置。已测位置全失败只能表述为面板内结果。",
        f"在 {measured} 次有效干预中，原 Token 恢复 {restored} 次、变化 {changed} 次。"
        f"Token 变化但目标仍在 {changed_not_repaired} 条，确认同签名新迁移 {moved} 条。",'']
    for t in disagreed:
        group=[r for r in candidates if (r['case_id'],r['target_type'],r['target_chars'])==(t['case_id'],t['kind'],t['target_location'])]
        successes=[r['token_position'] for r in group if r.get('target_repeat_eliminated') is True]
        failures=[r['token_position'] for r in group if r.get('target_repeat_eliminated') is False]
        target=group[0]['target_text'].replace('\n','\\n')
        start.append(f"- {t['case_id']} 的目标「{target}」。成功位置 {successes}，失败位置 {failures}。")
    if disagreed:start.append('')
    if complete:
        example_keys=['Vanilla_S32_022_p110_f4_real','CoTA++_S32_014_p004_f4_real','Vanilla_S32_093_p066_f4_real']
        examples=[
            ('you can see trees…','You can see trees…','Token 变化，大小写归一后整句循环保留。'),
            ('in the center of of the court','in the center of the the court','原 R1 消失，同时形成新的 R1，全文 R1 保留。'),
            (r'\n\n\n',r'\n \n','异常换行消失。'),
        ]
        start+=['### 固定输出示例','','|状态及位置|原文 → 干预后|全文判定|','|---|---|---|']
        for key,(before,after,finding) in zip(example_keys,examples):
            row=saved[key]
            display=lambda s:s.replace('…','').replace(r'\n','\n')
            assert display(before) in row['original_text'] or display(before).capitalize() in row['original_text']
            assert display(after) in row['final_text'] or display(after).capitalize() in row['final_text']
            start.append(f"|{row['case_id']}，{row['position']}|`{before}` → `{after}`|{finding}|")
        start.append('')
    start+=['只在重解码后通过 IDs 回环、且目标首副本和后续副本能重新锚定时判断目标消失。'
        '迁移要求原位置的目标消失且同签名事件出现在原先未出现的位置。新增指标逐类比较事件签名和位置。'
        '无法保证对齐的锚点或新增事件记为未知。全文同步报告同类重复是否仍在。','',
        '## B · 位置角色比较','',
        '|角色|候选角色行|合法|有效|目标消失 / 可判定|同类全无 / 有效|原 ID 恢复 / 有效|迁移 / 可判定|任一新增 / 可判定|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|',
        table(strategy,lambda r:f"|{r['role']}"+ab(r)),'',
        '同一位置可能同时携带多个角色标签，只执行一次。Low-confidence 使用 P5-V 存档的 Real 未遮盖 probe 中当前旧 Token 概率。'
        '这份概率是在终态重算时估计的，生成提交时的概率未保存。Random 从同一目标的合法后续副本位置内按冻结种子抽样。'
        'Visual-word 沿用原候选词标注，词面角色与图像事实分别判断。','',
        '|同目标角色比较|异位置可判定|同位置共享|左独胜 / 右独胜|都成功 / 都失败|',
        '|---|---:|---:|---:|---:|',
        table(pairs,lambda r:f"|{r['left']} / {r['right']}|{r['distinct_positions']}|{r['shared_position']}|"
                            f"{r['left_only']} / {r['right_only']}|{r['both']} / {r['neither']}|"),'',
        '共享位置单列。相同状态内的观测和同图相关观测不能视为独立样本。','',
        '## C · 重复类型','',
        '|类型|候选行|合法|有效|目标消失 / 可判定|同类全无 / 有效|原 ID 恢复 / 有效|迁移 / 可判定|任一新增 / 可判定|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|',
        table(types.items(),lambda row:f"|{TYPES[row[0]]}"+ab(row[1])),'']
    for kind in ('S','W','P'):
        s=types[kind]
        start.append(f"- {TYPES[kind]}覆盖 {s['independent_states']} 个状态、{s['independent_images']} 张图。")
    tested_w=Counter(row['target_label'] for row in candidates if row['status']=='measured' and row['target_type']=='W')
    if tested_w:
        start.append(f"- 词 / 短语类本轮实测目标为 {'、'.join(f'{k} {v} 个' for k,v in tested_w.items())}。"
                     'R2 纳入新增重复检测。本轮的冻结干预目标全部是 R1。')
    start+=['- 普通视觉幻觉候选仍待图像事实核验，表中留空表示没有可用对照。','',
        f"{len(review)} 次 Token 改变的前后文本已保存供图像审阅。视觉事实审阅为待审，重复消失与视觉质量需要分别评定。",'',
        '## D · 已测试位置 Oracle','',
        f"按固定目标统计 Oracle **{sum(t['oracle_success'] for t in known)}/{len(known)}**。"
        f"按状态聚合，至少有一个目标在已测位置修复的状态为 **{sum(any(v) for v in oracle_by_state.values())}/{len(oracle_by_state)}**。"
        'Oracle 只覆盖本轮实际测试的候选。','',
        '|角色|同目标可比数|角色成功|已测 Oracle 成功|Oracle 多出的成功|',
        '|---|---:|---:|---:|---:|',table(oracle,lambda r:f"|{r['role']}|{r['targets']}|{r['successful']}|"
                                        f"{r['oracle_successful']}|{r['additional_oracle_success']}|"),'']
    low_random=next(x for x in pairs if x['left']=='Low-confidence' and x['right']=='Random')
    low=next(x for x in oracle if x['role']=='Low-confidence')
    standard_roles=[row for row in strategy if row['role']!='Visual-word']
    role_restoration='、'.join(f"{row['role']} {div(row['original_restored'],row['valid'])}" for row in standard_roles)
    repair_counts={(r['target_eliminated'],r['target_assessable']) for r in standard_roles}
    if len(repair_counts)==1:
        successes,denominator=next(iter(repair_counts))
        repair_summary=f'五种常规规则的目标修复均为 {div(successes,denominator)}。'
    else:
        repair_summary='各角色目标修复及分母见上表。'
    start+=['## 成本与结论','']
    if complete:
        total=complete['intervention_forward']+complete['control_forward']+complete['repeat_gate_forward']
        times=[row['latency_seconds'] for row in saved.values()]
        start+=[f"实测共 **{total} 次 Forward**，其中位置干预 {complete['intervention_forward']} 次、"
                f"NoEdit {complete['control_forward']} 次、首位置重复验收 {complete['repeat_gate_forward']} 次。"
                f"原图准备 {complete['vision_preparations']} 次。总运行时间 {complete['wall_seconds']:.1f} 秒，"
                f"单位置干预中位耗时 {median(times):.2f} 秒，"
                f"记录到的峰值已分配显存 {complete['peak_observed_allocated_MiB']:.0f} MiB。"
                '分支延迟和保留显存见逐位置 CSV，视觉准备和模型加载分列。该成本适用于固定状态诊断。','']
    q1='SUPPORTED' if disagreed else 'NOT_SUPPORTED' if multi_known else 'INCONCLUSIVE'
    q3='SUPPORTED' if low['additional_oracle_success'] else 'INCONCLUSIVE'
    kind_summary='、'.join(f'{TYPES[k]} {div(types[k]["target_eliminated"],types[k]["target_assessable"])}' for k in ('S','W','P'))
    start += [
        f"- **Q1 · {q1}**。同一状态、同一目标的异位置比较中，{len(disagreed)}/{multi_known if multi_known else '无可判定分母'} 个目标出现成败分歧。",
        f"- **Q2 · INCONCLUSIVE（位置总体排序）**。实测 {restored}/{measured} 恢复原 ID。"
        f'角色恢复分别为 {role_restoration}。{repair_summary}'
        '多数目标共享同一位置。Visual-word 的实测覆盖见上表。',
        f"- **Q3 · {q3}（面板内选位差距）**。Low-confidence 比已测 Oracle 少修复 {low['additional_oracle_success']}/{low['targets']} 个可比目标。"
        f"与 Random 在异位置的同目标比较为各自独胜 {low_random['left_only']}/{low_random['right_only']}，独立比较分母 {low_random['distinct_positions']}。"
        '无法据此确定低置信度在新样本上的排序。',
        f"- **Q4 · INCONCLUSIVE（类型差异）**。同口径的目标修复为 {kind_summary}。"
        '各类样本少且可选位置覆盖不同，普通幻觉缺少确认对照。',
        f"- **Q5 · INCONCLUSIVE（联合 Remasking 收益）**。{'面板内的异位置成败分歧支持继续做固定配对。' if disagreed else '两个句子目标均值得保留为候选，原定的联合实验触发条件尚未满足。需要先补足可测试单点的覆盖。'}"
        '联合诊断需分别回答是否超出单点修复和是否超出 Mask 数量效应。本轮没有执行联合干预。','',
        '原图、原文及候选位置见[图文审阅页](e2a_case_review.html)，'
        '完整中间状态见[逐位置结果](e2a_results.jsonl)，运行证据见[清单](e2a_manifest.json)。']
    (HERE/'e2a_report.md').write_text('\n'.join(start)+'\n')


if __name__=='__main__':
    main()
