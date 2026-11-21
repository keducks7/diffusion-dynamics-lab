"""Check frozen probe coverage, publish E4-1 evidence and apply the fixed gate."""
import base64
from collections import Counter
from html import escape
import json
import math
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
E40=BASE/'E4-0'
sys.path[:0]=[str(E40),str(BASE/'e3'),str(BASE/'e2b'),str(BASE)]
from audit_trajectory import csv_write, read, sha, write
from e1 import EOS, MASK, TOKENIZER
from freeze import validate_chain
from judgment import assess
from tokenizers import Tokenizer

PLAN=read(HERE/'input.json')
LOCK=read(HERE/'source_lock.json')
assert sha((HERE/'input.json').read_bytes())==LOCK['frozen_input_sha256']
assert sha((HERE/'reuse.json').read_bytes())==LOCK['reused_branches_sha256']
REUSE=read(HERE/'reuse.json')
RULE=PLAN['rule']
MARK={True:'是', False:'否', None:'—'}


def artifact_sha(path):
    return sha(path.read_bytes())


def signed(x):
    return f'{x:+.4f}'


def table(headers, rows):
    lines = [headers, ['---'] * len(headers), *rows]
    return '\n'.join('| ' + ' | '.join(str(value).replace('|', r'\|') for value in row) + ' |'
                     for row in lines)


def dump_jsonl(path,rows):
    path.write_text(''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in rows))


def verified_run(name):
    p=HERE/name
    launcher=read(p/'launcher_state.json')
    assert launcher['stage']=='complete' and launcher['returncode']==0 and launcher['resource_abort'] is None
    state=p/'run'
    artifact_hashes=read(p/'remote_hashes.json')
    for key,expected in artifact_hashes.items():
        assert artifact_sha(p/key)==expected,key
    deploy=read(p/'deployment.json')
    for key,path in [('worker.py',HERE/'worker.py'),('phase_runner.py',HERE/'phase_runner.py'),
                     ('source_lock.json',HERE/'source_lock.json')]:
        assert deploy['source_sha256'][key]==artifact_sha(path)
    runtime=read(state/'environment.json')
    assert runtime['extra_gpu_original_generations']==0
    assert runtime['core_sha256']==LOCK['core_sha256']
    assert runtime['forward_source_sha256']==LOCK['live_original_forward_sha256']
    assert read(state/'sampler.json')['source_sha256']==LOCK['live_original_sampler_sha256']
    assert read(p/'weight_verification.json')['verified']
    for case,s in PLAN['states'].items():
        vision=read(state/'vision'/f'{case}.json')
        expected=s['source_vision']
        for key in ('image_sha256','image_size','processor_class','input_ids','prompt_sha256',
                    'expanded_prompt_tokens','vision_tokens','attention_implementation','rope_theta'):
            assert expected[key]==vision[key],(case,key)
    return launcher,runtime,read(state/'complete.json')


def probe_rows():
    launcher,env,complete=verified_run('e41')
    run=HERE/'e41/run'
    anchors=read(run/'anchor_checks.json')
    assert len(anchors)==2 and all(a['passed'] and a['max_abs_delta']<=1e-6 for a in anchors.values())
    all_rows=[]
    counts=Counter()
    for case,s in PLAN['states'].items():
        items=[t for t in PLAN['targets']+PLAN['normal'] if t['case_id']==case]
        masks=read(run/'probes'/f'{case}.json')
        assert set(masks)=={','.join(map(str,ps)) for item in items for ps in item['arms'].values()}
        counts.update({source:n for source,n in Counter(r['source'] for r in masks.values()).items()})
        choice=PLAN['candidates'][case]
        x=s['trace'][choice['step_index']-1]['after']
        for item in items:
            for arm,ps in item['arms'].items():
                key=','.join(map(str,ps))
                r=masks[key]
                expected=[MASK if i in ps else value for i,value in enumerate(x)]
                assert expected==r['initial_ids_after_remask']==r['first_frame']['before']
                assert expected[-1]==EOS and all(x[p]!=MASK for p in ps)
                assert r['first_frame']['forward']==choice['step_index']+1
                if r['source']=='E4-0':
                    assert r==REUSE['probes'][case][key]
                p=item['target']
                assert p in ps and x[p]==item['old_token_id']
                raw,sampler=[r['masked_probe'][pol][str(p)].copy() for pol in ('raw_model','sampler_constrained')]
                for v in (raw,sampler):
                    logp=math.log(v['p_old_masked'])
                    assert math.isclose(logp,v.get('log_p_old_masked',logp),abs_tol=1e-10)
                    v['log_p_old_masked']=logp
                    assert v['entropy']>=0 and v['old_token_rank']>=1
                    assert v['argmax_equals_old']==(v['top1_token_id']==x[p])
                    assert 0<=v['top2_probability']<=v['top1_probability']<=1
                all_rows.append({**{k:v for k,v in item.items() if k not in ('arms','windows','feature','reference_feature')},
                    'arm':arm,'new_masks':ps,'mask_count':len(ps),
                    'full_input_mask_count':expected.count(MASK),'source':r['source'],
                    'budget_of_this_mask_set':1,
                    **raw,**{f'sampler_{k}':v for k,v in sampler.items()},
                    'first_forward_commits_target':p in r['first_frame']['positions'],
                    'latency_ms':r['latency_seconds']*1000 if 'latency_seconds' in r else None,
                    'peak_allocated_MiB':r.get('peak_allocated_MiB'),'peak_reserved_MiB':r.get('peak_reserved_MiB')})
    assert len(all_rows)==44 and sum(counts.values())==complete['unique_mask_sets']==40
    assert counts['E4-0']==complete['archive_probe_reuses']
    assert counts['fresh_E41']+counts['fresh_E41_anchor']==complete['text_forward']
    return all_rows,launcher,env,complete,anchors


def compute_effects(rows):
    repeats=[]
    normal=[]
    for item in PLAN['targets']+PLAN['normal']:
        p=item['target']
        case=item['case_id']
        group={r['arm']:r for r in rows if r['case_id']==case and r['target']==p and r['phase']==item['phase']}
        controls=[c for c in PLAN['controls'] if c['case_id']==case and c['target']==p and c['phase']==item['phase']]
        matched=next(c for c in controls if c['arm']=='A2')
        local=next(c for c in controls if c['arm']=='A3')
        out=dict(case_id=case,step_index=item['step_index'],target=p,target_word=item['target_word'],
            target_commit_step=item['target_commit_step'],copy=item.get('copy'),
            matched_position=matched['position'],local_position=local['position'],
            control_balance=matched['within_frozen_balance_limits'],control_match=matched,
            visible_repeat_copies=item.get('visible_repeat_copies'),
            terminal_copy_count=item.get('terminal_copy_count'),
            delta_local=group['A2']['log_p_old_masked']-group['A3']['log_p_old_masked'],
            drop_local_vs_matched=group['A2']['p_old_masked']-group['A3']['p_old_masked'])
        for arm,r in group.items():
            out.update({f'{arm}_{key}':r[key] for key in ('p_old_masked','log_p_old_masked','entropy',
                'argmax_equals_old','old_token_rank','top1_probability','top1_top2_margin','top1_token_id')})
        if item['phase']=='normal':
            out.update(repeat_reference=item['repeat_reference'],target_matching_features=item['feature'],
                       repeat_matching_features=item['reference_feature'],background_events=item['background_events'],
                       visual_factuality=item['visual_factuality'])
            normal.append(out)
        else:
            out.update(delta_copy=group['A2']['log_p_old_masked']-group['A1']['log_p_old_masked'],
                drop_copy_vs_matched=group['A2']['p_old_masked']-group['A1']['p_old_masked'],
                drop_copy_vs_target=group['A0']['p_old_masked']-group['A1']['p_old_masked'],
                drop_copy_vs_local=group['A3']['p_old_masked']-group['A1']['p_old_masked'],
                copy_textual_order=item['copy_textual_order'],visible_other_after_target_plus_copy=item['visible_other_after_target_plus_copy'],
                copy_commit_step=item['copy_commit_step'],target_copy_distance=item['target_copy_distance'])
            repeats.append(out)
    return repeats,normal


def gate42(repeats):
    s=RULE['substantial_pair']
    c=RULE['replicated_specificity']
    substantial=[r for r in repeats if r['control_balance'] and
        r['delta_copy']>=s['min_log_ratio'] and r['drop_copy_vs_matched']>=s['min_drop_vs_matched'] and
        r['drop_copy_vs_target']>=s['min_drop_vs_target_only']]
    flips=[r for r in repeats if r['control_balance'] and r['A0_argmax_equals_old'] and
           r['A2_argmax_equals_old'] and not r['A1_argmax_equals_old']]
    specificity=[r for r in repeats if r['control_balance'] and
        r['drop_copy_vs_matched']>=c['min_drop_vs_matched'] and r['drop_copy_vs_local']>=c['min_drop_vs_local']]
    consistent=len(specificity)>=c['min_targets'] and len({r['case_id'] for r in specificity})>=c['min_cases']
    accepted=bool(substantial or flips or consistent)
    return dict(passed=accepted,eligible_to_run_K2=accepted,
        candidate_sha256=LOCK['frozen_input_sha256'],expected_candidate_sha256=LOCK['frozen_input_sha256'],
        substantial_pair=[(r['case_id'],r['target']) for r in substantial],
        control_checked_top1_flip=[(r['case_id'],r['target']) for r in flips],
        consistent_more_than_both_controls=consistent,
        over_both_control_targets=[(r['case_id'],r['target']) for r in specificity],
        applied_rule=RULE,context_effects_sha256=artifact_sha(HERE/'e41_context_effects.csv'))


def fmt(values):
    return ' / '.join(f'{v:.6f}' for v in values)


def effect_table(rows,arms):
    header=['位置','原词','对照位置','p(old) '+ '/'.join(arms),'原 ID 排名','熵','Δlocal']
    if 'A1' in arms:
        header+=['对应位置','Δcopy','copy−matched 降幅 pp','copy−local 降幅 pp','匹配门槛']
    data=[]
    for r in rows:
        vals=[r['target'],r['target_word'],f"{r['matched_position']} / {r['local_position']}",
              fmt(r[f'{a}_p_old_masked'] for a in arms),
              ' / '.join(str(r[f'{a}_old_token_rank']) for a in arms),
              fmt(r[f'{a}_entropy'] for a in arms),signed(r['delta_local'])]
        if 'A1' in arms:
            vals += [r['copy'],signed(r['delta_copy']),signed(100*r['drop_copy_vs_matched']),
                     signed(100*r['drop_copy_vs_local']),MARK[r['control_balance']]]
        data.append(vals)
    return table(header,data)


def e41_report(repeats,normal,gate,launcher,cost):
    lines=['# E4-1 · 重复副本与语言上下文的固定状态依赖','',
           '概率来自真实含 MASK 的首个 Forward。主表使用完整词表分布，熵单位为 nat。所有位置为零基生成 Token 索引。A0 只遮盖目标，A1 同时遮盖另一个副本的对应 ID，A2 加一个冻结的匹配位置，A3 加当前副本内的邻词。Δcopy = ln p(A2) − ln p(A1)，Δlocal = ln p(A2) − ln p(A3)。正的百分点差表示遮盖对应副本比该对照更能降低旧 ID 概率。','',
           '## E4-1A · 对应副本与同 K 对照']
    for case in PLAN['states']:
        sel=[r for r in repeats if r['case_id']==case]
        lines+=['',f'### {case} · Step {sel[0]["step_index"]}','',effect_table(sel,('A0','A1','A2','A3'))]
    lines+=['','### 所有匹配位置的差异','',
        table(['状态／目标','A2 位置与词','A2／跨副本角色','距离 A2／对应','提交置信度差','提交步差','邻域 MASK 数差','词边界相同','门槛内'],
              [(r['case_id'][-3:]+'/'+str(r['target']),f"{c['position']} {c['word']}",
                f"{c['role']} / {next(a['role'] for a in PLAN['controls'] if a['phase']=='repeat' and a['case_id']==r['case_id'] and a['target']==r['target'] and a['arm']=='A1')}",
                f"{c['distance']} / {c['reference_distance']}",f"{c['native_commit_confidence_difference']:.4f}",
                c['commit_step_difference'],c['mask_density_difference'],MARK[c['whole_word_equal']],
                MARK[c['within_frozen_balance_limits']]) for r in repeats for c in [r['control_match']]]),
        '',
        '## E4-1B · 普通文本位置']
    for case in PLAN['states']:
        sel=[r for r in normal if r['case_id']==case]
        lines+=['',f'### {case} · Step {sel[0]["step_index"]}','',effect_table(sel,('A0','A2','A3'))]
    pos=sum(r['delta_copy']>0 for r in repeats)
    neg=sum(r['delta_copy']<0 for r in repeats)
    below_target=sum(r['drop_copy_vs_target']>0 for r in repeats)
    top1=sum(r['A1_argmax_equals_old'] for r in repeats)
    compared=[r for r in repeats if r['drop_copy_vs_matched']>=.20]
    large_drop = (f'其中 {sum(r["A1_argmax_equals_old"] for r in compared)}/{len(compared)} 仍为 Top-1。'
                  if compared else '')
    best=max(repeats,key=lambda r:r['drop_copy_vs_matched'])
    low=min(repeats,key=lambda r:r['drop_copy_vs_matched'])
    localmin,localmax=min(r['drop_local_vs_matched'] for r in normal),max(r['drop_local_vs_matched'] for r in normal)
    changed=[r for r in repeats if abs(r['drop_copy_vs_target'])>=.01]
    lines+=['','## 发现的现象','',
        f'- 与 A0 比，A1 有 {below_target}/8 个位置降低旧 ID 概率，{len(changed)}/8 的变化绝对值至少 1 个百分点。与同 K 的 A2 比，Δcopy 正 {pos}/8，负 {neg}/8。概率差范围 {100*low["drop_copy_vs_matched"]:+.3f} 至 {100*best["drop_copy_vs_matched"]:+.3f} 个百分点。',
        f'- A1 中 {top1}/8 个旧 ID 仍为 Top-1。相较 A2，下降至少 20 个百分点的有 {len(compared)}/8。{large_drop}熵和候选排名分别保存，排名为 1 表示没有候选 logit 高于原 ID。',
        f'- 普通位置的局部消融相对其同 K 对照，下降范围为 {100*localmin:+.3f} 至 {100*localmax:+.3f} 个百分点。四个普通位置自身的 ±2 Token 邻域均避开已有重复事件标注。两段描述整体仍带有重复，007 位置 125 所在句保留了更前面的相邻词重复，事实质量 pending。',
        '',
        '### 双向效应与当前可见副本','',
        table(['状态','目标↔对应','第一→第二目标的 Δcopy','第二→第一目标的 Δcopy',
               '其他 5-Token 窗口保留数','冻结窗口可见数','终态副本数'],
              [(case[-3:],f'{i} ↔ {j}',signed(b['delta_copy']),signed(a['delta_copy']),
                f"{a['visible_other_after_target_plus_copy']} / {b['visible_other_after_target_plus_copy']}",
                f"{a['visible_repeat_copies']} / {b['visible_repeat_copies']}",
                a['terminal_copy_count'])
              for case in PLAN['states'] for a in repeats if a['case_id']==case and a['copy_textual_order']==1
              for i,j in [(a['target'],a['copy'])] for b in repeats if b['case_id']==case and b['target']==j]),'',
        '方向表中的箭头从移除的来源指向接受测量的目标。一对方向共享同一个 A1 Forward，两个目标的读数各自保留。007 的 54、66、78 三处短语副本在 Step17 尚未完整提交，实际可见的相同窗口只来自前两处。在双方对应位置同时 MASK 后，没有第三处可见窗口保持完整。',
        '',
        '## 可能机制','',
        '固定 (x_t) 后只改变第二个 MASK 位置，可以测量目标分布对该位置输入的条件依赖。原 ID 概率下降时仍有可能保持最高排名。在线续推是否回填旧 ID 还取决于提交配额和剩余步数。',
        '',
        '## 替代解释','',
        '比较位置使用已归档的提交时置信度作为匹配代理，两处历史值来自不同时间点。词类由预先声明的粗粒度规则生成，距离按绝对 Token 索引计算。局部臂刻意比跨副本近，并可能分别移除冠词、介词或视觉内容词。这些差异可使普通语法和语义补全产生较大效应。普通文本臂未设置相同词的跨距离复本，无法完整隔离重复特异性。',
        '',
        '## 证据边界','',
        f'独立图像数为 2。32 个重复目标臂读数、12 个普通目标臂读数合计 {cost["unique_mask_sets"]} 种输入，其中新文本 Forward {cost["text_forward"]} 次、E4-0 概率复用 {cost["archive_probe_reuses"]} 组，另准备真实图像嵌入 {cost["vision_preparations"]} 次。E4-0 两条原生续推及 23 个剩余帧重新核验归档，两个状态各用本轮已需的一个 Mask 集合与历史首帧核对。一个 Probe 的首帧提交记录仅供对齐，续推结局由 E4-2 单列。GPU 为 22372 卡 {launcher["card"]["index"]}，完整计算进程快照保存在 manifest。',
        '',
        '## 统一研究判断及 E4-2 判据','',
        '在首次计算前冻结。三条启动路径任一满足即可：① A1 比 A2 低至少 10 个百分点、Δcopy ≥ ln(1.25)，且比 A0 低至少 5 个百分点。② A0 和 A2 保持旧 ID 第一，A1 翻转。③ 两张图各至少有一个目标，A1 同时比 A2、A3 低至少 5 个百分点。三条都要求 A2 满足预设匹配门槛，门槛覆盖内容词/功能词、提交置信度、距离和局部 MASK 数。它用于小样本诊断，不作统计显著性门槛。','',
        table(['预登记启动条件','观测'],[
            ('单点达到显著量级',gate['substantial_pair']),
            ('同 K 对照核验后 Top-1 翻转',gate['control_checked_top1_flip']),
            ('两个案例中相对两对照方向一致',MARK[gate['consistent_more_than_both_controls']]),
            ('E4-2 K2 启动',MARK[gate['passed']]),
        ]),'',
        '若进入 K2，仅当跨副本臂合法完成且消除目标、两个单副本和匹配随机对照均保留目标，才在该状态执行已冻结的 K4。',
        '',
        '[完整概率与 Top-1](e41_masked_probabilities.csv) · [逐目标效应](e41_context_effects.csv) · [对照位置及属性](e41_controls.csv) · [普通文本结果](e41_normal_controls.csv) · [图文](case_review.html)',
    ]
    (HERE/'e41_report.md').write_text('\n'.join(lines)+'\n')


def online_rows():
    launcher,env,cost=verified_run('e42')
    paths=sorted((HERE/'e42/run/branches').glob('*.json'))
    tk=Tokenizer.from_file(str(TOKENIZER))
    special={i for i,v in tk.get_added_tokens_decoder().items() if v.special}
    special.update((MASK,EOS,126081,126080,126346,126347))
    output=[]
    for path in paths:
        r=read(path)
        case=r['case_id']
        state=PLAN['states'][case]
        choice=PLAN['candidates'][case]
        step=choice['step_index']
        x=state['trace'][step-1]['after']
        k=r['K']
        positions=[] if k==0 else PLAN['online'][case][str(k)][r['control']]
        validate_chain(r,x,state['raw_ids'],step,positions,MASK,special)
        metrics=assess(tk,state,dict(raw_ids_after=r['raw_ids_after'],metrics_after={'text':r['final_text']}))
        assert all(r[a]==v for a,v in metrics.items() if a!='visual_quality')
        if r['source']=='E4-0':
            old=REUSE['continuations'][case]['' if k==0 else ','.join(map(str,positions))]
            assert all(r[key]==value for key,value in old.items() if key not in ('source','K'))
        if k==2 and r['control']=='cross':
            p41=read(HERE/'e41/run/probes'/f'{case}.json')[','.join(map(str,positions))]
            for p in positions:
                prior=p41['masked_probe']['raw_model'][str(p)]
                now=r['masked_probe']['raw_model'][str(p)]
                assert abs(prior['p_old_masked']-now['p_old_masked'])<=1e-6 and prior['top1_token_id']==now['top1_token_id']
        r.update(state_step=step,status='measured',visual_facts='pending',semantic_errors='pending',information_loss='pending',
                 historical_baseline_R3=True,full_text_changed=r['raw_ids_after']!=state['raw_ids'],
                 first_p_old={p:r['masked_probe']['raw_model'][str(p)]['p_old_masked'] for p in positions},
                 first_old_rank={p:r['masked_probe']['raw_model'][str(p)]['old_token_rank'] for p in positions},
                 visual_quality='pending',image_id=state['image_id'],effective_length=r['eos_position'],
                 remaining_masks=r['raw_ids_after'].count(MASK),additional_probe_cost=0,latency_ms=r['latency_seconds']*1000)
        output.append(r)
    assert len([r for r in output if r['K']==2])==8
    assert len([r for r in output if r['K']==0])==2
    assert len(output)==len(cost['branches'])+2
    assert sum(r['actual_remaining_forward'] for r in output if r['source']=='fresh_E42')==cost['text_forward']
    return output,dict(cost=cost,launcher=launcher,environment=env)


ONLINE_COLS=('case_id','image_id','state_step','K','control','status','positions','source',
    'first_p_old','first_old_rank','original_token_restored_count','target_sentence_repeat_eliminated','global_r3_free',
    'new_r1','new_r2','new_r3','same_sentence_repeat_relocated','normalized_target_copies_unchanged',
    'normalized_full_text_changed','full_text_changed','valid_completion','eos_position','remaining_masks',
    'effective_length','actual_remaining_forward','actual_total_trajectory_forward','additional_probe_cost','latency_ms',
    'peak_allocated_MiB','peak_reserved_MiB','visual_quality','semantic_errors','visual_facts','information_loss','reason')


def e42_report(results,evidence,gate):
    if not results:
        state=('等待显卡或结果同步。尚未生成续推结果。' if gate['passed'] else
               'E4-1 的三条预登记机制门槛均未通过。E4-2 的 K2、K4 均未运行。')
        lines=['# E4-2 · 跨副本联合 Remasking','',
            '## 冻结的实验配置','',
            table(['状态','Step','K','跨副本','副本一','副本二','匹配随机','实测状态'],
                [(c[-3:],PLAN['candidates'][c]['step_index'],k,v['cross'],v['within_first'],v['within_second'],
                  v['matched_random'],'待资源' if gate['passed'] and k=='2' else '未运行')
                 for c,by_k in PLAN['online'].items() for k,v in by_k.items()]),'',
            '## 发现的现象','',state,'',
            '## 可能机制与替代解释','',
            'E4-1 的首帧概率和排名描述不同 MASK 条件下的分布。它们可能影响回填，回填、整句重复和全文重复的结局需要续推实测。',
            '', '## 证据边界与研究判断','',
            'INCONCLUSIVE。跨副本联合策略的修复收益未测。位置和判据已在首次 Forward 前冻结。']
    else:
        cross=[r for r in results if r['K']==2 and r['control']=='cross']
        fixed=sum(r['target_sentence_repeat_eliminated'] is True for r in cross)
        lines=['# E4-2 · 跨副本联合 Remasking','',
            '## 固定状态、同 K、等预算结果','',
            table(['状态','K','分支','位置','旧 ID 恢复','目标消失','全文 R3 无','新 R1/R2/R3','迁移',
                   '目标锚点词序不变','合法','余量／总 NFE','延迟 ms','峰值预留 MiB','来源'],
                [(r['case_id'][-3:],r['K'],r['control'],r['positions'],
                  f"{r['original_token_restored_count']}/{r['K']}" if r['K'] else '—',
                  MARK[r['target_sentence_repeat_eliminated']],MARK[r['global_r3_free']],
                  '/'.join(MARK[r[k]] for k in ('new_r1','new_r2','new_r3')),
                  MARK[r['same_sentence_repeat_relocated']],MARK[r['normalized_target_copies_unchanged']],
                  MARK[r['valid_completion']],f"{r['actual_remaining_forward']} / {r['actual_total_trajectory_forward']}",
                  f"{r['latency_ms']:.2f}",f"{r['peak_reserved_MiB']:.1f}",r['source']) for r in results]),'',
            '## 发现的现象','',
            f'K2 跨副本臂目标消失 {fixed}/{len(cross)}，全文 R3 消失 {sum(r["global_r3_free"] for r in cross)}/{len(cross)}。'
            f'K4 执行 {sum(not v for v in evidence["cost"]["k4_skipped"].values())}/2 个状态，按 K2 的预登记门槛判定。','',
            '## 可能机制与替代解释','',
            '跨副本同时撤销可能改变生成区其他未提交位置的填充。提交配额在相同计算预算下重新分配。首帧分布、被撤销 Token 回填、归一化句子变化和全文重复分别解读。007 仍可能由其余句簇触发全文 R3。',
            '','## 证据边界','',
            f'新文本 Forward {evidence["cost"]["text_forward"]} 次，无在线分支额外 Probe Forward。E4-1 成本单列。所有完整续推从真实中间状态继续，轨迹总预算 32 次。旧 E4-0 分支仅在相同状态、图像、位置和续推策略下复用。视觉事实、信息损失和语义错误均待审阅。','',
            '## 统一研究判断及后续计划','',
            ('NOT_SUPPORTED。固定 K2 跨副本臂未见目标修复。' if not fixed else
             '观察到目标改善，是否具有修复优势仍取决于同 K 对照与全文 R3。视觉质量待审。'),'',
            '[在线逐步轨迹](e42_interventions.jsonl) · [完整结果表](e42_results.csv) · [原图和输出](case_review.html)']
    (HERE/'e42_report.md').write_text('\n'.join(lines)+'\n')


def review(rows,online):
    result=['<!doctype html><html lang="zh"><meta charset="utf-8"><title>E4-1 / E4-2 案例</title>',
        '<style>body{font:16px system-ui;line-height:1.5;max-width:1100px;margin:2rem auto;padding:1rem}img{max-height:400px;max-width:100%}pre{white-space:pre-wrap}mark{background:#ffd76c}article{border:1px solid #aaa;padding:1rem;margin:1rem 0}</style>',
        '<h1>E4-1 / E4-2 原图与干预案例</h1><p>黄色标记原始整句重复。E4-1 是首帧概率诊断。</p>']
    tk=Tokenizer.from_file(str(TOKENIZER))
    for case,state in PLAN['states'].items():
        image=BASE/state['image_path']
        data=image.read_bytes()
        assert sha(data)==state['image_sha256']
        img=base64.b64encode(data).decode()
        original=state['original_text']
        (a,b),(c,d)=state['target']['span_chars']
        highlighted=escape(original[:a])+'<mark>'+escape(original[a:b])+'</mark>'+escape(original[b:c])+                    '<mark>'+escape(original[c:d])+'</mark>'+escape(original[d:])
        result.extend([f'<section><h2>{case} · 图 {state["image_id"]}</h2>',
            f'<img src="data:image/jpeg;base64,{img}" alt="COCO {state["image_id"]}">',
            f'<p>Prompt · {escape(state["prompt"])}</p><pre>{highlighted}</pre>',
            '<h3>首帧条件概率</h3><table><thead><tr><th>目标</th><th>分支</th><th>遮盖位置</th><th>旧 ID 概率</th><th>最高概率词</th></tr></thead><tbody>'])
        for r in (r for r in rows if r['case_id']==case):
            top=escape(tk.decode([r['top1_token_id']],skip_special_tokens=False))
            result.append(f'<tr><td>{r["target"]} {escape(r["target_token"])}</td><td>{r["arm"]}</td>'
                          f'<td>{r["new_masks"]}</td><td>{r["p_old_masked"]:.6f}</td><td>{top}</td></tr>')
        result.append('</tbody></table><h3>在线续推</h3>')
        branches=[r for r in online if r['case_id']==case]
        if not branches:
            result.append('<p>无实测续推输出。</p>')
        for r in branches:
            edits=[i for i,(a,b) in enumerate(zip(state['raw_ids'],r['raw_ids_after'],strict=True)) if a!=b]
            result.append(f'<article><h4>K={r["K"]} · {escape(r["control"])}</h4><p>遮盖位置 {r["positions"]}。'
                          f'相对原终态变化的位置 {edits}。目标消失 {MARK[r["target_sentence_repeat_eliminated"]]}，'
                          f'全文 R3 无 {MARK[r["global_r3_free"]]}。视觉事实待审。</p><pre>{escape(r["final_text"])}</pre></article>')
        result.append('</section>')
    result.append('</html>')
    (HERE/'case_review.html').write_text('\n'.join(result))


def judgments(repeats,normal,gate,online):
    sizeable=[r for r in repeats if abs(r['drop_copy_vs_target'])>=.01]
    positive=[r for r in repeats if r['drop_copy_vs_target']>=.01]
    beats_both=[r for r in repeats if r['drop_copy_vs_matched']>=.05 and r['drop_copy_vs_local']>=.05]
    distinct_cases=len({r['case_id'] for r in beats_both})
    controls=[r for r in normal if abs(r['drop_local_vs_matched'])>=.01]
    cross=[r for r in online if r['K']==2 and r['control']=='cross']
    paired_advantage=[]
    for r in cross:
        peers=[p for p in online if p['K']==2 and p['case_id']==r['case_id'] and p['control']!='cross']
        assert len(peers)==3
        if r['target_sentence_repeat_eliminated'] is True and all(p['target_sentence_repeat_eliminated'] is False for p in peers):
            paired_advantage.append(r['case_id'])
    if not cross:
        repair=('INCONCLUSIVE','E4-2 未运行。当前只测了首帧概率和排名，续推中的回填与目标重复消除未测。')
    else:
        fixed=sum(r['target_sentence_repeat_eliminated'] is True for r in cross)
        repair=('SUPPORTED' if paired_advantage else 'INCONCLUSIVE' if fixed else 'NOT_SUPPORTED',
                f'K2 跨副本目标消失 {fixed}/{len(cross)}，{len(paired_advantage)}/{len(cross)} 个状态优于两种单副本和匹配随机对照。视觉事实质量待审。')
    if distinct_cases>=2:
        judgement2='SUPPORTED'
    elif beats_both:
        judgement2='INCONCLUSIVE'
    else:
        judgement2='NOT_SUPPORTED'
    outcomes=[
        ('Q1 相同 Token 存在可测的条件依赖？','SUPPORTED' if sizeable else 'NOT_SUPPORTED',
         f'A1 相对 A0 有 {len(sizeable)}/8 个读数至少变化 1 个百分点，其中 {len(positive)}/8 下降。该条件干预只识别输入位置依赖。'),
        ('Q2 对应副本比同 K 的其他位置更能降低旧 ID？',judgement2,
         f'{len(beats_both)}/8 个目标比匹配和局部对照同时低至少 5 个百分点，覆盖 {distinct_cases}/2 个状态。结论限已冻结的对照。'),
        ('Q3 依赖具有重复特异性？','INCONCLUSIVE',
         f'4 个普通位置中有 {len(controls)}/4 的局部消融相对匹配对照至少变化 1 个百分点。普通文本未布置同词跨距离对照。'),
        ('Q4 概率差异转化为修复收益？',*repair),
        ('Q5 支持继续研究 Dependency-aware Remasking？',
         'SUPPORTED' if paired_advantage else 'INCONCLUSIVE',
         '固定配对支持扩展到独立状态验证，视觉质量待审。' if paired_advantage else
         '当前结果限定了局部机制，可用于设计更严格的上下文对照。两例不足以确立选择规则的修复价值。'),
    ]
    return outcomes

def main():
    probes,launcher,env,cost,anchors=probe_rows()
    repeats,normal=compute_effects(probes)
    csv_write(HERE/'e41_masked_probabilities.csv',probes)
    csv_write(HERE/'e41_context_effects.csv',repeats)
    csv_write(HERE/'e41_normal_controls.csv',normal)
    gate=gate42(repeats)
    write(HERE/'online_request.json',gate)
    e41_report(repeats,normal,gate,launcher,cost)
    online=[]
    evidence={}
    if (HERE/'e42/run/complete.json').is_file():
        assert gate['passed']
        online,evidence=online_rows()
    if online:
        csv_online=[{k:r.get(k) for k in ONLINE_COLS} for r in online]
        dump_jsonl(HERE/'e42_interventions.jsonl',online)
    else:
        reason='waiting_for_E42' if gate['passed'] else 'pre_registered_mechanism_gate_not_met'
        csv_online=[dict(case_id=c,state_step=PLAN['candidates'][c]['step_index'],K=int(k),control=arm,
            status='not_run',positions=v[arm],reason=reason)
            for c,arms in PLAN['online'].items() for k,v in arms.items()
            for arm in ('cross','within_first','within_second','matched_random')]
        dump_jsonl(HERE/'e42_interventions.jsonl',[dict(status='not_run',reason=reason,real_trajectories=0,forward=0)])
    csv_write(HERE/'e42_results.csv',csv_online)
    e42_report(online,evidence,gate)
    summary=judgments(repeats,normal,gate,online)
    with (HERE/'e41_report.md').open('a') as out:
        out.write('\n### 五项研究判断\n\n'+table(['问题','判断','观察与边界'],summary)+'\n')
    review(probes,online)
    prior=read(E40/'e4_manifest.json')
    artifacts=[p for p in HERE.iterdir() if p.is_file() and p.name!='e41_manifest.json'
               and p.suffix in ('.md','.py','.csv','.json','.jsonl','.html')]
    artifacts+=[HERE/'e41/server_evidence.tar.gz']
    if online:
        artifacts+=[HERE/'e42/server_evidence.tar.gz']
    write(HERE/'e41_manifest.json',dict(status='E41_complete',model=prior['model'],
        model_revision=prior['model_revision'],vision_revision=prior['vision_revision'],
        L=128,B=128,S=32,temperature=0,seed=0,source_audit=PLAN['sources'],source_hash_lock=LOCK,
        pinned_weights=read(HERE/'e41/weight_verification.json'),environment=env,gpu_admission=launcher,
        archived_native_exact=PLAN['old_native'],historical_masked_probe_anchors=anchors,
        selection_seed=RULE['selection_seed'],case_definitions=PLAN['candidates'],gate42=gate,
        e41_budget=cost,research_judgments=summary,e42=evidence or {'status':'pending' if gate['passed'] else 'not_triggered'},
        p2_original_requests_rerun=0,training=False,sha256={str(p.relative_to(HERE)):artifact_sha(p) for p in artifacts}))
    print('E41 complete',cost,'E42 gate',gate['passed'],'E42 branches',len(online))


if __name__=='__main__':
    main()
