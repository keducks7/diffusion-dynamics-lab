"""Audit E4-0 and generate the final paired experiment artifacts."""
import base64
import csv
from html import escape
import json
from pathlib import Path
import sys

from freeze import BASE, E3, HERE, sha, validate_chain
sys.path[:0]=[str(BASE/'e2b'),str(BASE)]
from audit_trajectory import csv_write, read, write
from e1 import MASK, TOKENIZER
from judgment import assess
from tokenizers import Tokenizer

OUT=HERE/'run'
LABELS={'early_K1':'A1','late_K1':'A2','early_K2':'A3','late_K2':'A4'}


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |',
        '| '+' | '.join('---' for _ in headers)+' |',
        *['| '+' | '.join(str(c).replace('|','\\|') for c in r)+' |' for r in rows]])


def mark(value):
    return '是' if value is True else '否' if value is False else '未测'


def write_jsonl(path,rows):
    path.write_text(''.join(json.dumps(x,ensure_ascii=False,allow_nan=False)+'\n' for x in rows))


def checked_results():
    complete=read(OUT/'complete.json')
    launcher=read(HERE/'launcher_state.json')
    assert launcher['stage']=='complete' and launcher['returncode']==0
    assert len(complete['branches'])==8
    plan,gate,reuse=(read(HERE/f'{x}.json') for x in ('input','gate0','reuse'))
    tk=Tokenizer.from_file(str(TOKENIZER))
    special={i for i,v in tk.get_added_tokens_decoder().items() if v.special}
    special.update((MASK,126348,126081,126080,126346,126347))
    native=read(OUT/'native_replay.json')['rows']
    reuse_checks=read(OUT/'reuse_checks.json')
    assert set(native)==set(plan['states']) and set(reuse)==set(reuse_checks)
    assert all(g['passed'] for g in reuse_checks.values())
    assert len(list((OUT/'branches').glob('*.json')))==10
    all_rows,probe_rows,comparisons=[],[],[]
    statistics=['p_old_masked','old_token_rank','top1_token_id','top1_probability','top2_probability',
                'top1_top2_margin','entropy','argmax_equals_old']
    for case,state in plan['states'].items():
        choice=plan['candidates'][case]
        step=choice['step_index']
        commits={p:f['forward'] for f in state['trace'] for p in f['positions']}
        x=state['trace'][step-1]['after']
        baseline=read(OUT/'branches'/f'{case}_A0.json')
        validate_chain(baseline,x,state['raw_ids'],step,[],MASK,special)
        keys=('forward','before','after','positions','proposed')
        for actual,expected in zip(baseline['trace'],state['trace'][step:],strict=True):
            assert all(actual[k]==expected[k] for k in keys)
        assert baseline['raw_ids_after']==state['raw_ids'] and native[case]['passed']
        vision=read(OUT/'vision'/f'{case}.json')
        old_vision=gate['sources'][case]['old_vision']
        for key in ('image_size','image_sha256','prompt','prompt_sha256','input_ids','processor_class',
                    'expanded_prompt_tokens','vision_tokens','attention_implementation','rope_theta'):
            assert vision[key]==old_vision[key]
        all_rows.append(dict(baseline,state_id=case,e4_arm='A0',source='fresh_E4_native_validation',
            step_index=step,actual_remaining_nfe=choice['remaining'],latency_ms=baseline['latency_seconds']*1000))
        per_case={}
        for arm,ps in choice['positions_by_arm'].items():
            key=f'{case}_{arm}'
            row=read(OUT/'branches'/f'{key}.json')
            validate_chain(row,x,state['raw_ids'],step,ps,MASK,special)
            is_reused=key in reuse
            assert row['source']==('archived_E3' if is_reused else 'fresh_E4')
            if is_reused:
                archived=reuse[key]
                assert all(row[k]==v for k,v in archived.items())
                assert read(OUT/'probes'/f'{key}.json')['extra_probe_forward']==1
            metrics=assess(tk,state,dict(raw_ids_after=row['raw_ids_after'],metrics_after={'text':row['final_text']}))
            assert all(metrics[k]==row[k] for k in metrics)
            order,k=arm.split('_K')
            mask_count=int(k)
            textual=choice[f'{order}_textual_copy']
            restored=[row['raw_ids_after'][p]==x[p] for p in ps]
            row.update(state_id=case,step_index=step,arm_label=LABELS[arm],
                copy_textual_order=textual,copy_completion_order=1 if order=='early' else 2,
                copy_completion_step=choice['copies'][str(textual)]['completion_step'],
                commit_order=order,masked_positions=ps,mask_count=mask_count,
                commit_step_each_position=[commits[p] for p in ps],position_age=[step-commits[p] for p in ps],
                actual_remaining_nfe=row['actual_remaining_forward'],original_token_restored=all(restored),
                final_ids_changed=row['raw_ids_after']!=state['raw_ids'],
                repeat_relocated=row['same_sentence_repeat_relocated'],latency_ms=row['latency_seconds']*1000)
            per_case[arm]=row
            all_rows.append(row)
            for j,p in enumerate(ps,1):
                raw=row['masked_probe']['raw_model'][str(p)]
                sc=row['masked_probe']['sampler_constrained'][str(p)]
                first_edit=next(item for item in row['trace'][0]['editable_predictions'] if item['position']==p)
                assert sc['top1_token_id']==first_edit['top1']
                assert abs(sc['p_old_masked']-first_edit['old_id_probability'])<=1e-6
                assert 0<=raw['p_old_masked']<=1 and raw['entropy']>=0 and raw['old_token_rank']>=1
                probe_rows.append(dict(state_id=case,step_index=step,arm=arm,commit_order=order,K=mask_count,
                    token_pair=j,position=p,commit_step=commits[p],position_age=step-commits[p],
                    old_token_id=x[p],token=tk.decode([x[p]],skip_special_tokens=False).strip(),
                    probe_forward=step+1,all_initial_mask_count=row['initial_masks'],newly_masked_positions=ps,
                    actual_restored_after_continuation=restored[j-1],
                    first_forward_committed_site=first_edit['committed'],
                    probability_capture='supplemental first-forward-only' if is_reused else 'inline first forward',
                    **{metric:raw[metric] for metric in statistics},
                    **{f'sampler_{metric}':sc[metric] for metric in statistics}))
        for k in (1,2):
            early,late=[per_case[f'{arm}_K{k}'] for arm in ('early','late')]
            row=dict(state_id=case,step_index=step,K=k,remaining_nfe=choice['remaining'])
            for side,result in [('early',early),('late',late)]:
                fields=('masked_positions','copy_textual_order','copy_completion_step','commit_step_each_position',
                        'position_age','target_sentence_repeat_eliminated','original_token_restored',
                        'original_token_restored_count','final_ids_changed','global_r3_free','repeat_relocated',
                        'new_r1','new_r2','new_r3','valid_completion','latency_ms','source')
                row.update({f'{side}_{f}':result[f] for f in fields})
            outcomes=[x['target_sentence_repeat_eliminated'] for x in [early,late]]
            row['paired_outcome']={ (True,True):'both_eliminated', (False,False):'neither_eliminated',
                (True,False):'early_only', (False,True):'late_only'}.get(tuple(outcomes),'unknown')
            comparisons.append(row)
    assert len(all_rows)==10 and len(probe_rows)==12 and len(comparisons)==4
    assert complete['native_validation_forward']==23 and complete['fresh_intervention_forward']==46
    assert complete['probe_only_forward']==4 and complete['actual_new_text_forward']==73
    assert complete['generation_requests_rerun_from_all_mask']==0
    return plan,gate,native,reuse_checks,complete,all_rows,probe_rows,comparisons


def review(plan,rows):
    style = """<style>body{font:16px system-ui,sans-serif;line-height:1.55;max-width:1050px;margin:auto;padding:2rem}
    img{max-width:100%;max-height:400px} mark{background:#ffdc85} article{border:1px solid #ccc;padding:1rem;margin:1rem 0}
    pre{white-space:pre-wrap;overflow-wrap:anywhere}</style>"""
    blocks=['<!doctype html><html lang="zh"><meta charset="utf-8"><title>E4-0 案例审阅</title>',
            style,'<h1>E4-0 原图与重复副本</h1><p>黄色标记原文中的两个目标副本。位置为零基 Token 索引。</p>']
    for case,state in plan['states'].items():
        image=BASE/state['image_path']
        assert sha(image)==state['image_sha256']
        src=base64.b64encode(image.read_bytes()).decode('ascii')
        text=state['original_text']
        first,later=state['target']['span_chars']
        highlighted=escape(text[:first[0]])+'<mark>'+escape(text[slice(*first)])+'</mark>'
        highlighted+=escape(text[first[1]:later[0]])+'<mark>'+escape(text[slice(*later)])+'</mark>'+escape(text[later[1]:])
        blocks += [f'<section><h2>{case} · {state["image_id"]}</h2>',
                   f'<img src="data:image/jpeg;base64,{src}" alt="COCO {state["image_id"]}">',
                   f'<p>Prompt · {escape(state["prompt"])}</p><h3>历史原文</h3><pre>{highlighted}</pre>']
        for row in (r for r in rows if r['state_id']==case):
            arm=row['e4_arm']
            label=LABELS.get(arm,arm)
            positions=row['positions']
            change=[f'{p}: {before} → {after}' for p,before,after in
                    zip(positions,row['remasked_original_ids'],row['remasked_final_ids'],strict=True)]
            delta=[i for i,(a,b) in enumerate(zip(state['raw_ids'],row['raw_ids_after'],strict=True)) if a!=b]
            heading=escape(f'{label} · {arm} · {row["source"]}')
            blocks.append(f'<article><h3>{heading}</h3><p>遮盖位置原 ID 与回填 ID · {escape(", ".join(change) or "无")}</p>'
                          f'<p>相对历史终态变化的全部 Token 位置 · {delta}</p>'
                          f'<p>目标消失 {mark(row["target_sentence_repeat_eliminated"])} · 全文 R3 无 {mark(row["global_r3_free"])}</p>'
                          f'<pre>{escape(row["final_text"])}</pre></article>')
        blocks.append('</section>')
    blocks.append('</html>')
    (HERE/'e4_case_review.html').write_text('\n'.join(blocks))


def render_report(plan,gate,native,checks,cost,rows,probes,comparisons,clusters):
    def short(case):
        return case[-3:]

    counts={k:sum(p['K']==k for p in probes)//2 for k in (1,2)}
    paired_probs=[]
    for early in (p for p in probes if p['commit_order']=='early'):
        late=next(p for p in probes if p['commit_order']=='late' and
                 (p['state_id'],p['K'],p['token_pair'])==(early['state_id'],early['K'],early['token_pair']))
        assert early['old_token_id']==late['old_token_id']
        paired_probs.append((early,late))
    deltas=[(a,b,a['p_old_masked']-b['p_old_masked']) for a,b in paired_probs]
    newer=[x for x in rows if x.get('source') in ('fresh_E4','fresh_E4_native_validation')]
    peak=max(x['peak_reserved_MiB'] for x in newer)
    allocated=max(x['peak_allocated_MiB'] for x in newer)
    max_reuse=max(v['max_old_id_probability_abs_delta'] for v in checks.values())
    assert all(r['paired_outcome']=='neither_eliminated' for r in comparisons)
    arms=[r for r in rows if r['e4_arm']!='A0']
    assert all(r['original_token_restored'] and r['valid_completion'] and not r['global_r3_free'] for r in arms)
    assert all(d>0 for _,_,d in deltas)
    nontrivial=[r for r in arms if r['final_ids_changed']]
    assert [r['state_id'] for r in nontrivial]==['Vanilla_S32_022']*2
    assert nontrivial[0]['final_text']==nontrivial[1]['final_text']
    env=read(OUT/'environment.json')
    status=read(HERE/'launcher_state.json')
    lines=[
        '# E4-0 · LLaDA-V 重复副本提交顺序与修复可行性',
        '',
        '**两例的四组早晚配对均保留了目标整句重复，12/12 个撤销位置恢复原 ID。** 007 的晚提交位置具有较低的首帧原 ID 概率和较高的熵，继续去噪后仍全部回填原 ID。022 的 K2 两臂对未提交上下文造成相同改写，两份重复句都保留。',
        '',
        '## Gate 0 / Gate 1 · 冻结状态与原生续推',
        '',
        table(['状态','COCO','冻结 Forward','实际剩余 NFE','文本首副本提交区间','文本第二副本提交区间','整副本完成顺序','EOS 位置','Native 逐步 / 最终'],
              [(short(case),plan['states'][case]['image_id'],g['step_index'],g['remaining'],
                f"{g['copies']['1']['first_commit']}–{g['copies']['1']['completion_step']}",
                f"{g['copies']['2']['first_commit']}–{g['copies']['2']['completion_step']}",
                f"{g['early_textual_copy']} → {g['late_textual_copy']}",g['eos_position'],
                f"{len(native[case]['per_step'])}/{g['remaining']} / 一致")
               for case,g in gate['cases'].items()]),
        '',
        '每个配对由相同原 Token ID、可回环文本范围及冻结帧真实提交记录核定。位置使用零基索引，Forward 使用一基索引。完成顺序按整个副本最后一个 Token 的提交步判定。两例的副本提交区间完全分离，冻结时刻晚副本仍未全部提交。原轨迹未来状态只用于验收与判断目标，模型输入来自原图、原提示和冻结帧。',
        '',
        f'两次新的 Native Continuation 均精确匹配原始轨迹，共核对 23 个续推帧。E3 的 4/4 条历史轨迹通过权重、状态、位置、图像、提示、温度、配额、预算及首帧复测核验。首帧全生成区 argmax、提交位置和回填 ID 一致，受采样器约束的旧 ID 概率最大绝对差为 {max_reuse:.2g}。历史续推保留原时延及显存记录。',
        '',
        '## E4-0A · 同状态、同 K 的提交顺序配对',
        '',
        table(['状态','K','Early 位置','Late 位置','Early/Late 目标消失','Early/Late 恢复原 ID','Early/Late 全文 R3 无','Early/Late 终态改变','配对结果'],
              [(short(r['state_id']),r['K'],r['early_masked_positions'],r['late_masked_positions'],
                ' / '.join(mark(r[f'{s}_target_sentence_repeat_eliminated']) for s in ('early','late')),
                ' / '.join(f"{r[f'{s}_original_token_restored_count']}/{r['K']}" for s in ('early','late')),
                ' / '.join(mark(r[f'{s}_global_r3_free']) for s in ('early','late')),
                ' / '.join(mark(r[f'{s}_final_ids_changed']) for s in ('early','late')),
                '均保留') for r in comparisons]),
        '',
        table(['状态','分支','来源','新遮盖位置','原提交步','冻结时年龄','NFE','目标迁移','新 R1 / R2 / R3','合法完成','延迟 ms'],
              [(short(r['state_id']),LABELS[r['e4_arm']],
                'E3 复用' if r['source']=='archived_E3' else 'E4 新跑',r['masked_positions'],
                r['commit_step_each_position'],r['position_age'],r['actual_remaining_nfe'],
                mark(r['repeat_relocated']),' / '.join(mark(r[f'new_{k}']) for k in ('r1','r2','r3')),
                mark(r['valid_completion']),f"{r['latency_ms']:.1f}") for r in arms]),
        '',
        '**现象。** Early 0/4、Late 0/4 消除目标，0/4 配对出现单边成功，全 8/8 臂仍有全文 R3。局部撤销位置全部回填原 ID。022 两个 K2 分支最终逐 ID 一致，均改写了冻结时尚为 MASK 的 12 个其他位置。比如原来的 “The tower is made of stone, and there are windows on the the side of the tower.” 变成 “The tower is made of a dark material, giving it a stands out against the the sky.”。这两个分支各出现新的 R1 事件，塔的那对树景句均保留。007 四臂的完整终态均与原始输出一致。',
        '',
        '**解释与边界。** 撤销已经提交的位置后，原生配额函数在相同 NFE 内重新分配剩余 MASK。022 K2 说明该扰动可以改变尚未提交的内容。现有数据无法把逐步重分配、回填时机或邻近上下文的各自作用分开。K1/K2 含共同位置，有效独立图像数为 2。统计使用归一化词序及位置锚点，保留 EOS 并单列全文 R3、目标迁移和新增重复。图像事实质量未评分。',
        '',
        '## E4-0B · 首个带 MASK 的 Forward',
        '',
        '下表使用完整词表 softmax，熵单位为 nat。CSV 另外保存采样器屏蔽特殊 ID 后的分布。K2 两个位置同时遮盖。最终回填列来自续推记录。',
        '',
        table(['状态','K','Token','早/晚位置','早/晚提交步','早/晚 p(old)','早−晚百分点','早/晚 rank','早/晚熵','早/晚 Top1−Top2','早/晚最终回填'],
              [(short(a['state_id']),a['K'],a['token'],f"{a['position']} / {b['position']}",
                f"{a['commit_step']} / {b['commit_step']}",f"{a['p_old_masked']:.6f} / {b['p_old_masked']:.6f}",
                f"{delta*100:.4f}",f"{a['old_token_rank']} / {b['old_token_rank']}",
                f"{a['entropy']:.6f} / {b['entropy']:.6f}",
                f"{a['top1_top2_margin']:.6f} / {b['top1_top2_margin']:.6f}",
                f"{mark(a['actual_restored_after_continuation'])} / {mark(b['actual_restored_after_continuation'])}")
               for a,b,delta in deltas]),
        '',
        f'**现象。** 早位置的原 ID 概率在 K1 的 {counts[1]}/{counts[1]} 对、K2 的 {counts[2]}/{counts[2]} 对更高。022 差值约 0.00055–0.58 个百分点，且 K1 的晚位置熵略低。007 三对的晚位置熵均较高。007 的 K2 晚副本中，位置 36 的原 ID 仍是首帧 top-1（0.534828），该帧未提交此位置，后续回填原 ID。12/12 个位置首帧原 ID 均排名 1，8/8 臂继续保留目标和全文 R3。',
        '',
        '**解释与边界。** 同一个词表项在两处局部遮盖后可以有不同置信度。这里循环保留与首帧 top-1 一致。提交年龄、绝对位置、周围尚未提交的 MASK、文本副本和局部句法同时变化，因此不能单靠概率差推断提交年龄的因果作用或复制机制。',
        '',
        '## E4-0C · 007 的多副本结构',
        '',
        table(['完整句簇（归一化）','副本数','Token 半开区间','各副本首–末提交步'],
              [(' '.join(c['signature']),len(c['copies']),
                ', '.join(f"[{r['token_start']}, {r['token_end_exclusive']})" for r in c['copies']),
                ', '.join(f"{r['first_commit_step']}–{r['completion_step']}" for r in c['copies']))
               for c in clusters['sentence_clusters']]),
        '',
        table(['共同短语副本起点','Token 半开区间','首–末提交步','Step17 时共同短语已提交位置数'],
              [(r['token_start'],f"[{r['token_start']}, {r['token_end_exclusive']})",
                f"{r['first_commit_step']}–{r['completion_step']}",
                f"{len(r['positions_committed_at_frozen_step'])}/{len(r['token_positions'])}")
               for r in clusters['focal_phrase']['copies']]),
        '',
        table(['分支','位置','终态其他相同 5-Token 窗口','冻结时实际完整可见','已触及副本起点'],
              [(r['arm'],r['token_position'],r['other_identical_windows'],
                r['other_identical_windows_visible_at_step'],r['affected_copy_starts'])
               for r in clusters['matched_context']]),
        '',
        f'**现象。** 007 有 {clusters["sentence_cluster_count"]} 个分句器识别的重复完整句簇、{clusters["phrase_cluster_count"]} 个重复短语签名。短语签名包含嵌套的子串。共同短语 “is located on the left side of the image” 出现五次。前两处在带 “while a.” 的目标句内，后三处形成另一整句簇。原描述中 A. 和 a. 按现有分句规则产生句界，表里的整句是该规则下的单位。',
        '',
        '**解释与边界。** 每臂只撤销五个副本中的一个。每个目标位置有四个终态相同的五 Token 窗口，冻结时只有一个其他窗口已完整可见。54、66、78 开始的三处短语是在之后形成的，不进入首帧可见复制证据。即使目标句被单点改写，其余完整句簇仍可触发全文 R3。已可见副本作为恢复线索是一种替代解释，本轮未移除其他副本。',
        '',
        '## 对研究问题的判断',
        '',
        table(['问题','判断','观测与证据边界'],[
            ('Q1 后提交副本更容易被 T2M 改变？','NOT_SUPPORTED',
             'Early/Late 各 0/4 改变任何撤销位置，各 0/4 消除目标。仅覆盖两例和 K1/K2。'),
            ('Q2 相同 ID 的 MASK 条件恢复概率存在差异？','SUPPORTED',
             '固定配对中 6/6 首帧概率不同且早位置更高，007 最大约 29.60 个百分点。12/12 旧 ID 排名 1 且最终恢复。提交年龄的独立作用未识别。'),
            ('Q3 先前只改文本第二副本遗漏有效修复？','NOT_SUPPORTED',
             '本轮新测文本第一副本 0/4 消除目标，历史匹配的第二副本 0/4。其余状态、位置和 K 无结论。'),
            ('Q4 007 的多副本提示单一副本的局限？','SUPPORTED',
             '五处短语、两个含该共同短语的完整句簇，四臂均只触及一处并保留全文 R3。对副本导致回填的机制判断为 INCONCLUSIVE。'),
            ('Q5 足以支持按提交顺序选择 Remask 位置？','INCONCLUSIVE',
             '四组早晚配对均无修复差异。007 的配对概率差异可用于提出控制上下文的诊断，现有样本无法判定提交顺序规则有修复价值。'),
        ]),
        '',
        '后续可在控制可见上下文和 MASK 布局的独立样本中，检验回填和目标消除差异是否可复现。本轮按固定面板收尾。',
        '',
        '## 实际成本与可追溯材料',
        '',
        f'在 22372 GPU {status["card"]["index"]}（{env["gpu_name"]}）新运行 {cost["actual_new_text_forward"]} 次文本 Forward，其中原生续推验收 23，四条新干预 46，四条历史轨迹的单次概率补测 4。两图各准备一次视觉嵌入。每条完整干预的轨迹预算为 32 次，补测单列。GPU worker 总计 {cost["wall_seconds"]:.2f} 秒，含模型装载 {env["model_load_seconds"]:.2f} 秒。新续推段峰值 Allocated {allocated:.1f} MiB / Reserved {peak:.1f} MiB。复用轨迹的延迟来自 22647，当时共享资源和进程内预留不同，只作为各次执行记录。',
        '',
        '- [冻结位置及提交时间](e4_candidate_pairs.csv) · [Native 与历史复用核验](e4_native_validation.json)',
        '- [完整概率和熵](e4_masked_probe.csv) · [干预逐步日志](e4_interventions.jsonl) · [配对完整表](e4_pair_comparison.csv)',
        '- [007 多副本与提交结构](e4_duplicate_clusters.json) · [原图和完整输出审阅](e4_case_review.html) · [环境和 SHA](e4_manifest.json)',
    ]
    (HERE/'e4_report.md').write_text('\n'.join(lines)+'\n')


def main():
    plan,gate,native,checks,cost,rows,probes,comparisons=checked_results()
    clusters=read(HERE/'e4_duplicate_clusters.json')
    write(HERE/'e4_native_validation.json',dict(gate0=gate['cases'],new_native=native,
          historical_equivalence=checks,exact_native_cases=len(native),exact_native_steps=23,
          reused_historical_interventions=len(checks),probability_rule='same first masked state; no historical continuation rerun'))
    csv_write(HERE/'e4_masked_probe.csv',probes)
    csv_write(HERE/'e4_pair_comparison.csv',comparisons)
    write_jsonl(HERE/'e4_interventions.jsonl',rows)
    review(plan,rows)
    render_report(plan,gate,native,checks,cost,rows,probes,comparisons,clusters)
    e3_manifest=read(E3/'e3_manifest.json')
    names=['e4_native_validation.json','e4_candidate_pairs.csv','e4_masked_probe.csv','e4_interventions.jsonl',
           'e4_pair_comparison.csv','e4_duplicate_clusters.json','e4_case_review.html','e4_report.md']
    names+=['input.json','gate0.json','reuse.json','source_lock.json','server_evidence.tar.gz',
             'freeze.py','cluster_audit.py','summarize.py','remote_run.py','worker.py','launch.py','verify_weights.py']
    write(HERE/'e4_manifest.json',dict(status='complete',model=e3_manifest['model'],
         model_revision=e3_manifest['model_revision'],vision_revision=e3_manifest['vision_revision'],
         exact_pinned_weights=read(HERE/'weight_verification.json'),
         environment=read(OUT/'environment.json'),deployment=read(HERE/'deployment.json'),
         gpu_admission=read(HERE/'launcher_state.json'),sampler=read(OUT/'sampler.json'),
         seed=0,temperature=0,L=128,B=128,S=32,cases=gate['cases'],sources=gate['sources'],
         layer_cache='class-native Forward isolated from cached feature hooks; no reconstructed original KV',
         context_input='frozen original x_t, matching original image and prompt, future IDs used only to assess results',
         probe_rule='first masked model call; full-vocabulary and sampler-constrained distributions; entropy nats',
         budget=cost,original_p2_regenerations=0,trained_weight_updates=0,
         quality_review='HTML case artifact, unscored visual factuality',
         delivered_sha256={name:sha(HERE/name) for name in names}))
    print('E4-0 audited and summarized:',len(comparisons),'pairs,',len(probes),'position probes')


if __name__=='__main__':
    main()
