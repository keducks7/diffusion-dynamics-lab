"""Freeze CPU-only pilot plans and original-image review notes."""
from collections import Counter
from html import escape
import json
import random
from e1 import HERE, ROOT, SEED, dump, read, render_panel, sha, write_csv


# Frozen exploratory review of the eight fixed originals, not a review of repairs.
SCREEN = {
    'Vanilla_S64_036': ('uncertain', 'airplane', '机翼和山脉清楚可见。具体飞行高度、树木与拍摄位置无法仅凭图中信息独立核实。'),
    'Vanilla_S64_021': ('uncertain', 'left side of the image', '海滩、长椅、海面和远山可见。长椅横跨画面大部分区域，“左侧”存在主观解释，不做明确错位标签。'),
    'Vanilla_S64_038': ('uncertain', 'Fair white County', '红色车和 Fairfax County Medical Ambulance Bus 铭文可见，随后原文正确写出全称。开头含不规范转录，作为明确的单一错误试验不够干净。'),
    'CoTA++_S64_056': ('excluded_surface_repetition', 'visible, visible', '逗号硬边界使项目 R1 不计 visible, visible，但文本存在明显词面重复，不能进入普通幻觉对照。'),
    'Vanilla_S64_041': ('image_contradiction_exploratory', 'facing its back to the camera', '左侧斑马的脸部、双眼一侧与鼻吻朝向相机可见，与背对相机的断言矛盾。'),
    'Vanilla_S64_066': ('uncertain', 'a white trash can', '白色马桶和黑鞋可见，画面边缘不足以确定所述垃圾桶是否存在。'),
    'Vanilla_S64_026': ('image_contradiction_exploratory', 'Crocs', '前景鞋舌和鞋侧清楚可见 DC 标识。把鞋写成 Crocs 是可局部定位的品牌错误。'),
    'Vanilla_S64_017': ('image_contradiction_exploratory', 'rectangular', '圆形烤盘内披萨外缘为圆弧，图中为扇形切片。原文称矩形披萨。'),
}
EXTRA = ['target_repeat_eliminated','global_repeat_free','repeat_relocated','original_tokens_restored',
         'new_repetition','valid_completion','visual_quality','actual_forward','peak_GPU_MiB',
         'latency_seconds','vision_preparations']


def rows():
    return list(map(json.loads,(HERE/'e1_cases.jsonl').read_text().splitlines()))


def condition(case):
    return case['case_id'].rsplit('_',1)[0]


def plan_records(cases):
    p5=HERE/'sources/p5v/n100'
    import gzip
    position=[];joint=[]
    priority=[]
    for kind in 'SWP':
        for case in cases:
            if case['steps'] not in [32,64] or f"{condition(case)}:{kind}" not in case['panel_roles']:continue
            events=[e for e in case['events'] if e['type']==kind and e['mapped'] and e['later_copy_only_positions']]
            if events:
                # Earliest later copy, tie-break by first range then detector name.
                focus=min(events,key=lambda e:(e['later_chars'],e['first_chars'],e['kind']))
                priority.append((case,kind,focus,False))
    for case in cases:
        rating,quote,_=SCREEN.get(case['case_id'],('','',''))
        if rating!='image_contradiction_exploratory':continue
        text=case['original_text'];a=text.index(quote);end=a+len(quote)
        ids=[i for i,(lo,hi) in enumerate(case['token_mapping']['layout_offsets'])
             if hi>lo and hi>a and lo<end and i in case['token_mapping']['legal_positions']]
        priority.append((case,'H',dict(kind='image_contradiction',later_chars=[a,end],later_text=quote,
                        later_copy_only_positions=ids,first_legal_positions=[],mapped=bool(ids)),True))

    for case,kind,event,needs_review in priority:
        legal=event['later_copy_only_positions']
        if not legal:continue
        with gzip.open(p5/condition(case)/'attempt1'/f"{case['source_index']:03d}.json.gz",'rt') as stream:
            prev=json.load(stream)
        real=next(r for r in prev['records'] if r['extra_nfe']==4 and r['arm']=='No Repair' and r['visual_condition']=='Real Image')
        assert real['raw_ids_before']==case['raw_ids']
        prob=real['all_old_token_probabilities_before']
        assert len(prob)==128
        rng=random.Random(f'{SEED}:{case["case_id"]}:{kind}')
        shared=dict(case_id=case['case_id'],target_type=kind,target_label=event['kind'],
            target_chars=json.dumps(event['later_chars']),target_text=event['later_text'],
            proposed_budget=4,view='Real Image',positions_aligned=True,source_trace_sha256=case['trace_sha256'])
        choices=[('start',legal[0]),('middle',legal[len(legal)//2]),('end',legal[-1]),
                 ('lowest_current_old_probability',min(legal,key=lambda i:(prob[i],i))),('random_in_target',rng.choice(legal))]
        hints=event.get('lexical_role_hints',[])
        if kind=='H' or (hints and all(h not in ['unclassified','function_hint'] for h in hints)):
            choices.append(('visual_lexeme_candidate',legal[0]))
        else:
            choices.append(('visual_lexeme_candidate',None))
        by_pos={}
        for role,p in choices:
            by_pos.setdefault(p,[]).append(role)
        for p,roles in by_pos.items():
            status=('missing_visual_lexeme_not_contextually_established' if p is None else
                    'pending_control_review_and_one_state_gate' if needs_review else 'pending_one_state_gate')
            position.append(dict(shared,role='|'.join(roles),mask_positions=json.dumps([] if p is None else [p]),
                mask_k=0 if p is None else 1,selection_probability=prob[p] if p is not None else None,
                confidence_source='archived Real P5-V No Repair probe, current old-token probability',
                support='unchecked' if p is not None else 'missing',status=status))
        for count in [2,4]:
            contiguous=[legal[i:i+count] for i in range(len(legal)-count+1)
                        if legal[i+count-1]-legal[i]==count-1]
            candidate=contiguous[len(contiguous)//2] if contiguous else []
            joint.append(dict(shared,arm=f'Local Span {count}',mask_positions=json.dumps(candidate),
                mask_k=count,support='unchecked' if candidate else 'missing',status='conditional_after_E2A' if candidate else 'missing_contiguous_legal_tokens'))
        pair=[legal[0],legal[-1]] if len(legal)>1 else sorted(set(event['first_legal_positions'][:1]+legal))
        target_pair=pair if len(pair)==2 else []
        pool=[p for p in case['token_mapping']['legal_positions'] if p not in target_pair and p!=legal[0]]
        matched=sorted([legal[0],rng.choice(pool)]) if target_pair and pool else []
        same_target_alternatives=[]
        if len(legal)>2:
            from itertools import combinations
            same_target_alternatives=[list(x) for x in combinations(legal,2) if list(x)!=target_pair]
        same_target=rng.choice(same_target_alternatives) if same_target_alternatives else []
        complete_later=event.get('later_token_overlaps',legal)
        whole=legal if set(complete_later)==set(legal) and len(legal)<=8 else []
        for name,ps,n in [('Related Pair',target_pair,2),('Matched Random Pair (same anchor)',matched,2),
                          ('Matched Random Pair (within later copy)',same_target,2),
                          ('Whole Repeated Span',whole,len(complete_later))]:
            if name=='Whole Repeated Span' and kind=='H':continue
            status='conditional_after_E2A' if ps else 'missing_for_current_reusable_core_or_mapping'
            joint.append(dict(shared,arm=name,mask_positions=json.dumps(ps),mask_k=n,
                support='unchecked' if ps else 'missing',status=status))
    return position,joint


def blind_html():
    packet=read(HERE/'quality_blind_packet.json')
    out=['<!doctype html><meta charset="utf-8"><title>匿名图像事实审阅</title>',
         '<style>body{font:16px system-ui;max-width:1000px;margin:2rem auto;padding:0 1rem}img{max-width:100%;max-height:370px}article{border-bottom:1px solid #888;padding:1rem 0}p{white-space:pre-wrap}</style>',
         '<h1>匿名图像事实审阅</h1><p>对每份描述独立标记对象、属性、数量、动作、关系的正确、错误或不可判定情况，并记录相对同组描述的信息缺失。单独记录整句或片段重复。答案顺序已打乱。</p>']
    for row in packet:
        out.append(f'<article><h2>{escape(row["case"])}</h2><img src="{escape(row["image"],quote=True)}" loading="lazy">')
        for item in row['texts']:
            out.append(f'<h3>{escape(item["label"])}</h3><p>{escape(item["text"])}</p>')
        out.append('</article>')
    (HERE/'quality_blind_review.html').write_text('\n'.join(out)+'\n')


def main():
    cases=rows()
    screen=[]
    for case in cases:
        if 'nonrepeating_fact_review_screen' not in case['panel_roles']:continue
        status,claim,note=SCREEN[case['case_id']]
        assert claim in case['original_text']
        screen.append(dict(case_id=case['case_id'],image_id=case['image_id'],image_sha256=case['image_sha256'],
            reviewer='assistant_direct_image_inspection',review_status=status,factual_claim=claim,observation=note,
            human_review_status='pending',repair_quality_status='unreviewed'))
    assert len(screen)==len(SCREEN)==8
    state_by_case={r['case_id']:r for r in screen}
    for case in cases:
        review=state_by_case.get(case['case_id'])
        if review:
            case['image_fact_review_status']=review['review_status']
            case['image_fact_review']=review
    encoded=''.join(json.dumps(case,ensure_ascii=False,allow_nan=False,sort_keys=True)+'\n' for case in cases)
    (HERE/'e1_cases.jsonl').write_text(encoded)
    panel_audit=read(HERE/'e1_audit.json')
    panel_audit.setdefault('panel_sha256_before_fact_review',panel_audit['panel_sha256'])
    panel_audit['panel_sha256']=sha(encoded.encode())
    dump(HERE/'e1_audit.json',panel_audit)
    render_panel(cases)
    p,j=plan_records(cases)
    for name,records in [('e2_position_results.csv',p),('e2_joint_results.csv',j)]:
        fields=list(dict.fromkeys(k for row in records for k in row))
        write_csv(HERE/name,records,fields+EXTRA)
    quality=dict(original_panel_n=len(cases),human_review_completed_n=0,original_visual_screen_n=len(screen),
        exploratory_image_contradictions=sum(x['review_status']=='image_contradiction_exploratory' for x in screen),
        original_image_screen=screen,original_panel_status={c['case_id']:next((r['review_status'] for r in screen if r['case_id']==c['case_id']),'pending') for c in cases},
        p5v_historical_quality_report=str((ROOT/'reports/P5V_BLIND_QUALITY_REVIEW8D_20261115.md').relative_to(ROOT)),
        new_repair_semantic_quality_review_n=0,blind_packet='quality_blind_review.html',private_unblinding_key='quality_unblinding_key.json')
    dump(HERE/'quality_review.json',quality)
    blind_html()
    dump(HERE/'followup_plan.json',dict(seed=SEED,model_calls=0,
        planned_single_rows=len(p),planned_joint_rows=len(j),e2_states_by_type=dict(Counter(k for k,_ in set((r['target_type'],r['case_id']) for r in p))),
        proposed_first_batch_by_type={
            k:next((r['case_id'] for r in p if r['target_type']==k and r['support']=='unchecked'),None) for k in 'SWPH'},
        planned_pilot_gate='one existing saved final state, prepared Real prefix, class-native use_cache=False; NoEdit identical IDs and repeat-probe probabilities, EOS/suffix/mask and hook/cache/RNG checks. No P2 original generation replay.',
        exact_P5V_E2_single_pair_reuse_count=0,
        phase_order=['one_state_identity_gate','small_single_panel','conditional_joint_and_exhaustive_legal_singles','only_missing_visual_pairs'],
        report_all_singles_rule='Only use all-single-failed for a registered target after exhausting every eligible token in the scope of the associated joint arms, including the first copy if edited. Skip a case if any single is missing or invalid.',
        joint_activation_rule='At least one valid within-state single-position disagreement in target persistence before joint batch. Freeze follow-up states and targets before inspecting joint output.',
        target_success_rule='Anchor the original repeated signature to the conservatively mapped token ranges. Post-edit signatures that disappear only from one anchor while elsewhere remain distinguish global versus relocation. If post-edit offsets fail round-trip, keep whole-text metrics and mark anchor-specific fields missing.',
        visual_pair_rule='Reuse only exact same input IDs, position set, K, budget, sampler+prompt and vision policies. Recompute image features separately; enforce geometry and image token count. P5-V 8-mask branches kept as separate historical evidence.',
        cost_fields=['actual_forward','peak_GPU_MiB','latency_seconds','vision_preparations','GPU_total_seconds']))
    print('original visual screen',len(screen),'phase rows',len(p),len(j),flush=True)

if __name__=='__main__':main()
