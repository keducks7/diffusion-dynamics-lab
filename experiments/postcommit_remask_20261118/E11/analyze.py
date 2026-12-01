"""Validate independent GPU evidence and project it into E11 tables."""
import base64
from collections import defaultdict
import csv
from html import escape
from pathlib import Path
import re
from statistics import mean,median

from prepare import BASE,HERE,TK,MASK,EOS,SPECIAL,e1,read,write,csv_out,sha,ids_sha,visible,words,token_text
from analyze_length import lexical_metrics

EVIDENCE=HERE/'evidence'
RUN=EVIDENCE/'run'


def peek(path,default=None):
    return read(path) if path.exists() else default


def masked(x,scope):
    y=x.copy()
    for p in scope:
        assert x[p] not in SPECIAL
        y[p]=MASK
    return y


def b_tables(s,z,unavailable):
    old={int(k):v for k,v in s['old_ids'].items()}
    common=dict(case=s['case'],image_id=s['image_id'],state_forward=s['forward'],positions=s['B'])
    rows=[];att=[]
    if not z or z['status']!='MEASURED':
        return [dict(common,branch=arm,status=z['status'] if z else unavailable,
                     mean_old_probability=None,old_top1_rate=None,mean_margin=None,mean_entropy_nats=None,
                     median_js_vs_B3=None,reference_specific_effect=None,reduction_vs_target_only=None,
                     reference_specific_effect_pp=None,reduction_vs_target_only_pp=None,
                     target_top1_flips_vs_B3=None,reference_effect_mean_absolute_pp=None,
                     gate_C=None,target_top1_decoded=None) for arm in ('B0','B1','B2','B3')],[],[]
    assert z['archive_B1']['passed']
    compare={k:{int(p):r for p,r in v['positions'].items()} for k,v in z['arms'].items()}
    eps=read(HERE/'plan.json')['gate']['numerical_tolerance']
    per=[]
    for k,coords in [('B0',[]),('B1',s['B']),('B2',s['B']+s['A']),('B3',s['B']+(s['C'] or []))]:
        if k not in compare:
            rows.append(dict(common,branch=k,status='NOT_RUN_NO_LEGAL_CONTROL'))
            continue
        d=compare[k]
        x=masked(s['state'],coords)
        arm=z['arms'][k]
        assert arm['state_sha256']==ids_sha(x) and arm['mask_count']==x.count(MASK)
        assert arm['mask_positions']==coords and arm['probed_positions']==s['B']
        assert set(d)==set(s['B']) and all(d[p]['old_id']==old[p] for p in d)
        if k in ('B1','B2','B3'):
            assert all(x[p]==MASK for p in s['B'])
        p_avg=mean(r['old_probability'] for r in d.values())
        top=[d[p]['top1'] for p in s['B']]
        t=TK.decode(top,skip_special_tokens=False)
        lexical=words(t)
        known=TK.encode(t,add_special_tokens=False).ids==top and '\ufffd' not in t
        row=dict(common,branch=k,status='MEASURED',K_target=len(s['B']) if k!='B0' else 0,
                 total_mask=x.count(MASK),target_input_committed=k=='B0',mean_old_probability=p_avg,
                 old_top1_rate=mean(r['top1']==old[j] for j,r in d.items()),
                 mean_entropy_nats=mean(r['entropy_nats'] for r in d.values()),mean_margin=mean(r['margin'] for r in d.values()),
                 mean_js_vs_B1=mean(r['js_vs_target_only'] for r in d.values()) if k!='B0' else None,
                 median_js_vs_B3=median(r['js_vs_matched_normal'] for r in d.values()) if k!='B0' and 'B3' in compare else None,
                 target_top1_decoded=t,top1_local_roundtrip=known,target_matches_reference_words=lexical==tuple(s['words']) if known else None,
                 target_word_multiset_overlap=word_overlap(lexical,s['words']) if known else None,
                 visible_other_templates=s['remaining_templates'],blocked_from_primary_effect=k=='B0')
        if k=='B2':
            effect=z['reference_specific_effect']
            row.update(reference_specific_effect=effect,
                       reference_specific_effect_pp=effect*100 if effect is not None else None,
                       reduction_vs_target_only=z['reference_reduction_vs_target_only'],
                       reduction_vs_target_only_pp=z['reference_reduction_vs_target_only']*100,
                       target_top1_flips_vs_B3=sum(d[j]['top1']!=compare['B3'][j]['top1'] for j in d) if 'B3' in compare else None,
                       reference_effect_mean_absolute_pp=mean(abs(r['reference_specific_effect'])*100 for r in d.values())
                       if 'B3' in compare else None,
                       gate_C=z['gate_C'])
        rows.append(row)
        for p,v in d.items():
            per.append(dict(case=s['case'],image_id=s['image_id'],stage=s['stage'],branch=k,**v,
                            output_scope='committed_auxiliary' if k=='B0' else 'masked_target',
                            reference_specific_effect_pp=v['reference_specific_effect']*100 if 'reference_specific_effect' in v else None,
                            top1_text=TK.decode([v['top1']]),top5_text=[TK.decode([j]) for j in v['topk_ids']]))
        for a in arm['attention']:
            att.extend(dict(case=s['case'],image_id=s['image_id'],branch=k,layer=a['layer'],
                            query_count=a['query_count'],head_count=a['head_count'],region=label,**v)
                       for label,v in a['regions'].items())
    if 'B3' in compare:
        mean_of=lambda arm:mean(v['old_probability'] for v in compare[arm].values())
        delta=mean_of('B3')-mean_of('B2')
        reduction=mean_of('B1')-mean_of('B2')
        assert abs(delta-z['reference_specific_effect'])<1e-13
        assert abs(reduction-z['reference_reduction_vs_target_only'])<1e-13
        assert z['gate_C']==(delta>eps and reduction>eps)
        assert compare['B2'].keys()==compare['B3'].keys()
        assert all(abs(compare['B3'][p]['old_probability']-v['old_probability']-v['reference_specific_effect'])<1e-13
                   for p,v in compare['B2'].items())
    return rows,per,att


def word_overlap(a,b):
    from collections import Counter
    a,b=Counter(a),Counter(b)
    return sum((a&b).values())/max(1,sum((a|b).values()))


def effect_metrics(s,ids):
    def scan(vals):
        txt=TK.decode(vals[:-1],skip_special_tokens=True)
        marks=e1.spans(txt)
        m=lexical_metrics(vals[:-1],txt)
        token_words=[r.span() for r in re.finditer(e1.WORD,txt)]
        for kind in ('R1','R2'):
            marked=[coord for v in marks if v['kind']==kind for coord in v['span_chars']]
            n=sum(any(a<hi and b>lo for lo,hi in marked) for a,b in token_words)
            m[f'{kind.lower()}_coverage']=n/len(token_words) if token_words else None
        align=e1.align(TK,txt,vals[:-1],True)
        e1.map_events(marks,align)
        return txt,m,marks,align['roundtrip_exact']

    original,m0,e0,a0=scan(s['orig'])
    value,m,e1s,a1=scan(ids)
    def associated(events):
        A,B=set(s['A']),set(s['B'])
        out=[]
        for ev in events:
            if ev['type']=='S' and ev.get('mapped'):
                one,two=set(ev['first_token_overlaps']),set(ev['later_token_overlaps'])
                if (A & one and B & two) or (A & two and B & one):
                    out.append((tuple(ev['words']),sorted(one),sorted(two)))
        return out
    old_events=associated(e0)
    sigs={sig for sig,_,_ in old_events}
    current_sigs={tuple(v['words']) for v in e1s if v['type']=='S'}
    scoped_a,scoped_b=(words(token_text(ids,s[k])) for k in ('A','B'))
    excluded=set(s['A']+s['B']+(s['C'] or []))
    return dict(original_text=original,text=value,output_sha256=ids_sha(ids),native_output_sha256=ids_sha(s['orig']),
                target_region_text=token_text(ids,s['B']),reference_region_text=token_text(ids,s['A']),
                target_region_words_equal_reference=scoped_a==scoped_b,
                original_pair_signatures=sorted(sigs),original_signature_present=bool(sigs&current_sigs) if sigs else None,
                literal_target_eliminated=(not bool(sigs&current_sigs)) if sigs and a0 and a1 else None,
                new_sentence_signature_count=len(current_sigs-{tuple(v['words']) for v in e0 if v['type']=='S'}),
                sentence_pairs_delta=m['sentence_pairs']-m0['sentence_pairs'],
                r1_coverage_delta=sub(m['r1_coverage'],m0['r1_coverage']),
                r2_coverage_delta=sub(m['r2_coverage'],m0['r2_coverage']),
                target_change_fraction=mean(ids[p]!=s['orig'][p] for p in s['B']),
                target_old_id_restore_fraction=mean(ids[p]==s['state'][p] for p in s['B']),
                outside_A_B_C_change_fraction=mean(ids[p]!=s['orig'][p] for p in range(len(ids)-1) if p not in excluded),
                effective_length=len(ids)-1,remaining_masks=ids.count(MASK),eos=ids.index(EOS),**m)


def sub(a,b):
    return a-b if a is not None and b is not None else None


def replay(s,r):
    name=r['name']
    q=s['feasibility']
    expected=q['natural_target_only'] if name=='C0' else q['matched_asym_natural'] if name in ('C3','C4') else q['matched_joint']
    asym=name in ('C3','C4')
    second=s['A'] if name in ('C1','C3') else s['C'] if name in ('C2','C4') else []
    assert name=='C0' or r['quota']==expected or r['status']=='NOT_FEASIBLE_ranking_capacity'
    if asym:
        assert len(s['A'])==len(s['C'])==q['asym_explicit_restore']==len(second)
    x=masked(s['state'],s['B']+second)
    isolated=set(second) if asym else set()
    remaining=expected.copy()
    restores=[]
    natural=0
    for expected_forward,f in enumerate(r['frames'],s['forward']+1):
        assert f['forward']==expected_forward
        assert f['before']==x and len(f['positions'])==len(f['ids'])==f['quota']==remaining.pop(0)
        assert len(f['positions'])==len(set(f['positions']))
        assert x.count(MASK)-len(isolated)==f['quota']+sum(remaining)
        for p,id in zip(f['positions'],f['ids'],strict=True):
            assert x[p]==MASK and p not in isolated and id not in SPECIAL
            x[p]=id
            natural+=1
        if name!='C0':
            assert x==f['after_model'] and sorted(isolated)==f['isolated_before']
        old=f.get('explicit_restore',[])
        if old:
            assert set(p for p,_ in old)==isolated and len(old)==len(second)
            assert all(x[p]!=MASK for p in s['B']) and f['forward']<s['limit']
            for p,v in old:
                assert x[p]==MASK and v==s['state'][p]
                x[p]=v
                restores.append(p)
            isolated.clear()
        assert f['after']==x
        if name!='C0':
            assert sorted(isolated)==f['isolated_after']
    if 'final_ids' in r:
        assert not remaining and not isolated and x==r['final_ids'] and MASK not in x and x[-1]==EOS
        assert r['logical_nfe']==s['limit'] and len(r['frames'])==s['limit']-s['forward']
        assert len(restores)==(len(second) if asym else 0) and len(set(restores))==len(restores)
        if name!='C0':
            assert natural==r['natural_commits'] and len(restores)==r['explicit_restore_count']
    return natural,restores


def restoration_snapshot(s,frames):
    restored=[f for f in frames if f.get('explicit_restore')]
    assert len(restored)<=1
    if not restored:
        return {}
    f=restored[0]
    a,b=s['A'],s['B']
    x=f['after']
    return dict(reference_text_after_release=token_text(x,a),
                target_text_after_release=token_text(x,b),
                reference_target_same_words_after_release=words(token_text(x,a))==words(token_text(x,b)),
                context_masks_at_release=x.count(MASK),
                restoration_followed_by_forward=any(v['forward']>f['forward'] for v in frames))


def quality(r,notes):
    note=notes.get(r['output_sha256'])
    if not note:
        return dict(quality_layer='A' if r['target_old_id_restore_fraction']==1 else 'PENDING_FACT_REVIEW',
                    fact_review_status='PENDING_FACT_REVIEW')
    retained,new,bad=(note[k] for k in ('retained_original_supported','new_supported','incorrect_or_unverified'))
    code=note['quality_layer']
    assert code in ('A','B','C','D','E')
    if code in ('D','E'):
        assert not note['grammar_degraded'] and not note['true_facts_lost']
    if code=='E':
        assert r['literal_target_eliminated'] and note['target_semantic_repeat_remaining'] is False
    return dict(fact_review_status='ASSISTANT_QUALITATIVE_IMAGE_REVIEW',
                retained_original_fact_count=len(retained),new_supported_fact_count=len(new),
                incorrect_or_unverified_count=len(bad),**note)


def c_tables(s,z,notes,unavailable):
    common=dict(case=s['case'],image_id=s['image_id'],state_forward=s['forward'],A=s['A'],B=s['B'],C=s['C'])
    if not z or not z['arms']:
        return [dict(common,branch=f'C{i}',status=z['status'] if z else unavailable,
                     logical_nfe=None,natural_commits=None,explicit_restore_count=None,release_forward=None,
                     literal_target_eliminated=None,target_semantic_repeat_remaining=None,sentence_pairs=None,
                     r1_coverage_delta=None,r2_coverage_delta=None,retained_original_fact_count=None,
                     new_supported_fact_count=None,incorrect_or_unverified_count=None,grammar_degraded=None,
                     target_change_fraction=None,outside_target_and_this_secondary_change_fraction=None,
                     quality_layer=None) for i in range(5)],[]
    rows=[];timeline=[]
    by_name={r['name']:r for r in z['arms']}
    if {'C3','C4'}<=by_name.keys():
        assert by_name['C3']['quota']==by_name['C4']['quota']
    for r in z['arms']:
        natural,explicit=replay(s,r)
        reused=r['status']=='REUSED_EXACT_HISTORY'
        row=dict(common,branch=r['name'],status=r['status'],logical_nfe=r.get('logical_nfe'),seconds=r.get('seconds'),
                 actual_forwards=0 if reused else sum(v.get('actual_forward',False) for v in r['frames']),
                 historical_continuation_steps=len(r['frames']) if reused else None,
                 natural_commits=natural,explicit_restore_count=len(explicit),explicit_restoration_positions=explicit,
                 planned_natural_quota=r.get('quota',s['feasibility']['natural_target_only']),
                 release_forward=r.get('release_forward'),unfinished_masks=r.get('remaining_masks'),reason=r.get('reason'),
                 **restoration_snapshot(s,r['frames']))
        if 'final_ids' in r:
            m=effect_metrics(s,r['final_ids'])
            second=s['A'] if r['name'] in ('C1','C3') else s['C'] if r['name'] in ('C2','C4') else []
            if second:
                m['outside_target_and_this_secondary_change_fraction']=mean(
                    r['final_ids'][i]!=s['orig'][i] for i in range(len(s['orig'])-1) if i not in set(s['B']+second))
            row.update(m)
            row.update(quality(m,notes))
        rows.append(row)
        if r['name']=='C0':
            continue
        previous={}
        seen_nonold=set()
        for fr in r['frames']:
            actual_context=[[p,v] for p,v in zip(fr['positions'],fr['ids'],strict=True) if p not in s['B']]
            before,_=visible(fr['before'],s['words'])
            after,_=visible(fr['after'],s['words'])
            before_items={(v['kind'],tuple(v['positions'])) for v in before}
            new=[v for v in after if (v['kind'],tuple(v['positions'])) not in before_items and not set(v['positions'])&set(s['B'])]
            for p,z in fr['watched'].items():
                j=int(p);old=s['state'][j]
                if z['top1']!=old:
                    seen_nonold.add(j)
                regain=j in seen_nonold and previous.get(j,old)!=old and z['top1']==old
                previous[j]=z['top1']
                v=fr['after'][j]
                timeline.append(dict(case=s['case'],stage=s['stage'],image_id=s['image_id'],source_arm='E11_'+r['name'],
                    forward=fr['forward'],position=j,old_id=old,top1=z['top1'],top1_text=TK.decode([z['top1']]),
                    old_probability=z['old_probability'],old_rank=z['old_rank'],margin=z['margin'],entropy_nats=z['entropy_nats'],
                    top5_ids=z['topk_ids'],top5_p=z['topk_p'],flipped_to_old_after_nonold=regain,
                    commit_id=v if v!=MASK else None,commit_restored=v==old if v!=MASK else None,
                    is_first=fr['forward']==s['forward']+1,context_commits=actual_context,
                    new_visible_context_templates=new,outside_copy_count=sum(not set(k['positions'])&set(s['B']) for k in before),
                    isolated_before=fr['isolated_before'],isolated_after=fr['isolated_after'],
                    target_masks_before=fr['target_masks_before'],explicit_restore=fr['explicit_restore']))
    return rows,timeline


def heatmap(timeline):
    groups=defaultdict(dict)
    for r in timeline:
        key=(r['case'],r['stage'],r['source_arm'])
        groups[key][(int(r['position']),int(r['forward']))]=r
    h=['<!doctype html><html lang="zh"><meta charset="utf-8"><title>E11 置信度轨迹</title>',
       '<style>body{font:16px system-ui,sans-serif;margin:2rem}section{overflow:auto}table{border-collapse:collapse}td,th{min-width:38px;padding:.3em;text-align:center;border:1px solid #fff}h2{font-size:1.15em}</style>',
       '<h1>靶 Token 旧 ID 概率</h1><p>色深为旧 ID 概率。空格表示该位置已提交或未观测。* 为本轮自然提交，↺ 为 Top-1 回到旧 ID。E11_ 开头的是本轮续推，其余来自 E9-R / E10。</p>']
    for (case,stage,arm),rows in groups.items():
        coords=sorted({a for a,_ in rows});steps=sorted({b for _,b in rows})
        h.append(f'<section><h2>{escape(case)} · {escape(stage)} · {escape(arm)}</h2>')
        h.append('<table><tr><th>位置</th>'+''.join(f'<th>F{x}</th>' for x in steps)+'</tr>')
        for j in coords:
            line=[f'<tr><th>{j}</th>']
            for f in steps:
                z=rows.get((j,f))
                if z is None:
                    line.append('<td>–</td>')
                    continue
                p=float(z['old_probability'])
                mark=('↺' if str(z['flipped_to_old_after_nonold'])=='True' else '')+('*' if z.get('commit_id') not in (None,'') else '')
                tip=escape(f"旧 ID {z['old_id']}；Top-1 {z['top1_text']}；原排名 {z['old_rank']}",quote=True)
                line.append(f'<td title="{tip}" style="background:#173f7b;color:white;background-color:rgba(16,77,160,{.15+.82*p:.3f});color:{"white" if p>.64 else "#142e56"}">{p:.2f}{mark}</td>')
            h.append(''.join(line)+'</tr>')
        h.append('</table></section>')
    (HERE/'e11_confidence_heatmap.html').write_text('\n'.join(h+['</html>']))


def visual_gallery(states,rows):
    out=['<!doctype html><html lang="zh"><meta charset="utf-8"><title>E11 图文审阅</title>',
         '<style>body{font:16px system-ui,sans-serif;max-width:1080px;margin:2rem auto;padding:0 1rem}img{max-height:380px;max-width:100%}p{white-space:pre-wrap}article{border-top:1px solid #aae;padding:1rem 0}</style>',
         '<h1>E11 图文核查</h1><p>A 完全恢复；B 字面改变仍有语义重复；C 重复减少伴随事实或句法损伤；D 质量保持型部分改善；E 质量保持型完整修复。助手定性核对原图，不是独立盲评。</p>']
    for s in states:
        case=s['case']; img=BASE/'sources/images/images'/s['image']
        assert sha(img)==s['image_sha256']
        url='data:image/jpeg;base64,'+base64.b64encode(img.read_bytes()).decode()
        baseline=TK.decode(s['orig'][:-1],skip_special_tokens=True)
        out+= [f'<section><h2>{escape(case)} · F{s["forward"]}</h2><img src="{url}" alt="{escape(s["image"])}">',
                f'<h3>原生输出</h3><p>{escape(baseline)}</p>']
        for row in rows:
            if row['case']!=case:
                continue
            if 'text' not in row:
                out.append(f'<article><h3>{row["branch"]}</h3><p>{escape(row["status"])}</p></article>')
                continue
            out.append(f'<article><h3>{row["branch"]} · {escape(row["quality_layer"])}</h3><p>{escape(row["text"])}</p>'
                       f'<p>{escape(row.get("image_evidence","事实审阅待完成。"))}</p>'
                       +''.join(f'<p><strong>{label}</strong>　{escape("；".join(row.get(field,[])) or "—")}</p>'
                                for label,field in [('保留的可见事实','retained_original_supported'),
                                    ('新增的可见事实','new_supported'),('丢失的可见事实','true_facts_lost'),
                                    ('错误或无法核实','incorrect_or_unverified'),('句法例子','grammar_examples')])
                       +'</article>')
        out.append('</section>')
    (HERE/'e11_visual_fact_review.html').write_text('\n'.join(out+['</html>']))


def main():
    plan=read(HERE/'plan.json')
    assert sha(HERE/'plan.json')==read(HERE/'seal.json')['plan_sha256']
    notes=peek(HERE/'quality_notes.json',{})
    state={'launcher':peek(EVIDENCE/'launcher_state.json'),'cpu_frozen':plan['states'],'native':[]}
    with (HERE/'archived_recovery.csv').open() as f:
        archived=list(csv.DictReader(f))
    timeline=archived.copy()
    summary_b=[]; per=[];att=[];c=[]
    stage=(state['launcher'] or {}).get('stage')
    not_available={'running':'PENDING_INFERENCE','failed_preserved':'NOT_RUN_SERVICE_FAILURE',
                   'complete':'NOT_RUN_NO_MEASUREMENT'}.get(stage,'NOT_RUN_WAITING_GPU')
    for s in plan['states']:
        case=s['case']
        gate=peek(RUN/f'{case}_validation.json')
        state['native'].append(dict(case=case,**{k:v for k,v in (gate or {'status':'NOT_RUN_WAITING_GPU'}).items() if k!='case'}))
        if gate and gate['status']=='PASS':
            assert gate['state_sha256']==s['state_sha256'] and gate['exact_final_ids']
            assert gate['geometry']['image_sha256']==s['image_sha256']
            assert len(gate['checks'])==s['limit']-s['forward']
        unavailable=gate['status'] if gate and gate['status']!='PASS' else not_available
        primary,detail,attention=b_tables(s,peek(RUN/f'{case}_B.json'),unavailable)
        summary_b+=primary;per+=detail;att+=attention
        r,t=c_tables(s,peek(RUN/f'{case}_C.json'),notes,unavailable)
        c+=r;timeline+=t
    joint=[r for r in c if r['branch'] in ('C0','C1','C2')]
    asym=[r for r in c if r['branch'] in ('C3','C4')]
    state['cpu_frozen']=[{k:s[k] for k in ('case','image_id','image_sha256','forward','state_sha256','normal_status','feasibility')} for s in plan['states']]
    write('e11_state_validation.json',state)
    csv_out('e11_reference_counterfactual.csv',summary_b)
    csv_out('e11_counterfactual_positions.csv',per)
    csv_out('e11_observed_attention.csv',att)
    csv_out('e11_joint_remasking_results.csv',joint)
    csv_out('e11_asymmetric_remasking_results.csv',asym)
    csv_out('e11_recovery_timeline.csv',timeline)
    heatmap(timeline)
    visual_gallery(plan['states'],c)
    write('audit.json',dict(b=summary_b,c=c,gpu=peek(RUN/'complete.json'),archived_rows=len(archived),new_timeline=len(timeline)-len(archived)))


if __name__=='__main__':
    main()
