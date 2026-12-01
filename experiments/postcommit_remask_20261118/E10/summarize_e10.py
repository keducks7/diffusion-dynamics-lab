"""Audit sealed E10 evidence and produce per-position and per-arm tables."""
import base64
from html import escape
from statistics import mean, median
import sys

from prepare_e10 import BASE, HERE, EOS, MASK, SPECIAL, TK, csv_out, e1, ids_sha, read, save, sha

sys.path.insert(0, str(BASE/'e2b'))
from analyze_length import lexical_metrics
from judgment import assess

RUN=HERE/'evidence'/'run'
REVIEW=HERE/'e10_review_notes.json'

# Read the already measured temporary Top-1 phrases against the original
# images. A supported component need not make the whole phrase factual.
TEMPORARY_REVIEW={
    ('022','full_phrase'):{
        'B0':('不连贯','塔可见；其余词未形成关系'),
        'B1':('不连贯','塔轮廓可见；冠词相邻，谓词连接不完整'),
        'B2':('局部连贯','夜空和塔身灯光对比可见；其他位置生成 contrast，全文原生已描述夜空'),
        'B3':('不连贯','其他位置同时出现 windows，但连续复词，未形成可核实的关系'),
        'B4':('不连贯','塔结构可见；普通词周围没有形成新增关系'),
    },
    ('022','full_sentence'):{
        'B0':('不连贯','塔可见；重复主谓和标点'),
        'B1':('不连贯','深蓝天空与塔轮廓有图像依据；重复冠词和标点破坏句法'),
        'B2':('不连贯','夜空有图像依据；其余词未形成新视觉关系'),
        'B3':('不连贯','可见拱窗；windows of the arches 未构成可独立核实的新命题'),
        'B4':('不连贯','蓝天可见；同词重复，其余词偏场景评价'),
    },
    ('007','full_phrase'):{
        'B0':('不连贯','缺少所指实体；the 重复'),
        'B1':('局部连贯','保留左侧模板；未指定所指实体'),
        'B2':('局部连贯','街道可见；保留左侧模板，未指定所指实体'),
        'B3':('不连贯','自行车道可见；其他词转向 middle，但未形成可核实的新关系'),
        'B4':('不连贯','缺少所指实体；the 重复'),
    },
}


def decode(ids):
    return TK.decode(ids,skip_special_tokens=True)


def stats(rows):
    return dict(n=len(rows),mean_old_probability=mean(r['old_probability'] for r in rows),
                mean_entropy_nats=mean(r['entropy_nats'] for r in rows),
                old_is_top1=sum(r['old_id']==r['top1'] for r in rows),
                **{f'{k}_vs_{ref}':fn(r[f'{metric}_vs_{ref}'] for r in rows)
                   for ref in ('B0','B1','B4')
                   for k,metric,fn in [('flips','top1_diff',sum),('js_median','js',median),
                                       ('mean_delta_old_p','old_probability_delta',mean)]})


def replay(r,p,limit,first,quota):
    x=p['base_state'].copy()
    for k in r['scope']:
        assert x[k] not in SPECIAL
        x[k]=MASK
    assert len(r['frames'])==limit-first+1==len(quota)
    for i,(f,q) in enumerate(zip(r['frames'],quota,strict=True)):
        assert f['forward']==i+first and f['quota']==q and f['before']==x
        positions=f['positions']
        assert len(positions)==len(set(positions))==q
        for k,v in zip(positions,f['ids'],strict=True):
            assert x[k]==MASK and v not in SPECIAL
            x[k]=v
        assert f['after']==x
        if i==0 and r['status']=='REUSED_EXACT_E9R' and r['name']=='C1':
            assert not set(positions)&set(r['scope'])
        if i==0 and r.get('hold'):
            assert set(positions)&set(r['scope'])==({r['anchor'][0]} if r.get('anchor') else set())
            if r.get('anchor'):
                k,v=r['anchor']
                assert x[k]==v and k in positions and r['frames'][1]['before'][k]==v
    assert len(x)==len(p['original_ids']) and x==r['final_ids']
    assert MASK not in x and x[-1]==EOS and EOS not in x[:-1]
    assert r['logical_nfe']==limit
    return x


def facts(p,r,limit,first,quota,target,reference,notes):
    result=dict(case=p['case'],stage=p.get('stage','L256_S64'),branch=r['name'],status=r['status'],
                K=len(r.get('scope',[])),start_forward=first,logical_nfe=r.get('logical_nfe'),
                new_forward=sum(x.get('actual_forward',False) for x in r.get('frames',[])),
                exact_state_logit_reuse=sum(x.get('actual_forward') is False for x in r.get('frames',[])),
                seconds=r.get('seconds'),quota=quota,forced_anchor=r.get('anchor'))
    if 'final_ids' not in r:
        return result
    out=replay(r,p,limit,first,quota)
    pre=p['original_ids']
    txt=decode(out[:-1])
    before=decode(pre[:-1])
    events=e1.spans(before)
    mapping=e1.align(TK,before,pre[:-1],True)
    e1.map_events(events,mapping)
    words=target.get('words',[]) if isinstance(target,dict) else target
    match=next((e for e in events if e['type']=='S' and e['words']==words and e.get('mapped')
                and set(reference).issubset(set(e['first_token_overlaps'])|set(e['later_token_overlaps']))),None)
    current=e1.spans(txt)
    metric=lexical_metrics(out[:-1],txt)
    g=assess(TK,dict(eos_position=len(out)-1,original_text=before,events=events,target=match),
             dict(raw_ids_after=out,metrics_after={'text':txt})) if match else {}
    signature=any(e['type']=='S' and e['words']==words for e in current)
    full_lexical_removal=(not signature if metric['eval_sentence_r3'] else None)
    changed=[i for i,(a,b) in enumerate(zip(pre,out,strict=True)) if a!=b]
    slot=p.get('position') if r.get('anchor') else None
    positions=set(r['scope'])
    note=notes.get(ids_sha(out),{})
    same=out==pre
    quality='SAME_AS_NATIVE' if same else note.get('status','PENDING')
    mark='INCONCLUSIVE'
    if same or signature or g.get('new_r3') or quality=='FAIL':
        mark='NOT_SUPPORTED'
    elif full_lexical_removal is True and not metric['content_sentence_r3'] and quality=='PASS':
        mark='SUPPORTED'
    first_frame=r['frames'][0]
    watched=first_frame.get('watched')
    p0=mean(v['old_probability'] for v in watched.values()) if watched else None
    result.update(**metric,output_sha256=ids_sha(out),restored=sum(out[k]==p['base_state'][k] for k in positions),
                  initial_span_mean_old_probability=p0,repeat_signature_present=signature,
                  target_repeat_removed=full_lexical_removal,**g,final_diff=len(changed),
                  non_anchor_final_diff=sum(k!=slot for k in changed),
                  non_anchor_inside_edited_span=sum(k in positions and k!=slot for k in changed),
                  eos=out.index(EOS),valid_length=len(out)-1,masks=out.count(MASK),
                  shape_state_ids_sha256=ids_sha(first_frame['before']),
                  target_after=decode([out[k] for k in (p.get('scope') or p['span'])]),
                  reference_after=decode([out[k] for k in reference]),
                  exact_sentence_signatures=[e['words'] for e in current if e['type']=='S'],
                  review_status=quality,quality_note=note.get('note'),
                  semantic_repeat_review=note.get('semantic_repeat_review'),
                  quality_excerpt=note.get('example'),classification=mark,
                  text=txt)
    return result


def analyze():
    plan=read(HERE/'plan.json')
    assert sha(HERE/'plan.json')==read(HERE/'seal.json')['plan_sha256']
    notes=read(REVIEW) if REVIEW.exists() else {}
    state={'B':[],'D':[]}
    bs=[];queries=[];cs=[];ds=[]
    for p in plan['main']:
        key=p['case']+'_'+p['stage']
        f=RUN/(key+'_B.json')
        image=next(s['image'] for s in plan['original_cases'] if s['case']==p['case'])
        if not f.exists():
            continue
        z=read(f)
        b={k:v for k,v in z.items() if k not in ('rows','provisional')}
        state['B'].append(b)
        if z['status']!='MEASURED':
            bs.append(dict(case=p['case'],stage=p['stage'],status=z['status']))
            continue
        assert z['slot']==p['position'] and set(z['states'])==set(p['anchor_ids'])
        assert z['geometry']['image_sha256']==next(
            s['image_sha256'] for s in plan['original_cases'] if s['case']==p['case'])
        archived={v['pos']:v for v in p['historical_reuse']['C0']['trace'][0]['diagnostics']}
        gate_rows=[v for v in z['rows'] if v['arm']=='B0']
        gaps=[abs(v['old_probability']-archived[v['position']]['original_probability']) for v in gate_rows]
        assert all(v['topk_ids']==archived[v['position']]['top5_ids'] for v in gate_rows)
        assert max(gaps)<=1e-10
        b['independent_b0_archive_check']=dict(other_positions=len(gate_rows),all_top5_ids_equal=True,
                                              largest_old_probability_difference=max(gaps))
        for arm,id in p['anchor_ids'].items():
            v=z['states'][arm]
            cur=p['initial_masked_state'].copy()
            if id is not None:
                cur[p['position']]=id
            assert v['state_sha256']==ids_sha(cur) and v['number_masks']==cur.count(MASK)
            assert cur.count(MASK)==p['initial_masked_state'].count(MASK)-int(id is not None)
            assert v['anchor_self_excluded'] and v['token_differences']==([p['position']] if id is not None else [])
            rows=[r for r in z['rows'] if r['arm']==arm]
            assert {r['position'] for r in rows}==set(p['scope'])-{p['position']}
            prefix=dict(case=p['case'],stage=p['stage'],forward=p['f']+1,position=p['position'],
                        arm=arm,status=z['status'],anchor=decode([id]).strip() if id is not None else None,
                        anchor_id=id,**z['position_info'].get(arm,{}))
            provisional=next(v for v in z['provisional'] if v['arm']==arm)
            grammar,facts_note=TEMPORARY_REVIEW[(p['case'][-3:],p['stage'])][arm]
            bs.append(dict(prefix,**stats(rows),predicted_target=decode(provisional['target_provisional_sequence']),
                           provisional_grammar=grammar,provisional_image_support=facts_note))
            queries.extend(dict(case=p['case'],stage=p['stage'],forward=p['f']+1,anchor=prefix['anchor'],
                           **r,top1_decoded=decode([r['top1']]),topk_decoded=[decode([x]) for x in r['topk_ids']]) for r in rows)
        f=RUN/(key+'_C.json')
        if f.exists():
            for r in read(f)['arms']:
                row=facts(p,r,32,p['f']+1,p['quotas'],p['target'],p['reference'],notes)
                cs.append(dict(row,image=image,original_text=p['original_text'],
                               diagnostic_forwards_for_this_state=5,excluded_forced_anchor_from_diff=bool(r.get('anchor'))))
    for p in plan['D']:
        key=p['case']
        f=RUN/(key+'_D_gate.json')
        if not f.exists():
            continue
        g=read(f)
        state['D'].append(dict(case=key,**g))
        if g['status']!='PASS':
            for arm in ('partial_span','full_span','full_span_hold_1'):
                ds.append(dict(case=key,stage='L256_S64',branch=arm,status=g['status']))
            continue
        assert g['source_sha256']==p['source_sha256'] and g['final_ids_exact'] and len(g['checks'])==p['remaining']
        assert all(r['exact_commit'] for r in g['checks'])
        assert g['geometry']['image_sha256']==p['image_sha256']
        assert g['checks'][0]['state_sha256']==p['before_state_hash']
        f=RUN/(key+'_D.json')
        if f.exists():
            for r in read(f)['arms']:
                q=p['quotas_partial'] if r['name']=='partial_span' else p['quotas_full']
                row=facts(p,r,64,p['forward']+1,q,p['words'],p['reference'],notes)
                ds.append(dict(row,image=p['image'],original_text=p['original_text'],
                               independent_image_id=p['image_id'],native_replay_diagnostic_forward=p['remaining']))
    save('e10_anchor_state_validation.json',state)
    csv_out('e10_same_position_counterfactual.csv',bs)
    csv_out('e10_non_anchor_prediction_effects.csv',queries)
    csv_out('e10_guided_remasking_results.csv',cs)
    csv_out('e10_independent_span_controls.csv',ds)
    save('e10_audit_tables.json',dict(B=bs,C=cs,D=ds))
    build_review(cs,ds)


def build_review(cs,ds):
    groups={}
    for a in cs+ds:
        if 'text' not in a:
            continue
        group=groups.setdefault((a['case'],a['image']),dict(original=a['original_text'],outputs={}))
        h=a['output_sha256']
        out=group['outputs'].setdefault(h,dict(text=a['text'],note=a['quality_note'],status=a['review_status'],uses=[]))
        out['uses'].append(a['stage']+' '+a['branch'])
    elems=['<!doctype html><html lang="zh"><meta charset="utf-8"><title>E10 图文审阅</title>',
           '<style>body{font:17px system-ui,sans-serif;max-width:1000px;margin:2em auto;padding:1em}img{max-width:480px;width:100%;height:auto}article{padding:1em;border:1px solid #bbb;margin:1em 0}summary{cursor:pointer}p{white-space:pre-wrap}</style>',
           '<h1>E10 图文审阅</h1><p>候选按最终 Token IDs 去重。同一输出可对应多条分支，展开后显示分支信息。Oracle 词本身不计作新事实。</p>']
    for (k,image),group in groups.items():
        jpg=BASE/'sources'/'images'/'images'/image
        b64=base64.b64encode(jpg.read_bytes()).decode()
        elems.extend([f'<h2>{escape(k)}</h2>',f'<img src="data:image/jpeg;base64,{b64}" alt="{escape(image)}">',
                      f'<h3>原生描述</h3><p>{escape(group["original"])}</p>'])
        for i,(h,a) in enumerate(sorted(group['outputs'].items()),1):
            elems.append(f'<article id="{h}"><h3>候选 {i}</h3><p>{escape(a["text"])}</p>'
                         f'<details><summary>审阅和分支</summary><p>{escape(a["status"])} · {escape(a["note"] or "—")}<br>'
                         f'{escape(", ".join(a["uses"]))}</p></details></article>')
    elems.append('</html>')
    (HERE/'e10_visual_fact_review.html').write_text('\n'.join(elems))


if __name__=='__main__':
    analyze()
