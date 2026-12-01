"""Independently audit E12 evidence or emit explicit pending states."""
import base64
from collections import Counter
from html import escape
from pathlib import Path
import re
import sys
from statistics import mean

from prepare import HERE,BASE,TK,MASK,EOS,SPECIAL,e1,read,write,sha,ids_sha,dec,dump_csv,words
sys.path.insert(0,str(BASE/'E8'))
from analyze_length import lexical_metrics

EVIDENCE=HERE/'evidence'


def peek(path,default=None):
    return read(path) if path.exists() else default


def lexical_scored(ids):
    x=dec(ids)
    marks=e1.spans(x)
    metrics=lexical_metrics(ids[:-1],x)
    spans=[v.span() for v in re.finditer(e1.WORD,x)]
    for kind in ('R1','R2'):
        covered=[w for e in marks if e['kind']==kind for w in e['span_chars']]
        metrics[kind]=sum(any(lo<b and a<hi for lo,hi in covered) for a,b in spans)/len(spans) if spans else None
    return x,metrics,marks


def validate(s,r):
    ctrl=s['controls'][r['branch']]
    x=s['state'].copy()
    assert ctrl is not None
    isol=s['isolated'].copy()
    restored=dict(s['restore'])
    for i,f in enumerate(r['frames']):
        assert f['forward']==s['forward']+i
        assert f['before']==x and f['priority_positions']==(ctrl if not i else [])
        assert f['isolated_before']==isol
        z=f['positions']
        assert len(z)==len(set(z))==len(f['ids'])==f['quota']==s['quota'][i]
        assert not set(z)&set(isol) and all(x[j]==MASK for j in z)
        assert all(j in z for j in f['priority_positions'])
        for j,t in zip(z,f['ids'],strict=True):
            if not i and j in ctrl:
                assert t==s['first_diag'][str(j)]['top1']
            assert t not in SPECIAL
            x[j]=t
        assert x==f['after_model']
        if f['explicit_restore']:
            assert all(x[j]!=MASK for j in s['target']) and f['forward']<s['limit']
            assert f['explicit_restore']==[[j,restored[j]] for j in isol]
            for j,t in f['explicit_restore']:
                assert x[j]==MASK
                x[j]=t
            isol=[]
        assert x==f['after'] and isol==f['isolated_after']
    if r['status']=='MEASURED':
        assert not isol and MASK not in x and x[-1]==EOS and len(x)==s['gen_len']
        assert len(r['frames'])==s['remaining_forward'] and r['logical_nfe']==s['limit']
        assert x==r['final_ids']
        if r['branch']=='B0':
            assert s['archived_final']==x


def evaluate(s,r,base,notes):
    ids=r['final_ids']; selected=s['selected']; native=s['native_ids']
    outside=sorted(set(s['target'])-set(selected))
    text,x,ev=lexical_scored(ids)
    native_text,orig,orig_ev=lexical_scored(native)
    e1.map_events(orig_ev,e1.align(TK,native_text,native[:-1],True))
    signatures=lambda events:{tuple(f['words']) for f in events if f['type']=='S'}
    A,B=set(s['reference']),set(s['target'])
    associated=set()
    for item in orig_ev:
        if item['type']=='S' and item.get('mapped'):
            left,right=set(item['first_token_overlaps']),set(item['later_token_overlaps'])
            if (A&left and B&right) or (A&right and B&left):
                associated.add(tuple(item['words']))
    sha_text=ids_sha(ids)
    ref=[ids[j] for j in s['reference']]
    target=[ids[j] for j in s['target']]
    b0=base.get('final_ids') if base else None
    support=notes.get(sha_text,{})
    grade=support.get('quality_layer')
    if grade in ('D','E'):
        assert support.get('against_native') and not support.get('facts_lost') and not support.get('syntax_degraded')
    return dict(final_ids_sha256=sha_text,text=text,native_text=dec(native),logical_nfe=r['logical_nfe'],
                eos=ids.index(EOS),final_mask_count=ids.count(MASK),effective_length=len(ids)-1,
                target_text=dec(target),reference_text=dec(ref),literal_target_same_as_reference=words(dec(target))==words(dec(ref)),
                original_target_sentence_signatures=sorted(associated),
                original_target_sentence_signature_remains=bool(associated&signatures(ev)) if associated else None,
                official_sentence_pairs=x['sentence_pairs'],native_sentence_pairs=orig['sentence_pairs'],
                r1_word_coverage=x['R1'],r2_word_coverage=x['R2'],
                native_r1_word_coverage=orig['R1'],native_r2_word_coverage=orig['R2'],
                new_sentence_signatures=sorted(signatures(ev)-signatures(orig_ev)),
                candidate_positions_final_ids=[ids[j] for j in selected],
                candidate_ids_kept=sum(ids[j]==v for j,v in zip(selected,s['selected_ids'],strict=True)),
                candidate_k=len(selected),other_target_changed_vs_B0=sum(ids[j]!=b0[j] for j in outside) if b0 else None,
                final_equal_B0=ids==b0 if b0 else None,
                outside_target_changed_vs_B0=sum(ids[j]!=b0[j] for j in range(len(ids)-1) if j not in B) if b0 else None,
                other_target_scope=len(outside),other_target_old_id_count=sum(ids[j]==s['old'][j] for j in outside),
                other_target_text=dec([ids[j] for j in outside]),
                release_forward=r.get('release_forward'),quality_layer=grade or 'PENDING_FACT_REVIEW',
                actual_suffix_model_calls=len(r['frames']) if r['branch']=='B0' else len(r['frames'])-1,
                seconds=r.get('seconds'),**{k:v for k,v in support.items() if k!='quality_layer'})


def project(s,results,states,notes,unavailable):
    pool={r['branch']:r for r in results}
    b0=pool.get('B0')
    b0_steps={f['forward']:f for f in b0['frames']} if b0 else {}
    control=[];timeline=[]
    for name,positions in s['controls'].items():
        r=pool.get(name)
        common=dict(label=s['label'],case=s['case'],forward=s['forward'],arm=name,positions=positions,
                    logical_budget=s['limit'],first_frame_quota=s['quota'][0],candidate=s['phrase'],control_K=len(s['selected']),
                    top1_p=s['top1_p_by_arm'].get(name),
                    status=r['status'] if r else 'NOT_RUN_NO_LEGAL_DISJOINT_SPAN' if positions is None else unavailable)
        if r and r.get('frames'):
            validate(s,r)
        if r and r['status']=='MEASURED':
            common.update(evaluate(s,r,b0,notes))
        if r and r.get('mismatch'):
            common['mismatch']=r['mismatch']
        control.append(common)
        previous={}
        if not r:
            continue
        for f in r['frames']:
            obs={int(j):v for j,v in f['target_topk'].items()}
            outside=dict(zip(f['outside_mask_positions'],f['outside_top1'],strict=True))
            b=b0_steps.get(f['forward'])
            baseline=dict(zip(b['outside_mask_positions'],b['outside_top1'],strict=True)) if b else {}
            cross=sorted(baseline.keys()&outside.keys())
            reserved=set(s['selected'])
            nonpriority={j:v for j,v in obs.items() if j not in reserved}
            flips=[j for j,v in nonpriority.items() if j in previous and previous[j]!=v['top1']]
            previous={j:v['top1'] for j,v in nonpriority.items()}
            timeline.append(dict(label=s['label'],arm=name,forward=f['forward'],quota=f['quota'],
                outside_both_mask_count=len(cross),outside_top1_changes=sum(outside[j]!=baseline[j] for j in cross),
                outside_mask_positions=f['outside_mask_positions'],outside_top1=f['outside_top1'],outside_top1_p=f['outside_top1_p'],
                active_target_topk=obs,non_proposal_old_probability_avg=mean(v['old_probability'] for v in nonpriority.values()) if nonpriority else None,
                non_proposal_top1_temporal_flip_positions=flips,actual_commits=f['positions'],actual_ids=f['ids'],
                candidate_ids_present=f['candidate_ids_present'],explicit_restore=f['explicit_restore'],
                isolated_before=f['isolated_before'],isolated_after=f['isolated_after']))
    return control,timeline


def quality_page(states,rows):
    body=['<!doctype html><html lang="zh"><meta charset="utf-8"><title>E12 图文核查</title>',
          '<style>body{font:16px system-ui,sans-serif;max-width:1040px;margin:2rem auto;padding:0 1rem}img{max-height:380px;max-width:100%}p{white-space:pre-wrap}article{border-top:1px solid #aae;padding:1rem 0}</style>',
          '<h1>E12 图文核查</h1><p>记录与原生全文相比的可见事实、丢失及句法。审阅属于助手对原图的定性核查。D 和 E 分别为保质的局部及完整修复。</p>']
    for s in states:
        path=BASE/'sources/images/images'/s['image']
        assert sha(path)==s['image_sha256']
        pic=base64.b64encode(path.read_bytes()).decode()
        body+= [f'<h2>{escape(s["label"])} · F{s["forward"]}</h2><img src="data:image/jpeg;base64,{pic}" alt="原图">',
                 f'<p>冻结局部候选：{escape(s["phrase"])}</p>',
                 f'<h3>原生描述</h3><p>{escape(dec(s["native_ids"]))}</p>']
        for r in (t for t in rows if t['label']==s['label']):
            title=escape(r['arm'])+' · '+escape(r.get('quality_layer',r['status']))
            body.append(f'<article><h3>{title}</h3><p>{escape(r.get("text","此臂尚无有效输出。"))}</p>')
            for key,label in (('image_evidence','图像证据'),('facts_retained','事实保留'),('facts_lost','事实丢失'),
                              ('new_supported','新增可见事实'),('errors_or_unknown','错误或无法核实'),('grammar_examples','句法')):
                if key in r:
                    value=r[key]
                    value='；'.join(value) if isinstance(value,list) else str(value)
                    body.append(f'<p><strong>{label}</strong>　{escape(value)}</p>')
            body.append('</article>')
    (HERE/'e12_quality_review.html').write_text('\n'.join(body+['</html>']))


def main():
    p=read(HERE/'plan.json')
    seal=read(HERE/'seal.json')
    assert seal['plan_sha256']==sha(HERE/'plan.json') and seal['proposals_sha256']==sha(HERE/'e12_frozen_proposals.jsonl')
    launcher=peek(EVIDENCE/'launcher_state.json',{})
    run=EVIDENCE/'run'
    status=launcher.get('stage','NOT_DEPLOYED')
    unavailable={'complete':'NOT_RUN_GATE','running':'PENDING_GPU_RESULTS',
                 'failed_preserved':'NOT_RUN_SERVICE_FAILURE'}.get(status,'NOT_RUN_WAITING_GPU')
    quality=peek(HERE/'quality_notes.json',{})
    validation=[]; rows=[]; timeline=[]
    for s in p['states']:
        label=s['label']
        a=peek(run/f'{label}_validation.json',{'status':unavailable})
        if a['status']=='PASS':
            assert a['state_sha256']==s['state_sha256']
            assert a['geometry']['prompt_embedding_sha256']==s['archive_geometry']['prompt_embedding_sha256']
        validation.append(dict(label=label,state_sha256=s['state_sha256'],first_quota=s['quota'][0],total_budget=s['limit'],
                               archive_sha256=s['archive_sha256'],cpu_plan='PASS',gpu=a))
        rr,tt=project(s,peek(run/f'{label}_arms.json',[]),a,quality,a['status'] if a['status']!='PASS' else unavailable)
        rows+=rr;timeline+=tt
    write('e12_state_validation.json',dict(launcher=launcher,states=validation,sky_input_equivalence=p['sky_state_equivalence']))
    dump_csv('e12_recommitment_controls.csv',rows)
    dump_csv('e12_recommitment_trajectories.csv',timeline,default=('label','arm','forward','quota','candidate_ids_present'))
    quality_page(p['states'],rows)
    write('audit.json',dict(gpu=peek(run/'complete.json'),controls=rows,timeline_rows=len(timeline)))


if __name__=='__main__':
    main()
