"""Review actual scoped attention trajectories and all complete changed outputs."""
import csv,gzip,hashlib,json,math,sys
from collections import Counter,defaultdict
from html import escape
from pathlib import Path
from statistics import mean
H=Path(__file__).resolve().parent;R=H.parent
sys.path.insert(0,str(R/'EXP25-B'))
import replay as rep
from threshold500 import lexical,WORD
rep.initialize()

def average(seq):
    q=[x for x in seq if x is not None]
    return mean(q) if q else None

def tab(p):
    if not p.exists():return []
    with p.open() as f:return list(csv.DictReader(f))

def raw():
    out=[]
    for p in sorted((H/'evidence').glob('attempt*/results.jsonl.gz')):
        # Partial gzip streams can be copied for monitoring. Preserve only complete JSON lines.
        try:
            with gzip.open(p,'rt') as f:
                for l in f:
                    if not l.endswith('\n'):continue
                    out.append(dict(json.loads(l),attempt=p.parent.name))
        except EOFError:
            continue
    return out

def norm(s):
    return tuple(m.group().casefold() for m in WORD.finditer(s))

def cos(x,y):
    a=sum(v*v for v in x);b=sum(v*v for v in y)
    return sum(j*k for j,k in zip(x,y,strict=True))/math.sqrt(a*b) if a and b else None

def ov(x,y):
    x1=sum(x);y1=sum(y)
    return sum(min(a/x1,b/y1) for a,b in zip(x,y,strict=True)) if x1 and y1 else None

def js(x,y):
    x1=sum(x);y1=sum(y)
    if not x1 or not y1:return None
    total=0.
    for a,b in zip(x,y,strict=True):
        a/=x1;b/=y1;m=(a+b)/2
        total+=((a*math.log(a/m) if a else 0)+(b*math.log(b/m) if b else 0))/2
    return total

def attention_a(rows):
    group=defaultdict(dict)
    estimates=[]
    grids={x['image_id']:x for x in rows if x['kind']=='A_SHARED_STATE'}
    for r in rows:
        if r['kind']=='A_QUERY':
            key=(r['image_id'],r['target'])
            assert r['arm'] not in group[key]
            group[key][r['arm']]=r
    for (i,target),s in sorted(group.items()):
        if set(s)!={'REFERENCE','A','B','F'}:continue
        geo=grids.get(i)
        pos={v:k for k,v in enumerate(geo['visual_indices'])} if geo else {}
        indices=[pos[x[0]] for x in geo['grid']['positions']] if geo and geo['grid'] else []
        for q in ('A','B','F'):
            for other in (('REFERENCE','A') if q!='A' else ('REFERENCE',)):
                a,b=s[q],s[other]
                for layer in ('8','16','24','31'):
                    x=next(r for r in a['measures'] if str(r['layer'])==layer)
                    y=next(r for r in b['measures'] if str(r['layer'])==layer)
                    u=a['visual_vectors'][layer];v=b['visual_vectors'][layer]
                    estimates.append(dict(image_id=i,target=target,comparison=q+'_vs_'+other,layer=int(layer),
                        reference_token=b['token'],query_token=a['token'],same_id=a['token_id']==b['token_id'],
                        changed_in_F=a['changed_in_F'],frame=a['step'],other_frame=b['step'],
                        same_state=a['state_sha']==b['state_sha'],
                        visual_mass=x['visual_after'],ref_visual_mass=y['visual_after'],visual_entropy=x['entropy_after'],
                        ref_visual_entropy=y['entropy_after'],vis_text=x['visual_text_ratio'],ref_vis_text=y['visual_text_ratio'],
                        full_key_overlap=ov(u,v) if u and v else None,key_js=js(u,v) if u and v else None,
                        on_image_grid_overlap=ov([u[j] for j in indices],[v[j] for j in indices]) if u and v and indices else None,
                        hidden_cosine=cos(a['hidden'][layer],b['hidden'][layer])))
    if estimates:
        rep.tables(H/'a_query_comparison.csv',estimates)
        agg=defaultdict(list)
        for r in estimates:agg[r['comparison'],r['layer'],r['changed_in_F']].append(r)
        summaries=[]
        names=('visual_mass','ref_visual_mass','visual_entropy','ref_visual_entropy','vis_text','ref_vis_text',
               'on_image_grid_overlap','full_key_overlap','key_js','hidden_cosine')
        for (comp,layer,changed),r in sorted(agg.items()):
            by=defaultdict(list)
            for row in r:by[row['image_id']].append(row)
            summaries.append(dict(comparison=comp,layer=layer,changed_in_F=changed,independent_images=len(by),queries=len(r),
                **{m:average(average(x[m] for x in z) for z in by.values()) for m in names}))
        rep.tables(H/'a_summary.csv',summaries)
    return estimates

def per_branch(Raw,panel):
    source={b['image_id']:b for b in panel['B']}
    review={(int(d['image_id']),d['text_sha256']):d for d in tab(H/'quality_annotations.csv')}
    baselines={}
    parities={r['image_id']:r for r in Raw if r['kind']=='ZERO_PARITY'}
    for i in source:
        p=rep.ARCHIVE/'paths/C6'/f'{i}.json.gz'
        with gzip.open(p,'rt') as f:baselines[i]=json.load(f)
    out=[];index={};regional=[]
    for r in Raw:
        if r['kind'] not in ('BRANCH','INVALID_BRANCH'):continue
        i=r['image_id'];arm=r['arm'];n=baselines[i];case=source[i]
        l0=lexical(n['text'],n['ids'])
        row=dict(image_id=i,arm=arm,attempt=r['attempt'],status=r.get('status','INVALID'),native_nfe=n['nfe'],
                 native_r1=l0['R1'],native_r2=l0['R2'],native_r3=l0['R3'],native_r3_pairs=l0['R3_pairs'],
                 error=r.get('error'))
        if r['kind']=='BRANCH':
            text=r['text'];h=hashlib.sha256(text.encode()).hexdigest()
            idx=(i,h);same=text==n['text']
            lex=lexical(text,r['ids'])
            q=review.get(idx,{})
            tag=q.get('verdict', 'EXACT_TEXT' if same else 'GENERATION_FAILURE' if r['status']!='COMPLETE' else 'NEEDS_REVIEW')
            orig=Counter(s.signature for s in rep.parse(n['ids'])[0])
            new=Counter(s.signature for s in rep.parse(r['ids'])[0])
            target=norm(case['target_text'])
            comp=r['status']=='COMPLETE'
            guided=[f for f in r['trace'] if f.get('guided')]
            first=guided[0] if guided else None
            first_attention=[x for x in (first['attention'] if first else []) if x['biased']]
            verification=parities.get(i,{})
            native_mask={r['position']:r for r in verification.get('pre_native_target',[])}
            aligned=first is not None and first['step']==case['frame'] and native_mask
            initial_native_write=dict(verification.get('native_write',[]))
            first_changes=[q for q in first['old_candidates'] if q['position'] in native_mask
                           and q['top1']!=native_mask[q['position']]['top1']] if aligned else []
            changes_written=sum(q['actual_write']==q['top1'] for q in first_changes)
            mods=[x for f in r['trace'] for x in f.get('sequence_edits',[])]
            row.update(text_sha256=h,body_tokens=len(r['ids']),same_text=same,target_text=r['target_text'],
                       target_initial_text=case['target_text'],r1=lex['R1'],r2=lex['R2'],r3=lex['R3'],r3_pairs=lex['R3_pairs'],
                       native_target_mentions=orig[target],after_target_lexical_mentions=new[target],
                       other_r3_extra=sum(max(0,max(0,v-1)-max(0,orig[k]-1)) for k,v in new.items() if k!=target),
                       target_ids_changed=sum(a!=b for a,b in zip(r['target_ids'],case['original_ids'],strict=True)),
                       budget_eligible=comp and r['logical_total_nfe']<=n['nfe'],
                       complete_r3_reduction=comp and lex['R3_pairs']<l0['R3_pairs'],
                       total_nfe=r['logical_total_nfe'],extra_nfe=r['logical_total_nfe']-n['nfe'],
                       physical_nfe=r['physical_generation_nfe'],state_reused_steps=r['native_equal_state_nfe'],
                       guided_steps=len(guided),visible_mask=r['mask_count'],sequence_ban_steps=sum(bool(f.get('sequence_edits')) for f in r['trace']),
                       alternative_writes=sum(x['new_top']==dict(f['writes']).get(x['position']) for f in r['trace'] for x in f.get('sequence_edits',[])),
                       first_visual_mass_delta=average(x['visual_after']-x['visual_before'] for x in first_attention),
                       first_ref_mass_delta=average(x['reference_after']-x['reference_before'] for x in first_attention),
                       first_control_mass_delta=average(x['control_after']-x['control_before'] for x in first_attention),
                       same_state_first_top1_flips=len(first_changes) if aligned else None,
                       same_state_first_flips_written=changes_written if aligned else None,
                       same_state_first_plan_changed=dict(first['writes'])!=initial_native_write if aligned else None,
                       latency=r['latency_s'],peak_reserved_mib=r['peak_reserved_mib'],
                       verdict=tag,target_semantic_before=q.get('semantic_target_before'),
                       target_semantic_after=q.get('semantic_target_after'),
                       audited_repeat_total_before=q.get('repeat_absolute_before'),
                       audited_repeat_total_after=q.get('repeat_absolute_after'),
                       protected_correct_facts=q.get('correct_facts_preserved'),novel_correct_facts=q.get('new_correct_facts'),
                       new_hallucination=q.get('hallucination'),language_integrity=q.get('language'),review_note=q.get('note'))
            for f in guided:
                for d in f['attention'] or []:
                    regional.append(dict(image_id=i,arm=arm,step=f['step'],**d))
            if comp and not same:
                d=index.setdefault(idx,dict(image_id=i,text_sha256=h,arms=[],native_text=n['text'],revised_text=text,
                      target_original=case['target_text'],target_after=r['target_text'],status=tag,note=q.get('note')))
                d['arms'].append(arm)
        out.append(row)
    if out:
        rep.tables(H/'per_branch.csv',out)
        by=defaultdict(list)
        for r in out:by[r['arm']].append(r)
        rep.tables(H/'b_c_summary.csv',[dict(arm=arm,images=len({x['image_id'] for x in r}),
            complete=sum(x['status']=='COMPLETE' for x in r),
            native_budget_complete=sum(bool(x.get('budget_eligible')) for x in r),
            lexical_r3_gain=sum(bool(x.get('complete_r3_reduction')) for x in r),
            quality_gain=sum(x.get('verdict')=='QUALITY_PRESERVING' for x in r),
            pending=sum(x.get('verdict')=='NEEDS_REVIEW' for x in r),
            physical_nfe=sum(x.get('physical_nfe',0) for x in r),
            any_guided=sum(bool(x.get('guided_steps')) for x in r),
            same_state_images_with_flip=sum(bool(x.get('same_state_first_top1_flips')) for x in r),
            same_state_flips_written=sum(x.get('same_state_first_flips_written') or 0 for x in r),
            same_state_images_plan_changed=sum(bool(x.get('same_state_first_plan_changed')) for x in r),
            mean_extra_nfe=average(x.get('extra_nfe') for x in r),
            mean_visual_mass_delta=average(x.get('first_visual_mass_delta') for x in r),
            mean_ref_mass_delta=average(x.get('first_ref_mass_delta') for x in r),
            mean_control_mass_delta=average(x.get('first_control_mass_delta') for x in r)) for arm,r in sorted(by.items())])
    if regional:rep.tables(H/'b_c_attention_rows.csv',regional)
    if index:rep.tables(H/'review_queue.csv',list(index.values()))
    doc=['<!doctype html><html lang="zh"><meta charset="utf-8"><title>EXP29 图文审核</title>',
         '<style>body{font:16px system-ui;margin:2rem auto;max-width:76rem;padding:1rem}img{max-width:320px}article{display:grid;grid-template-columns:1fr 1fr;gap:1rem}pre{white-space:pre-wrap}details{padding:1rem;border-top:1px solid #ddd}</style>',
         '<h1>EXP29 图文审核</h1><p>每张图的相同完整输出合并呈现。模型原文在左，干预后全文在右。</p>']
    for x in index.values():
        i=x['image_id'];url=f'../EXP24/EXP-B-Frozen-COCO500/images/COCO_val2014_{i:012d}.jpg'
        doc.append(f'<details><summary>{i} · {escape(str(x["arms"]))} · {escape(x["status"])}</summary>'
                   f'<img src="{url}" alt="{i}"><p>{escape(x["target_original"])} → {escape(x["target_after"])}</p>'
                   f'<article><pre>{escape(x["native_text"])}</pre><pre>{escape(x["revised_text"])}</pre></article>'
                   f'<p>{escape(x["note"] or "")}</p></details>')
    (H/'quality_review.html').write_text('\n'.join(doc+['</html>']))
    return out,list(index.values())

if __name__=='__main__':
    raw_data=raw()
    source=json.loads((H/'panel.json').read_text())
    a=attention_a(raw_data)
    rows,new=per_branch(raw_data,source)
    validation=[d for d in raw_data if d['kind'] in ('ZERO_PARITY','INVALID_PARITY','INVALID_A','INVALID_BRANCH','INVALID_C_HISTORY')]
    if validation:rep.tables(H/'validation.csv',[{k:v for k,v in d.items() if k not in ('attention','pre_native_target')} for d in validation])
    cost=dict(A=sum(d.get('physical_nfe',0) for d in raw_data if d['kind'] in ('A_COST','A_SHARED_STATE')),
              parity=sum(d.get('physical_nfe',0) for d in raw_data if d['kind']=='ZERO_PARITY'),
              coverage=sum(d.get('physical_nfe',0) for d in raw_data if d['kind']=='C_HISTORY'),
              generation=sum(r.get('physical_nfe',0) for r in rows))
    (H/'cost.json').write_text(json.dumps(cost,indent=2)+'\n')
    print(dict(records=len(raw_data),a_rows=len(a),branches=len(rows),distinct_changed=len(new),
               quality_done=sum(x['status']!='NEEDS_REVIEW' for x in new),cost=cost))
