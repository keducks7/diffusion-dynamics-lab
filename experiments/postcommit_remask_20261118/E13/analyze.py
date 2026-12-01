"""Verify E13 results from fixed-state traces and retain manual image evidence."""
import base64,json,math,re,sys
from html import escape
from statistics import mean,median
from pathlib import Path

from prepare import HERE,BASE,IMAGES,TK,MASK,EOS,SPECIAL,e1,ids_sha,sha,read,dec,csv_out,write
sys.path.insert(0,str(BASE/'E8'))
from analyze_length import lexical_metrics

E=HERE/'evidence';RUN=E/'run'
VISUAL={
 '022':{'tower','clock','window','windows','roof','tree','trees','sky','brick','stone','arch','arches','light','lights','blue','brown','illuminated'},
 '007':{'street','road','lane','cars','car','bicycle','building','buildings','sidewalk','grass','tree','trees','cloud','clouds','bus','traffic'},
 '059':{'woman','wall','sunglasses','jeans','hair','shirt','hand','shoe','shoes','top','black','white','tan'},
 '066':{'toilet','brush','tile','tiles','floor','seat','wall','white','gray','grey','shoe','shoes','pipe','water'},
}


def peek(path,default=None):
    return read(path) if path.exists() else default


def words(s):
    return tuple(v.casefold() for v in re.findall(e1.WORD,s))


def contexts(state,rows,col):
    result=state.copy()
    for r in rows:result[r['position']]=r[col]
    return result


def word_audit(x,j,v):
    piece=dec([v]);here=piece.strip()
    next_=dec([x[j+1]]) if j+1<len(x) and x[j+1] not in SPECIAL else ''
    if (len(words(piece))!=1 or not piece.startswith((' ','\n')) or not next_.startswith((' ','\n','.',',',':',';','?','!'))
            or TK.encode(piece,add_special_tokens=False).ids!=[v]):
        return 'UNVERIFIED_LOCAL_WORD_BOUNDARIES'
    if words(piece)[0]!=here.casefold():
        return 'TOKEN_CONTAINS_OTHER_CHARACTERS'
    return 'WHOLE_WORD_LOCAL_ROUNDTRIP'


def a_tables(s,raw):
    if raw is None:return [],[],None
    rows=[];alt=[]
    assert [r['position'] for r in raw]==s['B']
    r0=contexts(s['initial'],raw,'real_top1'); r1=contexts(s['initial'],raw,'neutral_top1')
    for r in raw:
        j=r['position']
        assert r['old_id']==s['state'][j] and r['real_top5'][0]==r['real_top1']
        rows.append(dict(case=s['case'],forward=s['forward']+1,**{k:v for k,v in r.items() if k!='candidates'},
                        real_top5_text=[dec([v]) for v in r['real_top5']],neutral_top5_text=[dec([v]) for v in r['neutral_top5']],
                        real_top1_text=dec([r['real_top1']]),neutral_top1_text=dec([r['neutral_top1']])))
        for a in r['candidates']:
            k=a['id'];w=dec([k])
            assert math.isclose(a['logp_real']-a['logp_neutral'],a['delta'],abs_tol=1e-12)
            br,bn=word_audit(r0,j,k),word_audit(r1,j,k)
            alt.append(dict(case=s['case'],forward=s['forward']+1,position=j,**a,text=w,
                boundary_real_context=br,boundary_neutral_context=bn,
                potential_visible_referent=(br=='WHOLE_WORD_LOCAL_ROUNDTRIP' and w.strip().casefold() in VISUAL[s['case'][-3:]]),
                referent_scope='Lexical tag from the original image, without predicate-level verification.'))
    return rows,alt,dict(case=s['case'],positions=len(rows),old_p_real=mean(r['old_p_real'] for r in rows),
                         old_p_neutral=mean(r['old_p_neutral'] for r in rows),flips=sum(r['top1_flip'] for r in rows),
                         median_js=median(r['js'] for r in rows))


def verify_arm(s,r,p):
    x=s['initial'].copy();calls=r['physical_suffix_calls'];shared=r['shared_initial_calls'];used=0
    assert len(r['frames'])==len(s['quota']) and r['logical_nfe']==s['limit']
    for step,f in enumerate(r['frames']):
        assert f['before']==x and f['forward']==s['forward']+step+1
        expected=[j for j in s['B'] if x[j]==MASK]
        assert f['active_target']==expected
        assert len(f['positions'])==len(set(f['positions']))==len(f['ids'])==f['quota']==s['quota'][step]
        choices=f['choices']
        if step<2 and expected:
            used+=1
            assert [v['position'] for v in choices]==expected
        else:
            assert not choices
        pool={v['position']:v for v in choices}
        for j,c in pool.items():
            idx=c['real_top5'].index(c['selected_id']);logs=c['logp_real']
            assert len(logs)==len(c['real_top5'])==5
            assert math.isclose(math.exp(logs[idx]),c['selected_real_probability'],abs_tol=1e-12)
            if r['arm']=='B3':
                prob=[math.exp((v-logs[0])/.7) for v in logs];mass=sum(prob)
                assert all(math.isclose(v/mass,d,abs_tol=1e-12) for v,d in zip(prob,c['sampling_probability'],strict=True))
                assert c['selected_sampling_probability']==c['sampling_probability'][idx]
            else:
                scores=[2*a-b for a,b in zip(logs,c['logp_condition'],strict=True)]
                assert all(math.isclose(s,t,abs_tol=1e-12) for s,t in zip(scores,c['contrast_score'],strict=True))
                assert idx==scores.index(max(scores))
        for j,v,prob in zip(f['positions'],f['ids'],f['commit_real_probability'],strict=True):
            assert x[j]==MASK and v not in SPECIAL
            if j in pool:
                item=pool[j]
                assert v==item['selected_id'] and math.isclose(prob,item['selected_real_probability'],abs_tol=1e-12)
            x[j]=v
        assert x==f['after']
    assert r['final_ids']==x and x[-1]==EOS and x.count(EOS)==1 and MASK not in x
    assert used==r['active_intervention_rounds']
    assert calls['real']+shared['real']==len(s['quota'])
    assert sum((calls[k]+shared[k]) for k in ('neutral','donor'))==(0 if r['arm']=='B3' else used)


def lexical(ids,associate=None):
    text=dec(ids);es=e1.spans(text);m=lexical_metrics(ids[:-1],text)
    tokens=[v.span() for v in re.finditer(e1.WORD,text)]
    cover=lambda kind:sum(any(a<y and x<b for x,y in [r for e in es if e['kind']==kind for r in e['span_chars']])
                           for a,b in tokens)/len(tokens)
    m.update(r1_coverage=cover('R1'),r2_coverage=cover('R2'))
    sigs={tuple(e['words']) for e in es if e['type']=='S'}
    related=set()
    if associate:
        A,B=map(set,associate)
        e1.map_events(es,e1.align(TK,text,ids[:-1],True))
        for e in es:
            if e['type']=='S' and e.get('mapped'):
                first,second=set(e['first_token_overlaps']),set(e['later_token_overlaps'])
                if (first&A and second&B) or (first&B and second&A):related.add(tuple(e['words']))
    return text,m,sigs,related


def outcome(s,arm,ids,notes,native=None):
    ori=native or lexical(s['orig'],(s['A'],s['B']))
    txt,m,sigs,_=lexical(ids)
    digest=ids_sha(ids);b1=s['archive_B1']['final_ids']
    review=notes.get(digest,{})
    grade=review.get('quality_layer')
    if grade in ('D','E'):
        assert review['against_native'] and not review['lost_facts'] and not review['grammar_degraded']
    return dict(case=s['case'],arm=arm,status='ARCHIVED_REUSED' if arm in ('B0','B1') else 'MEASURED',
                final_ids_sha256=digest,text=txt,original_text=ori[0],r1_coverage=m['r1_coverage'],r2_coverage=m['r2_coverage'],
                sentence_pairs=m['sentence_pairs'],native_sentence_pairs=ori[1]['sentence_pairs'],
                old_target_literal_sentence_still_anywhere=bool(ori[3]&sigs) if ori[3] else None,
                new_sentence_signatures=sorted(sigs-ori[2]),
                target_same_word_sequence_as_reference=words(dec([ids[j] for j in s['B']]))==words(dec([ids[j] for j in s['A']])),
                effective_length=len(ids)-1,EOS_position=ids.index(EOS),mask_count=ids.count(MASK),
                target_text=dec([ids[j] for j in s['B']]),target_old_id_restored=sum(ids[j]==s['state'][j] for j in s['B']),
                target_size=len(s['B']),target_changes_vs_B1=sum(ids[j]!=b1[j] for j in s['B']),
                outside_changes_vs_B1=sum(ids[j]!=b1[j] for j in range(len(ids)-1) if j not in s['B']),
                quality_layer=grade or ('NATIVE_REFERENCE' if arm=='B0' else 'PENDING_FACT_REVIEW'),
                **{k:v for k,v in review.items() if k!='quality_layer'})


def cost_arm(s,r):
    c=r['physical_suffix_calls'];shared=r['shared_initial_calls']
    return dict(case=s['case'],arm=r['arm'],seed=r['seed'],account='MEASURED_SUFFIX_WITH_SHARED_INITIAL',
                logical_nfe=s['limit'],actual_real_calls=c['real'],actual_neutral_calls=c['neutral'],actual_donor_calls=c['donor'],
                reused_real_calls=shared['real'],reused_neutral_calls=shared['neutral'],reused_donor_calls=shared['donor'],
                actual_new_suffix_total=sum(c.values()),standalone_full_real_calls=s['limit'],
                standalone_full_extra_calls=r['standalone_full_extra'],
                standalone_full_total=s['limit']+r['standalone_full_extra'],
                intervened_rounds=r['active_intervention_rounds'],suffix_seconds_excluding_shared_first=r['seconds'])


def quality_page(p,results):
    h=['<!doctype html><html lang="zh"><meta charset="utf-8"><title>E13 图文核查</title>',
       '<style>body{font:16px system-ui,sans-serif;max-width:1080px;margin:2rem auto;padding:0 1rem}img{max-height:400px;max-width:100%}p{white-space:pre-wrap}article{border-top:1px solid #aac;padding:.8rem 0}</style>',
       '<h1>E13 原图质量核查</h1><p>由助手定性核查，同图对照原生全文。既有错误和新增错误分列，D/E 允许在保留事实和语言质量的情况下减少冗余。</p>']
    for s in p['states']:
        image=IMAGES/s['image'];assert sha(image)==s['image_sha256']
        b=base64.b64encode(image.read_bytes()).decode()
        h.append(f'<h2>{escape(s["case"])}</h2><img src="data:image/jpeg;base64,{b}" alt="原图">')
        groups={}
        for r in results:
            if r['case']!=s['case']:continue
            label=(r['arm'] if r.get('seed') is None else f"{r['arm']} seed {r['seed']}")
            k=r.get('final_ids_sha256',label)
            groups.setdefault(k,(r,[]))[1].append(label)
        for r,labels in groups.values():
            h.append(f'<article><h3>{escape(", ".join(labels))} · {escape(r["quality_layer"])}</h3><p>{escape(r["text"])}</p>')
            for key,label in [('image_evidence','审阅'),('retained_facts','保留事实'),('lost_facts','丢失事实'),
                              ('new_supported','新增可见事实'),('errors','错误事实'),('unknown','无法核实'),('grammar_examples','句法')]:
                if key in r:
                    value=r[key];text='；'.join(value) if isinstance(value,list) else str(value)
                    h.append(f'<p><strong>{label}</strong>　{escape(text or "—")}</p>')
            h.append('</article>')
    (HERE/'e13_quality_review.html').write_text('\n'.join(h+['</html>']))


def main():
    p=read(HERE/'plan.json')
    assert sha(HERE/'plan.json')==read(HERE/'seal.json')['plan_sha256']
    state=peek(E/'launcher_state.json',{})
    costs=[];all_rows=[];all_c=[];summary=[];traj=[];score=[];validation=[];out=[];sam=[]
    notes=peek(HERE/'quality_notes.json',{})
    for s in p['states']:
        case=s['case']
        v=peek(RUN/f'{case}_validation.json',{'status':'PENDING_GPU'})
        validation.append(dict(case=case,**{k:x for k,x in v.items() if k!='case'}))
        if v['status']=='PASS':
            assert v['conditions_share_attention_masks'] and v['nonvisual_embeddings_exact'] and v['gate']['passed']
            assert v['input_token_sha256']==s['initial_sha256']
            costs.append(dict(case=case,arm='A',account='INITIAL_CONDITION_FORWARD_AND_DIAGNOSTIC_SHARED_WITH_B',
                              actual_real_calls=1,actual_neutral_calls=1,actual_donor_calls=1,actual_new_suffix_total=3,
                              diagnostic_initial_calls=3,vision_preparations=3,vision_seconds=v['vision_time_seconds']))
        a,b,c=a_tables(s,peek(RUN/f'{case}_A.json'))
        all_rows+=a;all_c+=b
        if c is not None:summary.append(c)
        native=lexical(s['orig'],(s['A'],s['B']))
        for arm,ids in [('B0',s['orig']),('B1',s['archive_B1']['final_ids'])]:
            out.append(outcome(s,arm,ids,notes,native))
            costs.append(dict(case=case,arm=arm,account='ARCHIVED_NO_NEW_FORWARD',logical_nfe=s['limit'],
                              actual_real_calls=0,actual_neutral_calls=0,actual_donor_calls=0,
                              actual_new_suffix_total=0,standalone_full_real_calls=s['limit'],standalone_full_total=s['limit']))
        for r in peek(RUN/f'{case}_B.json',[]):
            verify_arm(s,r,p)
            label=r['arm'];seed=r['seed']
            row=dict(outcome(s,label,r['final_ids'],notes,native),seed=seed)
            divergence=next((
                dict(forward=f['forward'],same_input=f['before']==ref['before'],
                     dropped_positions=[i for i in ref['positions'] if i not in f['positions']],
                     added_positions=[i for i in f['positions'] if i not in ref['positions']])
                for f,ref in zip(r['frames'],s['archive_B1']['frames'],strict=True)
                if (f['positions'],f['ids'])!=(ref['positions'],ref['ids'])),None)
            all_choices=[(v,f) for f in r['frames'] for v in f['choices']]
            row.update(first_commit_divergence_vs_B1=divergence,intervened_target_decisions=len(all_choices),
                changed_top1_count=sum(v['top1_changed'] for v,f in all_choices),
                changed_candidate_actually_committed=sum(v['top1_changed'] and v['position'] in f['positions'] for v,f in all_choices))
            if label=='B3':sam.append(row)
            else:out.append(row)
            costs.append(cost_arm(s,r))
            for f in r['frames']:
                info=dict(case=case,arm=label,seed=seed,forward=f['forward'])
                traj.append(dict(info,input_sha256=ids_sha(f['before']),output_sha256=ids_sha(f['after']),quota=f['quota'],
                    commit_positions=f['positions'],committed_ids=f['ids'],commit_real_probability=f['commit_real_probability'],
                    active_target=f['active_target'],real_target_diagnostics=f['real_diagnostics'],using_intervention=bool(f['choices'])))
                for q in f['choices']:
                    score.append(dict(info,**q,selected_text=dec([q['selected_id']]),native_text=dec([q['native_id']]),
                                      committed=q['position'] in f['positions']))
    write('e13_visual_condition_validation.json',dict(launcher=state,states=validation))
    csv_out('e13_visual_candidate_comparison.csv',all_c)
    csv_out('e13_visual_query_metrics.csv',all_rows)
    csv_out('e13_contrastive_logits.csv',score)
    csv_out('e13_guided_remasking_results.csv',out)
    csv_out('e13_sampling_controls.csv',sam)
    csv_out('e13_ablation_results.csv',p['ablations'])
    csv_out('e13_prediction_trajectories.csv',traj)
    csv_out('e13_cost_report.csv',costs)
    quality_page(p,out+sam)
    actual=peek(RUN/'complete.json')
    if actual:
        assert sum(r['actual_new_suffix_total'] for r in costs)==actual['actual_calls']
    write('audit.json',dict(first_summary=summary,results=out,sampling=sam,
                           trajectory_frames=len(traj),logged_selections=len(score),actual=actual))

if __name__=='__main__':
    main()
