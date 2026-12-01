"""Audit all same-budget branches and native controls."""
import base64
from html import escape
import math
from pathlib import Path
import re,sys

from scout import HERE,BASE,TK,MASK,EOS,SPECIAL,e1,ids_sha,sha,read,dec,local,write,csv_out
from events import content
sys.path.insert(0,str(BASE/'E8'))
from analyze_length import lexical_metrics

E=HERE/'evidence';RUN=E/'run'


def peek(file,default=None):
    return read(file) if file.exists() else default


def lexical(ids):
    text=dec(ids)
    m=lexical_metrics(ids[:-1],text)
    ws=[w.span() for w in re.finditer(e1.WORD,text)]
    events=e1.spans(text)
    for kind in ('R1','R2'):
        prior=[p for v in events if v['kind']==kind for p in v['span_chars']]
        m[kind+'_coverage']=sum(any(a<hi and b>lo for lo,hi in prior) for a,b in ws)/len(ws) if ws else None
    return text,m


def events(ids):
    return set(local(TK,ids,SPECIAL)[0])


def intervals(values):
    result=[]
    for n in values:
        if not result or n!=result[-1][1]+1:result.append([n,n])
        else:result[-1][1]=n
    return result


def target_key(s):
    event=s['event']
    return (event['kind'],tuple(event['words']),tuple(event['first']),tuple(event['second']))


def target_observation(s,x):
    tag=target_key(s)
    scoped=tag[2]+tag[3]
    found,_,bad=local(TK,x,SPECIAL)
    unparseable=any(lo<=j<hi for lo,hi in bad for j in scoped)
    return None if unparseable else tag in found


def evaluate(s,r,native,notes):
    event=s['event'];tag=target_key(s)
    target=set(event['first']+event['second'])
    x=r['final_ids']
    text,m=lexical(x)
    source_text,sm=lexical(native)
    es=events(x);base=events(native)
    hit=[];formation=[]
    for f in r['frames']:
        inside=events(f['after'])
        k=f['forward']
        status=target_observation(s,f['after'])
        if status:hit.append(k)
        formation.append(dict(forward=k,exact_target=status,all_local_events=len(inside),
                              current_masks=f['after'].count(MASK)))
    digest=ids_sha(x)
    q=notes.get(digest,{})
    grade=q.get('quality_layer')
    if grade in ('D','E'):
        assert q['against_native'] and not q['lost_facts'] and not q['grammar_degraded']
    incoming=[e for e in es-base if e[:2]==tag[:2] and e!=tag]
    return dict(text=text,native_text=source_text,output_sha256=digest,
          first_target_F=min(hit,default=None),target_presence_steps=len(hit),target_presence_intervals=intervals(hit),
          target_mapping_unknown_steps=sum(r['exact_target'] is None for r in formation),
          original_target_still_present=target_observation(s,x),added_events_outside_exact_target=len(es-base-{tag}),
          added_same_signature_other_positions=sorted(incoming),same_signature_off_target_total=sum(e[:2]==tag[:2] and e!=tag for e in es),
          target_token_changes=sum(x[j]!=native[j] for j in target),outside_target_token_changes=sum(x[j]!=native[j] for j in range(len(x)-1) if j not in target),
          content_R1_coverage=m['R1_coverage'],content_R2_coverage=m['R2_coverage'],
          native_content_R1_coverage=sm['R1_coverage'],native_content_R2_coverage=sm['R2_coverage'],
          formal_R3_pairs=m['sentence_pairs'],native_R3_pairs=sm['sentence_pairs'],
          filtered_local_R1=sum(e[0]=='R1' for e in es),filtered_local_R2=sum(e[0]=='R2' for e in es),
          final_EOS=x.index(EOS),effective_length=len(x)-1,residual_mask=x.count(MASK),quality_layer=grade or ('NATIVE_REFERENCE' if r['arm']=='B0' else 'PENDING_REVIEW'),
          target_formation=formation,**{k:v for k,v in q.items() if k!='quality_layer'})


def verify(s,r):
    q=s['measurement']
    x=s['state'].copy()
    t=s['event']
    revoked=t['remask'] if r['arm'] in ('B2','B3') else []
    veto=t['pending'] if r['arm'] in ('B1','B3') else []
    expected=q['remask_quota'] if revoked else q['baseline_quota']
    f0=s['native_suffix'][0]
    planned=dict(zip(f0['positions'],f0['proposed'],strict=True))
    target=sorted(set(t['first']+t['second']))
    for i,f in enumerate(r['frames']):
        assert f['before']==x and ids_sha(x)==f['archive_score_condition_sha256']
        assert f['forward']==t['forward']+i and f['quota']==expected[i]
        assert f['veto']==(veto if i==0 else [])
        assert len(f['positions'])==len(set(f['positions']))==len(f['ids'])==f['quota']
        assert not set(f['positions'])&set(f['veto'])
        assert f['native_slot_count']==q['baseline_quota'][i]
        assert f['extra_natural_write_count']==f['quota']-f['native_slot_count']==len(f['extra_natural_writes'])
        assert all([j,v] in list(map(list,zip(f['positions'],f['ids'],strict=True))) for j,v in f['extra_natural_writes'])
        assert [d['position'] for d in f['target_predictions']]==target
        for d in f['target_predictions']:
            j=d['position']
            assert d['original_id']==(s['state'][j] if s['state'][j]!=MASK else planned[j])
            if x[j]==MASK:
                assert d['status']=='MASK_PREDICTED' and 0<=d['old_id_probability']<=d['top1_probability']+1e-12<=1+1e-12
                if d['original_id']==d['top1']:
                    assert math.isclose(d['old_id_probability'],d['top1_probability'],abs_tol=1e-12)
            else:
                assert d['status']=='ALREADY_COMMITTED' and d['old_id_probability'] is None and d['before_id']==x[j]
        for j,id in zip(f['positions'],f['ids'],strict=True):
            assert x[j]==MASK and id not in SPECIAL
            x[j]=id
        assert x==f['after_natural_commit']
        assert [j for j,id in f['revoked']]==(revoked if i==0 else [])
        for j,id in f['revoked']:
            assert x[j]==id and id==s['state'][j] and j not in f['positions']
            x[j]=MASK
        assert x==f['after'] and x.count(MASK)==sum(expected[i+1:])
    if r['status']=='MEASURED':
        assert len(r['frames'])==len(expected) and x==r['final_ids'] and x[-1]==EOS and x.count(EOS)==1 and MASK not in x
        assert r['native_logic_nfe']==s['limit'] and sum(expected)==r['natural_commits'] and r['remask_count']==len(revoked)
        assert r['extra_natural_writes']==sum(f['extra_natural_write_count'] for f in r['frames'])==len(revoked)
        if r['arm']=='B0':
            assert x==s['native']
            for f, archived in zip(r['frames'],s['native_suffix'],strict=True):
                assert (f['forward'],f['before'],f['positions'],f['ids'],f['after'])==(
                    archived['forward'],archived['before'],archived['positions'],archived['proposed'],archived['after'])


def gallery(p,out):
    h=['<!doctype html><html lang="zh"><meta charset="utf-8"><title>E14 图文质量核查</title>',
       '<style>body{font:16px system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem}img{max-height:370px;max-width:100%}p{white-space:pre-wrap}article{border-top:1px solid #aad;padding:.8rem 0}</style>',
       '<h1>E14 原图质量核查</h1><p>质量判断由助手对照同一真图和原生全文。目标局部重复与全文问题分开。</p>']
    for s in p['states']:
        pic=BASE/'sources/images/images'/s['image']
        assert sha(pic)==s['image_sha256']
        h.append(f'<h2>{escape(s["case"])} · {escape(s["role"])}</h2><img alt="原图" src="data:image/jpeg;base64,{base64.b64encode(pic.read_bytes()).decode()}">')
        h.append(f'<h3>原生归档</h3><p>{escape(dec(s["native"]))}</p>')
        for r in out:
            if r['case']!=s['case'] or r['arm']=='B0':continue
            h.append(f'<article><h3>{escape(r["arm"])} · {escape(r.get("quality_layer",r["status"]))}</h3>')
            h.append(f'<p>{escape(r.get("text","该分支无新输出。"))}</p>')
            for key,label in [('evidence','事实核查'),('retained_facts','保留事实'),('lost_facts','丢失事实'),
                              ('new_supported','可核实新事实'),('error_or_unverified','错误或未核实'),('grammar_examples','句法')]:
                if key in r:
                    v=r[key];text='；'.join(v) if isinstance(v,list) else v
                    h.append(f'<p><strong>{label}</strong>　{escape(text or "—")}</p>')
            h.append('</article>')
    (HERE/'e14_quality_review.html').write_text('\n'.join(h+['</html>']))


def main():
    p=read(HERE/'plan.json')
    assert sha(HERE/'plan.json')==read(HERE/'seal.json')['plan_sha256']
    launch=peek(E/'launcher_state.json',{})
    unavailable={'complete':'NOT_RUN_GATE','running':'PENDING_GPU','failed_preserved':'NOT_RUN_SERVICE_FAILURE'}.get(
        launch.get('stage'),'NOT_RUN_WAITING_GPU')
    notes=peek(HERE/'quality_notes.json',{})
    results=[];checks=[];timeline=[];target_rows=[]
    for s in p['states']:
        case=s['case']
        if s['role']!='mechanism_positive':
            text=dec(s['native'])
            independent=[e for e in e1.spans(text) if e['kind'] in ('R1','R2') and any(content(w) for w in e['words'])]
            checked='ARCHIVED_NO_TRIGGER_TEXT_POSITIVE' if independent else 'ARCHIVED_NEGATIVE_NO_TRIGGER'
            results.append(dict(case=case,arm='B0',status=checked,native_logic_nfe=32,
                                text_level_terminal_events=[dict(kind=e['kind'],words=e['words']) for e in independent],
                                quality_layer='NATIVE_REFERENCE',actual_calls=0))
            continue
        test=peek(RUN/f'{case}_validation.json',dict(status=unavailable))
        checks.append(dict(s['measurement'],gpu_gate=test['status'],planned_no_extra_nfe=True,
                           gpu_first_plan_exact=test.get('native_first_plan_exact'),
                           native_suffix_exact=test.get('native_suffix_exact'),
                           first_confidence_max_abs_delta=test.get('confidence_max_delta')))
        if test['status']=='PASS':
            assert test['state_sha256']==s['state_sha256'] and test['native_first_plan_exact'] and test['legal_online_trigger_reproduced']
            assert test['geometry']['prompt_embedding_sha256']==s['geometry']['prompt_embedding_sha256']
        measured={r['arm']:r for r in peek(RUN/f'{case}_arms.json',[])}
        if measured.get('B0',{}).get('status')=='MEASURED':
            assert test['native_suffix_exact']
        for arm in ('B0','B1','B2','B3'):
            r=measured.get(arm)
            row=dict(case=case,arm=arm,status=r['status'] if r else test['status'] if test['status']!='PASS' else unavailable)
            if r:
                verify(s,r)
                for f in r['frames']:
                    projected=f['before'].copy()
                    for d in f['target_predictions']:
                        if d['status']=='MASK_PREDICTED':
                            projected[d['position']]=d['top1']
                    timeline.append(dict(case=case,arm=arm,forward=f['forward'],quota=f['quota'],revoked=f['revoked'],
                        veto=f['veto'],positions=f['positions'],ids=f['ids'],subsequent_masks=f['after'].count(MASK),
                        quota_as_native=f['native_slot_count'],extra_natural_write_count=f['extra_natural_write_count'],
                        extra_natural_writes=f['extra_natural_writes'],target_predictions=f['target_predictions'],
                        target_already_present_before=target_observation(s,f['before']),
                        target_in_local_top1_preview=target_observation(s,projected),
                        target_after_natural_writes=target_observation(s,f['after_natural_commit']),
                        target_after_intervention=target_observation(s,f['after']),after_sha256=ids_sha(f['after'])))
                    commits=dict(zip(f['positions'],f['ids'],strict=True))
                    revoked=dict(f['revoked'])
                    for d in f['target_predictions']:
                        j=d['position']
                        target_rows.append(dict(case=case,arm=arm,forward=f['forward'],**d,
                            actual_written_id=commits.get(j),revoked_id=revoked.get(j),after_id=f['after'][j]))
                if r['status']=='MEASURED':
                    row.update(native_logic_nfe=r['native_logic_nfe'],trigger_count=r['trigger_count'],remask_count=r['remask_count'],
                               natural_commits=r['natural_commits'],extra_natural_writes=r['extra_natural_writes'],
                               actual_calls=len(r['frames'])-(arm!='B0'),
                               suffix_seconds_excluding_shared_first=r['measured_seconds_excluding_shared_initial'],
                               **evaluate(s,r,s['native'],notes))
            results.append(row)
    gpu=peek(RUN/'complete.json')
    if gpu and all(r['status']=='MEASURED' or r['status'].startswith('ARCHIVED_') for r in results):
        assert sum(r.get('actual_calls',0) for r in results)==gpu['actual_forward']
    csv_out('e14_quota_validation.csv',checks)
    csv_out('e14_preventive_remasking_results.csv',results)
    csv_out('e14_branch_commit_trace.csv',timeline,cols=('case','arm','forward','positions','ids'))
    csv_out('e14_target_prediction_trace.csv',target_rows,cols=('case','arm','forward','position','status','old_id_probability','actual_written_id'))
    write('audit.json',dict(launcher=launch,gpu=gpu,results=results,branch_frames=len(timeline)))
    gallery(p,results)
if __name__=='__main__':
    main()
