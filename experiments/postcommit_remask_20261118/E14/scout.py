"""Audit original trajectories and freeze the first replayable precommit events."""
from collections import Counter
from csv import DictWriter
from pathlib import Path
import hashlib,json,sys

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE/'E12'))
from read_traces import TK,EOS,MASK,SPECIAL,e1,read,dec,sha,ids_sha
from events import WORD,FUNCTION,local,risk,groups,content
assert WORD.pattern==e1.WORD and FUNCTION==e1.FUNCTION

SOURCES={'E8':'e8_manifest.json','E9':'e9_manifest.json','E9-R':'e9r_manifest.json','E10':'e10_manifest.json',
         'E11':'e11_manifest.json','E12':'e12_manifest.json','E13':'e13_manifest.json'}


def write(name,obj,freeze=False):
    p=HERE/name
    text=json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+'\n'
    if freeze and p.exists():assert p.read_text()==text
    else:p.write_text(text)


def csv_out(name,rows,cols=('status',)):
    with (HERE/name).open('w',newline='') as s:
        fields=list(dict.fromkeys(k for r in rows for k in r)) or list(cols)
        w=DictWriter(s,fields);w.writeheader()
        for r in rows:
            w.writerow({k:json.dumps(v,ensure_ascii=False,allow_nan=False) if isinstance(v,(dict,list,tuple)) else v for k,v in r.items()})


def quotas(n,r):
    q,mod=divmod(n,r)
    return [q+int(i<mod) for i in range(r)]


def display(x,ps):
    return dec([x[i] for i in ps])


def quota_check(f,r,nfe,old_quota):
    pre=f['before'];F=f['forward'];Q=len(f['positions'])
    K=r['k'];pending=r['pending']
    n=pre.count(MASK)
    q=quotas(n+K-Q,nfe-F) if nfe>F else []
    can=nfe>F and pre[-1]==EOS and n-len(pending)>=Q and (not q or min(q)>0) and sum(q)==n+K-Q
    return dict(case='',trigger_forward=F,native_logical_nfe=nfe,k=K,eligible_before_veto=n,eligible_after_veto=n-len(pending),
                ordinary_trigger_quota=Q,baseline_quota=old_quota,
                remask_quota=[Q]+q if nfe>F else [],total_native_slots=n,
                expected_remask_slots=n+K,feasible=can)


def source_forecasts():
    found={}
    for path in sorted((BASE/'E9/remote_evidence').glob('AB*/run/*_A.json')):
        x=read(path)
        fres=x.get('native_replay',{}).get('32')
        if x['audit']['passed'] and fres:
            found[x['audit']['case']]=fres
    return found


def complete_trace(a):
    previous=[MASK]*256
    assert len(a['trace'])==a['actual_nfe']==32
    for F,f in enumerate(a['trace'],1):
        assert f['before']==previous and f['forward']==F
        z=previous.copy()
        for j,id in zip(f['positions'],f['proposed'],strict=True):
            assert z[j]==MASK
            z[j]=id
        assert z==f['after']
        previous=z
    assert previous==a['raw_ids'] and previous[-1]==EOS and MASK not in previous


def audit(a,case,forecasts):
    seq=[]; opportunities=[]; alerts=[];qual=[]
    ages={}; completed={}; pair_seen=set()
    for i,f in enumerate(a['trace']):
        F=f['forward']; x=f['before'];aft=f['after']
        commit=set(f['positions'])
        for j in commit:ages[j]=F
        e,p,bad=local(TK,aft,SPECIAL)
        prev=e.keys()-completed.keys()
        for sig in prev:completed[sig]=F
        forecasts_this=forecasts[i] if forecasts else None
        if forecasts_this:
            assert all(forecasts_this[k]==f[k] for k in ('before','after','positions','proposed','forward'))
        all_pred={}
        class_a=[]
        if forecasts_this:
            all_pred=dict(zip(forecasts_this['predicted_positions'],forecasts_this['masked_top1_ids'],strict=True))
            preview=x.copy()
            for j,v in all_pred.items():
                assert x[j]==MASK
                if v not in SPECIAL:preview[j]=v
            virtual,_,_=local(TK,preview,SPECIAL)
            prior,_,_=local(TK,x,SPECIAL)
            for t in sorted(virtual.keys()-prior.keys()):
                if all(x[j]==MASK for j in t[2]+t[3]):
                    class_a.append(dict(kind=t[0],words=t[1],first=t[2],second=t[3],status='A_ALL_MASK_VIRTUAL_ONLY',k=0))
        latent,forecast_bad=risk(TK,x,f['positions'],f['proposed'],SPECIAL)
        for row in latent:
            row.update(case=case,forward=F)
            alerts.append(row)
            q=quota_check(f,row,a['actual_nfe'],[len(r['positions']) for r in a['trace'][i:]])
            if row['k']>0 and q['feasible']:
                qual.append((row,f,q))
        for row in class_a:alerts.append(dict(row,case=case,forward=F))
        # First legal observation of every adjacent content-word pair. Both
        # numerator types and the ordinary denominator share this boundary rule.
        for a0,b0,u,v in sorted(p-pair_seen):
            au,av=max(ages[j] for j in u),max(ages[j] for j in v)
            opportunities.append(dict(case=case,observed_forward=F,first_word=a0,second_word=b0,
                first_positions=u,second_positions=v,pair_class='R1' if a0==b0 else 'ORDINARY',
                first_word_complete_F=au,second_word_complete_F=av,
                same_completion_forward=au==av,all_tokens_parallel=len({ages[j] for j in u+v})==1))
        pair_seen.update(p)
        new=[]
        for sig in sorted(prev):
            kind,ws,u,v=sig
            new.append(dict(kind=kind,words=ws,first=u,second=v,formation_class='C_COMPLETE',
                already_committed=[j for j in u+v if x[j]!=MASK],
                planned_risk=sorted(commit&set(u+v)),
                pending_prior=[j for j in u+v if x[j]==MASK],
                first_component_commit_times=[ages[j] for j in u],second_component_commit_times=[ages[j] for j in v],
                actual_top1_before_commit={j:all_pred.get(j,dict(zip(f['positions'],f['proposed'])).get(j))
                                          for j in u+v if x[j]==MASK}))
        seq.append(dict(case=case,forward=F,state_sha256=ids_sha(x),first_completed_events=new,
              current_completed_R1=sum(k[0]=='R1' for k in e),current_completed_R2=sum(k[0]=='R2' for k in e),
              A_full_prediction_count=len(class_a) if forecasts else None,B_planned_nonzero_k=sum(r['k']>0 for r in latent),
              planned_candidate_events=latent,source='verified_archived_full_top1' if forecasts else 'archived_selected_top1_only',
              before_committed=len(x)-x.count(MASK),planned_positions=f['positions'],planned_ids=f['proposed'],
              planned_confidence=f['commit_confidence'],unaligned_after_runs=bad,unaligned_planned_runs=forecast_bad))
    return seq,opportunities,alerts,qual,local(TK,a['raw_ids'],SPECIAL)[0]


def historical_exposed():
    seen=set()
    for stage,fields in [('E9-R',('states',)),('E10',('original_cases','D')),('E11',('states',)),('E12',('states',)),('E13',('states',))]:
        p=read(BASE/stage/'plan.json')
        for field in fields:
            for s in p[field]:
                if 'image' in s:seen.add(s['image'])
                if 'donor' in s:seen.add(s['donor']['image'])
    return seen


def main():
    hashes={}
    for d,f in SOURCES.items():
        p=BASE/d/f;hashes[d]=sha(p)
        for path,h in read(p).get('deliverable_sha256',{}).items():assert sha(p.parent/path)==h
    e8=read(BASE/'E8/panel.json')
    all_traces=read(BASE/'E9/archived_traces.json')
    source={v['case']:v for v in e8['panel']}
    forecasts=source_forecasts()
    excluded=historical_exposed()
    seq=[];opp=[];alerts=[];pool=[];neg=[]
    for case,ss in sorted(all_traces.items()):
        a=ss['32']; m=source[case]
        assert sha(BASE/a['source_path'])==a['original_artifact_sha256']
        complete_trace(a)
        r,t,e,b,final=audit(a,case,forecasts.get(case))
        seq+=r;opp+=t;alerts+=e
        fresh=m['image'] not in excluded
        first_F=min((row['forward'] for row,_,_ in b),default=None)
        if b:
            # Time then smaller period, then lexical coordinates. No branch
            # outcomes enter either inclusion or tie-breaking.
            choice=min(b,key=lambda g:(g[0]['forward'],len(g[0]['words']),g[0]['forming'],g[0]['ref']))
            pool.append(dict(case=case,image_id=m['image_id'],fresh=fresh,t=choice,))
        if not final:
            neg.append(dict(case=case,image_id=m['image_id'],fresh=fresh,has_trigger=bool(b),
                            native_s32_repeat_events=0,forecast_full=case in forecasts))
        print(case,'fresh',fresh,'first_B',first_F,'events',len(b),'terminal',len(final))
    print('pool',[(x['case'],x['fresh'],x['t'][0]['forward'],x['t'][0]['words'],x['t'][0]['k']) for x in pool])
    print('controls',neg)
    pool.sort(key=lambda x:(not x['fresh'],x['t'][0]['forward'],int(x['image_id'])))
    pos=[x for x in pool if x['fresh']]
    if not pos:
        pos=pool[:1]
    pos=pos[:4]
    neg=sorted((x for x in neg if x['case'] not in {p['case'] for p in pos}),
               key=lambda x:(not x['fresh'],int(x['image_id'])))[:2]
    frozen=[];checks=[]
    for p in pos:
        case=p['case']; meta=source[case];a=all_traces[case]['32']
        r,f,q=p['t'];F=f['forward']
        orig=read(BASE/a['source_path'])
        q['case']=case;checks.append(q)
        assert list(r['remask']) and q['feasible']
        frozen.append(dict(case=case,role='mechanism_positive',fresh=p['fresh'],event=r,state=f['before'],
            state_sha256=ids_sha(f['before']),native=a['raw_ids'],native_suffix=a['trace'][F-1:],
            measurement=q,geometry=orig['geometry'],limit=a['actual_nfe'],archived_artifact_sha256=a['original_artifact_sha256'],
            **{k:meta[k] for k in ('image','image_id','image_sha256','prompt','conv_template','expanded_prompt_tokens')}))
    for p in neg:
        case=p['case'];meta=source[case];a=all_traces[case]['32']
        frozen.append(dict(**p,role='negative_opportunity',native=a['raw_ids'],
                            **{k:meta[k] for k in ('image','image_sha256','prompt','conv_template','expanded_prompt_tokens')}))
    csv_out('e14_local_repetition_timeline.csv',seq)
    csv_out('e14_commitment_opportunities.csv',opp)
    csv_out('e14_quota_validation.csv',checks)
    write('all_risk_events.json',alerts)
    replays=dict(lines=len(seq),archived_full_top1=sorted(forecasts),native_scope=len(source))
    plan=dict(states=frozen,environment=e8['environment'],source_lock=e8['source_lock'],tokenizer_sha256=e8['tokenizer_sha256'],
        seed=e8['seed'],source_manifests=hashes,archive=replays,
        detector='E9/E7 strict run roundtrip with content lexical filtering. One complete copy and at least one planned still-MASK position in a partially filled other copy.',
        selection='Earliest legal condition per image. Prefer fresh diagnostic images and then earliest F, COCO ID. At most four positive and two native no-event controls. Native image states can define development labels.',
        quota_policy='Trigger at post-prediction precommit F. All arms keep the archived F quota. B2/B3 redistribute added masks evenly over F+1..end, earlier remainder first; ordinary/veto use archived quotas.')
    write('plan.json',plan,True)
    write('seal.json',dict(plan_sha256=sha(HERE/'plan.json')),True)
    out=HERE/'e14_early_risk_states.jsonl'
    text=''.join(json.dumps(z,ensure_ascii=False,separators=(',',':'))+'\n' for z in frozen)
    if out.exists():assert out.read_text()==text
    else:out.write_text(text)
    print('FROZEN',[(r['case'],r['role'],r.get('event',{}).get('forward')) for r in frozen])

if __name__=='__main__':
    main()
