"""Read intervention logs and distinguish edited distributions from actual writes."""
from collections import Counter, defaultdict
import csv,json,math
from pathlib import Path
from statistics import mean
import sys
H=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(H/'EXP25-B'))
from replay import tables
O=H/'EXP25-E'

def rows(p):
    with p.open() as f:return [json.loads(x) for x in f if x.strip()]
def csvrows(p):
    with p.open() as f:return list(csv.DictReader(f))
quality={(r['image_id'],r['arm'],r['hold']):r for r in csvrows(H/'EXP13-A3/fact_review.csv')}
p4quality={r['key']:r for r in csvrows(H/'EXP14-P4/quality_review.csv')}
positions=[]; trajectories=[]; p4=[]
for study,subdirs in [('EXP13-A2',('dev_attempt1','test_attempt1','smoke_attempt2')),
                      ('EXP13-A3',('dev_gpu0_attempt1','dev_gpu1_attempt1','smoke_attempt1'))]:
    seen=set()
    for dirname in subdirs:
        src=H/study/'gpu_evidence'/dirname/'results.jsonl'
        for r in rows(src):
            if r['arm'] not in ('B','C','D','E') or not r.get('trace'):continue
            if study=='EXP13-A2' and r['arm']!='D':continue
            key=(r['image_id'],r['arm'],r['hold'])
            if key in seen:continue
            seen.add(key)
            trace=r['trace']
            edits=defaultdict(list)
            for f in trace:
                for x in f['modifications']:
                    edits[x['position']].append((f,x))
            for j,treat in edits.items():
                fs={f['t']:x for f,x in treat}
                f,x=treat[0]
                last=treat[-1][0]['t']
                def info(f):
                    return next((x for x in f['target_predictions'] if x['position']==j),None)
                old=info(f)['old_id']
                post=[(f0,info(f0)) for f0 in trace if f0['t']>last and info(f0) is not None]
                recovered=next(((y['t'],v['old_p'],v['old_rank']) for y,v in post if v['top1']==old),None)
                writes=[(w['t'],dict(w['writes'])[j]) for w in trace if j in dict(w['writes'])]
                assert len(writes)<=1
                first_commit=writes[0] if writes else (None,None)
                changed=False;edited_commit=False
                for f1,x1 in treat:
                    pre=info(f1)
                    native=x1.get('native_top1',x1.get('original_top1'))
                    edited_id=x1.get('old_id',x1.get('original_top1'))
                    posttop=x1['edited_top1']
                    changed|=posttop!=native
                    edited_commit|=posttop!=native and dict(f1['writes']).get(j)==posttop
                    ep=x1.get('old_post_p')
                    if ep is None:ep=math.exp(x1['old_post_logp'])
                    if edited_id!=old:
                        before=math.exp(x1['old_native_logp'])
                        normalizer=1-before+before*math.exp(x1['logit_delta'])
                        treated_after=ep
                        ep=pre['old_p']/normalizer
                        bound=pre['old_rank']-int(before>pre['old_p'] and treated_after<ep)
                        rank_range=str(bound) if treated_after!=ep else '>='+str(bound)
                    elif 'edited_top5_ids' in x1:
                        rank=x1['edited_top5_ids'].index(old)+1 if old in x1['edited_top5_ids'] else None
                        rank_range=str(rank) if rank else '>5'
                    else:
                        known=x1['raw_after']
                        k=x1['logits_ids'].index(old)
                        bound=1+sum(v>known[k] for v in known)
                        exact=x1['raw_after'][k]>=min(x1['raw_before'])
                        rank_range=str(bound) if exact else f'>={bound}'
                    trajectories.append(dict(study=study,arm=r['arm'],hold=r['hold'],image_id=r['image_id'],
                        position=j,forward=f1['t'],phase='SUPPRESSED',old_id=old,edited_id=edited_id,old_p_native=pre['old_p'],
                        old_rank_native=pre['old_rank'],old_p_after=ep,old_rank_after=rank_range,
                        top1_native=native,top1_after=posttop,actual_write=dict(f1['writes']).get(j),
                        source=str(src.relative_to(H))))
                for f0,v in post:
                    trajectories.append(dict(study=study,arm=r['arm'],hold=r['hold'],image_id=r['image_id'],
                        position=j,forward=f0['t'],phase='RELEASED',old_id=old,old_p_native=v['old_p'],
                        old_rank_native=v['old_rank'],top1_native=v['top1'],actual_write=dict(f0['writes']).get(j),
                        source=str(src.relative_to(H))))
                q=quality.get(tuple(map(str,key)),{}) if study=='EXP13-A3' else {}
                positions.append(dict(study=study,arm=r['arm'],hold=r['hold'],image_id=r['image_id'],
                    position=j,first_treated=f['t'],last_treated=last,modified_rounds=len(treat),
                    any_top1_flip=changed,alternative_committed_in_treatment=edited_commit,
                    post_release_observable=bool(post),first_top1_recovery_after_release=recovered[0] if recovered else None,
                    recovery_delay=recovered[0]-last if recovered else None,recovered_p=recovered[1] if recovered else None,
                    actual_commit_step=first_commit[0],actual_commit_id=first_commit[1],original_id=old,
                    restored_original_at_same_site=first_commit[1]==old,final_exact_ids=r['exact_full_ids'],
                    semantic_status=q.get('semantic_status','EXACT_RECOVERY' if r['exact_full_ids'] else 'MISSING_REVIEW'),
                    target_scope='NORMAL_CONTROL' if study=='EXP13-A3' and r['arm']=='B' else 'TARGET'))
for variant in ('single','joint'):
    for r in rows(H/f'EXP14-P4/evidence/{variant}.jsonl'):
        if r.get('arm') not in ('B','C','D','E','F'):continue
        condition=r['variant']
        for x in r.get('samples',[]):
            if not x['non_native']:continue
            hits=[(t['frame'],dict(t['writes'])[x['position']]) for t in r.get('continuation',[]) if x['position'] in dict(t['writes'])]
            key=f"{r['image_id']}:{r['arm']}:{condition}:{r['seed']}"
            q=p4quality.get(key,{})
            p4.append(dict(image_id=r['image_id'],arm=r['arm'],variant=condition,seed=r['seed'],position=x['position'],
                old_id=x['original_id'],old_p=dict(x['topk']).get(x['original_id']),sampled=x['sample'],sample_p=x['p'],
                actual_write=x['written'],later_write=hits[0][1] if hits else None,later_write_step=hits[0][0] if hits else None,
                end_id=r['ids'][x['position']] if x['position']<len(r['ids']) else None,semantic_verdict=q.get('verdict','MISSING_REVIEW'),
                exact_native=r.get('exact_native'),protocol='SAMPLING_COMMIT_DECOUPLING'))
summary=[]
for z in sorted({(r['study'],r['arm'],r['target_scope']) for r in positions}):
    subset=[r for r in positions if (r['study'],r['arm'],r['target_scope'])==z]
    summary.append(dict(study=z[0],arm=z[1],scope=z[2],images=len({r['image_id'] for r in subset}),position_branches=len(subset),
        top1_never_changed=sum(not r['any_top1_flip'] for r in subset),top1_changed=sum(r['any_top1_flip'] for r in subset),
        changed_and_written=sum(r['alternative_committed_in_treatment'] for r in subset),
        release_observable=sum(r['post_release_observable'] for r in subset),
        released_then_top1_recovered=sum(r['recovery_delay'] is not None for r in subset),
        changed_then_release_recovered=sum(r['any_top1_flip'] and r['recovery_delay'] is not None for r in subset),
        actual_old_commit=sum(r['restored_original_at_same_site'] for r in subset)))
for z in sorted({(r['arm'],r['variant']) for r in p4}):
    subset=[r for r in p4 if (r['arm'],r['variant'])==z]
    summary.append(dict(study='EXP14-P4',arm=z[0],scope=z[1],images=len({r['image_id'] for r in subset}),
        position_branches=len(subset),changed_and_written=sum(r['actual_write'] for r in subset)))
tables(O/'position_recovery.csv',positions)
tables(O/'step_evidence.csv',trajectories)
tables(O/'p4_candidate_commit.csv',p4)
tables(O/'summary.csv',summary)
print('COMPLETE',len(positions),len(trajectories),len(p4))
