"""Audit the archived frozen states and preregister all masks before inference."""
import json
import math
from pathlib import Path
import random
import re
import sys

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
E40=BASE/'E4-0'
sys.path[:0]=[str(E40),str(BASE/'e3'),str(BASE)]
from audit_trajectory import csv_write, committed_runs, read, sha, write
from e1 import MASK, EOS, TOKENIZER, WORD, FUNCTION
from summarize import checked_results
from tokenizers import Tokenizer

SEED=20261120
PAIRS={'Vanilla_S32_022':[(84,118),(87,121)],'Vanilla_S32_007':[(14,36),(15,37)]}
ROLES={
    'verb': 'captures topped adorned illuminated adding enhancing located situated',
    'noun': 'image night scene tower structure roof clock face feature sky minute grandeur texts appeal trees background street side light',
    'adjective': 'tall rectangular pointed prominent dark circular visible visual',
    'direction': 'left right',
    'adverb': 'lastly',
}
ROLE={w:k for k,words in ROLES.items() for w in words.split()}
SOURCE_GROUPS={
 'e1': ('run_manifest.json','e1_audit.json','e1_cases.jsonl','e1.py','e1_taxonomy.csv'),
 'e2a': ('e2a/e2a_manifest.json','e2a/e2a_results.jsonl','e2a/worker.py','e2a/prepare.py'),
 'e2b': ('e2b/e2b_manifest.json','e2b/e2b_trajectories.jsonl','e2b/worker.py','e2b/judgment.py'),
 'e3': ('e3/e3_manifest.json','e3/e3_intervention_trajectories.jsonl','e3/worker.py','e3/audit_trajectory.py'),
 'e40': ('E4-0/e4_manifest.json','E4-0/e4_interventions.jsonl','E4-0/worker.py','E4-0/e4_duplicate_clusters.json'),
}
# Probabilities are on an absolute 0–1 scale, and these are decision thresholds for
# a two-case diagnostic. They are not significance thresholds or estimated effects.
RULE=dict(
 substantial_pair=dict(min_drop_vs_matched=.10,min_log_ratio=math.log(1.25),
                       min_drop_vs_target_only=.05,require_matched_balance=True),
 top1_flip=dict(require_old_top1_target_only_and_matched=True,
                 require_copy_top1_changed=True,require_matched_balance=True),
 replicated_specificity=dict(min_targets=2,min_cases=2,
                             min_drop_vs_matched=.05,min_drop_vs_local=.05,
                             require_matched_balance=True),
 matched_balance=dict(content_class_equal=True,max_commit_confidence_difference=.25,
                      max_relative_distance_difference=.65,max_radius2_original_mask_difference=2),
 k4=dict(require_case_cross_k2_only_target_elimination=True,
         explanation='Run K4 on a case only if its Cross K2 removes the target, both within-copy and matched-random K2 controls retain it, and Cross has valid completion.'),
 selection_seed=SEED,
)


def file_hash(path):
    return sha(path.read_bytes())


def verify_archived_source(path, expected):
    actual = file_hash(path)
    if actual == expected:
        return
    rel = str(path.relative_to(BASE))
    published = read(BASE/'publication_source_map.json').get(rel, {})
    assert published.get('archived_sha256') == expected, path
    assert published.get('publication_sha256') == actual, path


def verify_sources():
    manifests=[read(BASE/x[0]) for x in SOURCE_GROUPS.values()]
    e1,a,b,e3,e4=manifests
    assert file_hash(BASE/'e1_cases.jsonl')==e1['final_panel_sha256']==e3['panel_sha256']
    for manifest,root,key in [(a,BASE/'e2a','deliverable_sha256'),(b,BASE/'e2b','deliverables_sha256'),
                              (e3,BASE/'e3','deliverable_sha256'),(e4,E40,'delivered_sha256')]:
        for name,expected in manifest[key].items():
            verify_archived_source(root/name,expected)
    for name,digest in a['sha256'].items():
        verify_archived_source(BASE/'e2a'/name,digest)
    assert file_hash(BASE/'e3/worker.py')==e3['deployment']['worker_sha256']
    assert file_hash(BASE/'e2b/worker.py')==b['deployment']['files_sha256']['worker.py']
    return {stage:{name:file_hash(BASE/name) for name in names} for stage,names in SOURCE_GROUPS.items()}


def features(state,x,tk):
    text=state['original_text']
    offsets=state['token_mapping']['layout_offsets']
    commits={int(r['token_position']):r for r in state['native_commit_rows']}
    legal=set(state['token_mapping']['legal_positions'])
    repeat=set()
    for ev in state['events']:
        repeat.update(ev['first_token_overlaps'])
        repeat.update(ev['later_token_overlaps'])
        repeat.update(ev.get('run_legal_positions',[]))
    result={}
    for match in re.finditer(WORD,text):
        start,end=match.span()
        members=[p for p,(a,b) in enumerate(offsets) if b>a and a<end and b>start]
        if not members or any(p not in legal or x[p]==MASK or x[p]!=state['raw_ids'][p] for p in members):
            continue
        word=match.group().casefold()
        role=ROLE.get(word,'function' if word in FUNCTION else 'unclassified')
        for p in members:
            if p in result:
                continue
            a,b=offsets[p]
            # Exclude multiword tokens and punctuation sharing a token boundary.
            if a<start and text[a:start].strip() or b>end and text[end:b].strip():
                continue
            assert x[p] == commits[p]['token_id']
            assert tk.decode([x[p]],skip_special_tokens=False).strip()
            result[p]=dict(position=p,token_id=x[p],token=tk.decode([x[p]],skip_special_tokens=False).strip(),
                 word=word,word_token_positions=members,whole_word_token=members==[p],role=role,
                 content_class='function' if role=='function' else 'content',
                 commit_step=commits[p]['native_forward'],
                 native_commit_confidence=commits[p]['native_top1_confidence_at_commit'],
                 radius2_original_masks=x[max(0,p-2):p+3].count(MASK),
                 in_detected_repeat=p in repeat,
                 radius2_detected_repeat=bool(set(range(p-2,p+3))&repeat))
    return result


def match_fields(candidate, reference, target):
    distance=abs(candidate['position']-target['position'])
    ref_distance=abs(reference['position']-target['position'])
    return dict(content_class_equal=candidate['content_class']==reference['content_class'],
                 role_equal=candidate['role']==reference['role'],
                 whole_word_equal=candidate['whole_word_token']==reference['whole_word_token'],
                 native_commit_confidence_difference=abs(candidate['native_commit_confidence']-reference['native_commit_confidence']),
                 commit_step_difference=abs(candidate['commit_step']-reference['commit_step']),
                 mask_density_difference=abs(candidate['radius2_original_masks']-reference['radius2_original_masks']),
                 distance=distance,reference_distance=ref_distance,
                 relative_distance_difference=abs(distance-ref_distance)/max(1,ref_distance))


def score(m):
    return (0.8*(not m['content_class_equal'])+0.25*(not m['role_equal'])+
            0.15*(not m['whole_word_equal'])+m['native_commit_confidence_difference']+
            0.5*m['relative_distance_difference']+0.015*m['commit_step_difference']+
            0.07*m['mask_density_difference'])


def balance(m):
    r=RULE['matched_balance']
    return (m['content_class_equal'] and m['native_commit_confidence_difference']<=r['max_commit_confidence_difference']
            and m['relative_distance_difference']<=r['max_relative_distance_difference']
            and m['mask_density_difference']<=r['max_radius2_original_mask_difference'])


def matched(candidates,reference,target,rng):
    ranked=sorted((score(match_fields(c,reference,target)),c['position'],c) for c in candidates)
    assert ranked
    tied=[row for row in ranked if row[0]<=ranked[0][0]+0.075]
    cost,_,selected=rng.choice(tied)
    m=match_fields(selected,reference,target)
    return selected,dict(**m,match_score=cost,within_frozen_balance_limits=balance(m),
                         eligible_pool=len(ranked),near_best_random_pool=len(tied),
                         rank_by_score=ranked.index((cost,selected['position'],selected))+1)


def local(target,feature,x,scope):
    p=target['position']
    candidates=[]
    for c in feature.values():
        q=c['position']
        direction=abs(p-q)
        if (q in scope and q not in target['word_token_positions'] and 1<=direction<=5 and
                all(x[i]!=MASK for i in range(min(p,q),max(p,q)+1))):
            candidates.append(c)
    assert candidates,(p,scope)
    return min(candidates,key=lambda c:(not c['whole_word_token'],abs(p-c['position']),c['position']))


def visible(case,p,j,x,clusters):
    if case.endswith('022'):
        starts=[76,110]
        windows=[[center-2,center+3] for center in sorted((p,j))]
    else:
        starts=[c['token_start'] for c in clusters['focal_phrase']['copies']]
        offset=p-max(s for s in starts if s<=p)
        windows=[[s+offset-2,s+offset+3] for s in starts]
    win=[dict(copy_start=s,window=w,all_window_tokens_committed=MASK not in x[slice(*w)],
              center_committed=x[w[0]+2]!=MASK) for s,w in zip(starts,windows,strict=True)]
    return dict(terminal_copy_count=len(win),visible_repeat_copies=sum(v['all_window_tokens_committed'] for v in win),
                visible_other_after_target_plus_copy=sum(v['all_window_tokens_committed'] and
                    not ({p,j}&set(range(*v['window']))) for v in win),windows=win)


def joint_random_controls(cross,feature,pool,rng):
    def local_attributes(c,r):
        return match_fields(c,r,r)
    def intrinsic(c,r):
        m=local_attributes(c,r)
        return score(dict(m,relative_distance_difference=0))
    desired_span=cross[-1]-cross[0]
    if len(cross)==2:
        first,second=[feature[p] for p in cross]
        alternatives=[]
        for a in pool:
            for b in pool:
                if (a['position']>=b['position'] or a['word']==b['word'] or
                    {a['word'],b['word']}&{first['word'],second['word']}):
                    continue
                err=abs(b['position']-a['position']-desired_span)/desired_span
                cost=intrinsic(a,first)+intrinsic(b,second)+0.7*err
                alternatives.append((cost,a['position'],b['position']))
        ranked=sorted(alternatives)
        cost,*chosen=rng.choice([row for row in ranked if row[0]<=ranked[0][0]+0.075])
    else:
        chosen=[]
        for pos in cross:
            r=feature[pos]
            candidates=[c for c in pool if c['position'] not in chosen and c['word']!=r['word']]
            ranked=sorted((intrinsic(c,r),c['position']) for c in candidates)
            _,best=rng.choice([row for row in ranked if row[0]<=ranked[0][0]+0.075])
            chosen.append(best)
        cost=sum(intrinsic(feature[p],feature[q]) for p,q in zip(chosen,cross,strict=True))
    info=[]
    for p,q in zip(chosen,cross,strict=True):
        c,r=feature[p],feature[q]
        m=local_attributes(c,r)
        info.append(dict(cross_reference=q,position=p,role=c['role'],token=c['token'],
                         word=c['word'],reference_role=r['role'],reference_word=r['word'],
                         **{key:m[key] for key in ('content_class_equal','role_equal','whole_word_equal',
                            'native_commit_confidence_difference','mask_density_difference','commit_step_difference')}))
    return sorted(chosen),dict(source_positions=cross,chosen_positions=sorted(chosen),
            original_span=desired_span,control_span=max(chosen)-min(chosen),selection_score=cost,matches=info)

def main():
    sources=verify_sources()
    old_plan,gate,native,reuse_checks,_,old_rows,_,_=checked_results()
    e4=read(E40/'e4_manifest.json')
    core_sha=e4['environment']['core_sha256']
    assert file_hash(BASE/'sources/p5v/repair_core_executed.py')==core_sha
    assert file_hash(TOKENIZER)==gate['tokenizer_sha256']
    rng=random.Random(SEED)
    tk=Tokenizer.from_file(str(TOKENIZER))
    controls,targets,normal=[],[],[]
    e42,unique={},{}
    clusters=read(E40/'e4_duplicate_clusters.json')
    archives={}
    for case,state in old_plan['states'].items():
        choice=old_plan['candidates'][case]
        step=choice['step_index']
        x=state['trace'][step-1]['after']
        assert sha(json.dumps(x,separators=(',',':')).encode())==choice['state_sha256']
        assert MASK not in (x[a] for pair in PAIRS[case] for a in pair)
        assert all(x[a]==x[b] for a,b in PAIRS[case]) and x.index(EOS)==127
        feature=features(state,x,tk)
        copy_ranges=[range(lo,hi+1) for lo,hi in choice['copy_positions']]
        selected_positions={p for pair in PAIRS[case] for p in pair}
        assert selected_positions <= set(feature)
        reserved_copies=set().union(*copy_ranges)
        unrelated=[c for p,c in feature.items() if p not in reserved_copies and not c['in_detected_repeat']]
        assert unrelated
        unique[case]={}
        for old in (r for r in old_rows if r['state_id']==case):
            arms={tuple(old['positions']):old}
            for ps,row in arms.items():
                key=','.join(map(str,sorted(ps)))
                if ps:
                    unique[case][key]=dict(masked_probe=row['masked_probe'],source='E4-0',
                        initial_ids_after_remask=row['initial_ids_after_remask'],first_frame=row['trace'][0])
                if len(ps) in (0,2):
                    archives.setdefault(case,{})[key]=row
        for pair in PAIRS[case]:
            for p,j in (pair,pair[::-1]):
                target,copy=feature[p],feature[j]
                assert target['word']==copy['word'] and target['token_id']==copy['token_id']
                r,m=matched([c for c in unrelated if c['word']!=copy['word'] and abs(c['position']-p)>5],copy,target,rng)
                scope=next(rng_ for rng_ in copy_ranges if p in rng_)
                l=local(target,feature,x,scope)
                info=visible(case,p,j,x,clusters)
                targets.append(dict(case_id=case,image_id=state['image_id'],phase='repeat',step_index=step,
                    target=p,copy=j,copy_textual_order=copy_ranges.index(scope)+1,
                    target_token=target['token'],target_word=target['word'],old_token_id=x[p],
                    target_commit_step=target['commit_step'],copy_commit_step=copy['commit_step'],
                    target_copy_distance=abs(j-p),**info,arms=dict(A0=[p],A1=sorted([p,j]),
                                                                 A2=sorted([p,r['position']]),A3=sorted([p,l['position']]))))
                for arm,c in [('A1',copy),('A2',r),('A3',l)]:
                    attrs=m if arm=='A2' else match_fields(c,copy,target)
                    controls.append(dict(case_id=case,phase='repeat',target=p,arm=arm,**c,**attrs))
        normal_used=set()
        for ref_pos in (pair[0] for pair in PAIRS[case]):
            ref=feature[ref_pos]
            eligible=[c for c in unrelated if c['position'] not in normal_used and not c['radius2_detected_repeat']]
            clean=[c for c in eligible if c['content_class']==ref['content_class']]
            assert clean
            t=min(clean,key=lambda c:(not c['role']==ref['role'], not c['whole_word_token']==ref['whole_word_token'],
                abs(c['native_commit_confidence']-ref['native_commit_confidence'])+
                .05*abs(c['radius2_original_masks']-ref['radius2_original_masks'])+
                .015*abs(c['commit_step']-ref['commit_step']),c['position']))
            p=t['position']
            normal_used.add(p)
            scope=next(range(lo,hi) for lo,hi,_ in committed_runs(x,{MASK,EOS}) if lo<=p<hi)
            l=local(t,{c['position']:c for c in unrelated},x,scope)
            r,m=matched([c for c in unrelated if c['position'] not in (p,l['position']) and
                         c['word']!=l['word'] and not c['radius2_detected_repeat']],l,t,rng)
            flags=[ev['kind'] for ev in state['events']]
            normal.append(dict(case_id=case,image_id=state['image_id'],phase='normal',step_index=step,target=p,
                target_token=t['token'],target_word=t['word'],old_token_id=x[p],
                target_commit_step=t['commit_step'],repeat_reference=ref_pos,feature=t,reference_feature=ref,
                background_events=flags,visual_factuality='pending',arms=dict(A0=[p],
                    A2=sorted([p,r['position']]),A3=sorted([p,l['position']]))))
            controls.extend(dict(case_id=case,phase='normal',target=p,arm=arm,**c,**attrs)
                    for arm,c,attrs in [('A2',r,m),('A3',l,match_fields(l,l,t))])
        e42[case]={}
        for k in (2,4):
            cross=sorted(PAIRS[case][0] if k==2 else selected_positions)
            random_positions,matching=joint_random_controls(cross,feature,unrelated,rng)
            within=[]
            for scope in copy_ranges:
                if k==2:
                    ps=sorted(set(scope)&selected_positions)
                else:
                    ps=sorted(sorted([p for p in scope if p in feature and p not in selected_positions],
                        key=lambda p:(min(abs(p-j) for j in selected_positions if j in scope),p))[:2]+
                        list(set(scope)&selected_positions))
                assert len(ps)==k and all(p in feature for p in ps)
                within.append(ps)
            e42[case][str(k)]=dict(cross=cross,within_first=within[0],within_second=within[1],
                                   matched_random=random_positions,random_matches=matching)
    plan=dict(schema='e41_e42_v1',states=old_plan['states'],candidates=old_plan['candidates'],
              steps=32,seed=0,targets=targets,normal=normal,controls=controls,online=e42,rule=RULE,
              anchor_positions={case:min(int(key) for key in rows if ',' not in key)
                                for case,rows in unique.items()},sources=sources,old_native=native)
    assert len(targets)==8 and len(normal)==4
    write(HERE/'input.json',plan)
    write(HERE/'reuse.json',dict(probes=unique,continuations=archives))
    write(HERE/'gate0.json',gate)
    write(HERE/'weight_spec.json',read(E40/'weight_spec.json'))
    lock=dict(read(E40/'source_lock.json'),frozen_input_sha256=file_hash(HERE/'input.json'),
              reused_branches_sha256=file_hash(HERE/'reuse.json'),gate0_sha256=file_hash(HERE/'gate0.json'),
              e40_worker_sha256=file_hash(E40/'worker.py'),e40_manifest_sha256=file_hash(E40/'e4_manifest.json'))
    write(HERE/'source_lock.json',lock)
    csv_write(HERE/'e41_targets.csv',targets)
    csv_write(HERE/'e41_controls.csv',controls)
    print('Frozen SHA',lock['frozen_input_sha256'],'normal',[(r['case_id'],r['target'],r['target_word']) for r in normal])


if __name__=='__main__':
    main()
