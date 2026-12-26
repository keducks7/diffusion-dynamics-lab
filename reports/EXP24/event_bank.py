"""Register existing human/assistant-reviewed facts separately from lexical screen positives."""
import csv
from collections import Counter,defaultdict
from audit import H,R,A,csvout,read,rows
from build import TOK,MASK,EOT
from screens import contents,exact_ids,add_times

def main():
    root=R/'EXP4_EXP6_COCO100'
    g=H/'EXP-G-Event-Bank'
    facts=list(rows(root/'atomic_mentions.jsonl'))
    claims=defaultdict(list)
    for k,r in enumerate(facts):
        claims[r['image_id']].append((k,r))
    known_scope={}
    plan=R/'EXP22/EXP-A-Span-Audit/frozen_panel.json'
    for r in read(plan)['rows']:
        known_scope[r['image_id'],tuple(r['char_range'])]=r
    exp18={r['case']['image_id']:r for r in read(R/'EXP18/frozen_panel.json')['rows']}
    exp23={r['image_id']:r for r in read(R/'EXP23/frozen_expanded.json')}
    verified_replace={(i,tuple(r['case']['positions']['D'])) for i,r in exp18.items()
                      if i in exp23 and exp23[i]['target']==r['case']['positions']['D']}
    verified_replace.add((139623,tuple(exp23[139623]['target'])))
    data=H/'EXP-D-Native-Traces/history_projected.jsonl.gz'
    if not data.exists():
        return
    events=[];counts=Counter()
    reused=set(read(A/'reuse_ids.json')['C6'])
    for r in rows(data):
        if r['config']!='block32_threshold_090':
            continue
        i=r['image_id']
        # Match the original archived review output exactly before importing facts.
        assert all(r['text'][x['char_start']:x['char_end']]==x['context'] for _,x in claims[i])
        enc=TOK.encode(r['text'],add_special_tokens=False)
        valid=enc.ids==r['ids']
        _,_,lexical=contents(r['text'])
        for k,x in claims[i]:
            if x['novelty'] not in ('first','repeat') or x['visual_status'] not in ('supported','contradicted'):
                continue
            repetitive=x['novelty']=='repeat'
            if not repetitive and x['visual_status']!='supported':
                continue
            ref=facts[x['reference']] if repetitive else x
            assert ref['image_id']==i
            bounds=(x['char_start'],x['char_end'])
            positions=exact_ids(enc,bounds) if valid else []
            refpos=exact_ids(enc,(ref['char_start'],ref['char_end'])) if valid else []
            overlaps={typ for typ,_,tar,_ in lexical if tar[0]<bounds[1] and tar[1]>bounds[0]}
            mixed=any(y['sentence']==x['sentence'] and y['novelty']=='first' and y['visual_status']=='supported'
                      for _,y in claims[i]) if repetitive else False
            scope=known_scope.get((i,bounds))
            e=dict(image_id=i,event_id=f'EXP4:{k}',dataset='MS COCO val2014',config='ARCHIVE_C6',reused_in_EXP24=i in reused,
                   label='SEMANTIC_REPEAT' if repetitive else 'NORMAL_SUPPORTED_FACT',fact=x['fact'],
                   target_text=x['context'],ref_text=ref['context'] if repetitive else None,
                   lexical_intersection=sorted(overlaps),pure_semantic=bool(repetitive and 'R3' not in overlaps),
                   mixed_supported_fact=mixed,visual_status=x['visual_status'],
                   span_scope='SENTENCE_CONTAINER_NOT_EXACTLY_PROPOSITION',
                   target_span=positions,ref_span=refpos,
                   natural_fixed_grid_witness=(i,tuple(positions)) in verified_replace if valid else False,
                   trajectory_status='NO_REPLAY' if not valid else 'AWAITING_TIMING',remask_status='UNVERIFIED_PROPOSITION_SCOPE')
            probe=dict(e)
            add_times(r,[probe])
            for field in ('first_target_write','full_target_write','first_virtual_exact_id_witness',
                          'actual_commits_at_completion','block','single_active_block','reference_precommitted',
                          'remaining_block_budget','precommitted_target_tokens','trajectory_status'):
                if field in probe:
                    e[field]=probe[field]
            if repetitive and scope:
                selected=scope.get('selected')
                if selected:
                    e.update(qualified_exp22_frame=selected['frame'],qualified_exp22_B=selected['B'],
                             remask_status='HISTORICALLY_VALIDATED_EXP22_SCOPE')
                else:
                    e['remask_status']=scope['status']
            elif not repetitive:
                e['remask_status']='NORMAL_COMPARISON'
            events.append(e)
    csvout(g/'reviewed_event_bank.csv',events)
    summary=[]
    for name,group in [('reviewed',events),('semantic_repeat',[r for r in events if r['label']=='SEMANTIC_REPEAT']),
                       ('normal_supported',[r for r in events if r['label']=='NORMAL_SUPPORTED_FACT']),
                       ('historical_qualified',[r for r in events if r['remask_status']=='HISTORICALLY_VALIDATED_EXP22_SCOPE'])]:
        summary.append(dict(group=name,events=len(group),images=len({x['image_id'] for x in group}),
                            with_archive_timing=sum('full_target_write' in x for x in group),
                            fixed_grid_witness=sum(x['natural_fixed_grid_witness'] for x in group)))
    csvout(g/'qualification_funnel.csv',summary)

if __name__=='__main__':
    main()
