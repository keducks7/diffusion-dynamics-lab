"""Apply sealed thresholds without importing annotations, oracle ranges, or post-hoc reviews."""
from collections import defaultdict
from time import perf_counter

from common import H,NATIVE_PATH,STOP,dump,jl,read,signature
from decision import METHODS,decisions,prepare

def reconstruct(text,changes):
    if not changes:
        return text
    out=[]
    pointer=0
    for a,b,replacement in sorted(changes):
        assert pointer<=a<b
        out.append(text[pointer:a]+replacement)
        pointer=b
    out.append(text[pointer:])
    # Trim document edges only; retain the original paragraph and clause boundaries.
    return ''.join(out).strip()

def delete_runs(groups,thresholds,native,primary):
    traces=[]
    all_outputs=[]
    for m,ops in thresholds.items():
        for op,tau in ops.items():
            begin=perf_counter()
            actions=defaultdict(list)
            for r,info,action in decisions(groups,m,tau):
                i=r['image_id']
                if op==primary:
                    traces.append(dict(image_id=i,j=r['j'],method=m,action=action,score=r['actions'].get(m,(None,))[0],
                                       threshold=tau,reference=info and info['reference'],candidate=r['text'],
                                       atom_types=r['atom_types'],
                                       absent_entities_relationships=info and info['missing_bound_slots'],
                                       novel_lemmas=info and info['novel_lemmas'],reliable_retained_reference=action=='DELETE'))
                if action=='DELETE':
                    actions[i].append(dict(j=r['j'],start=r['start'],end=r['end'],reference_j=info['reference']['j']))
            for i,text in native.items():
                removed=actions[i]
                assert not ({r['reference_j'] for r in removed}&{r['j'] for r in removed})
                all_outputs.append(dict(image_id=i,method=m,operating_point=op,actions=removed,
                                        text=reconstruct(text,[(r['start'],r['end'],'') for r in removed]),
                                        source='AUTOMATIC_SEALED_INFERENCE',
                                        arm_elapsed_batch_s=perf_counter()-begin if i==next(reversed(native)) else None))
    return traces,all_outputs

def merge_runs(groups,tau,native):
    review=[]
    edits=defaultdict(list)
    for i,rows in groups.items():
        for k,r in enumerate(rows):
            options=r.get('split_fragments')
            if not options or not r.get('split_best') or r['dependent_start']:
                continue
            best=[v.get('M4') for v in r['split_best']]
            source=r['text']
            bounds=r['fragment_offsets']
            options_go=[j for j,x in enumerate(best) if x and x['score']>=tau and x['guard']]
            none_reason=None
            if not options_go:
                none_reason='NO_HIGH_CONFIDENCE_REDUNDANT_PROPOSITION'
            elif len(options_go)!=1:
                none_reason='BOTH_FRAGMENTS_LOOK_REDUNDANT'
            else:
                cut=options_go[0]
                keep=1-cut
                retained=best[keep]
                if not retained or retained['score']>=min(.65,tau-.10):
                    none_reason='RETAINED_FRAGMENT_NOT_CLEARLY_DISTINCT'
                elif STOP.match(options[keep]) or source[bounds[0][1]:bounds[1][0]].casefold().find('but')>=0:
                    none_reason='CONTEXT_OR_ADVERSATIVE_RELATION'
                elif k+1<len(rows) and rows[k+1]['dependent_start']:
                    none_reason='KEEP_DEPENDENT_SUCCESSOR'
                else:
                    replacement=options[keep][0].upper()+options[keep][1:]
                    assert signature(replacement)==signature(options[keep])
                    evidence=best[cut]['reference']
                    edits[i].append(dict(j=r['j'],start=r['start'],end=r['end'],reference_j=evidence['j'],
                                         replacement=replacement,removed_fragment=options[cut],kept_fragment=options[keep],
                                         source_text=source,removed_part=cut))
            review.append(dict(image_id=i,j=r['j'],candidate=source,fragments=options,details=best,
                               action=none_reason or 'AUTO_EXTRACTIVE_MERGE_CANDIDATE'))
    out=[]
    for i,text in native.items():
        proposed=edits[i]
        modified={r['j'] for r in proposed}
        # Protect reference clauses from this coordinated comparison, even if their own merge seemed safe.
        realized=[r for r in proposed if r['reference_j'] not in modified]
        dropped=modified-{r['j'] for r in realized}
        for row in review:
            if row['image_id']==i and row['j'] in dropped:
                row['action']='KEEP_REFERENCE_ALSO_PROPOSED_FOR_EDIT'
        for arm in ('KEEP','DELETE','MERGE'):
            rr=realized if arm!='KEEP' else []
            out.append(dict(image_id=i,arm=arm,automatic_mixed_spans=realized,actions=rr,
                            text=reconstruct(text,[(r['start'],r['end'],r['replacement'] if arm=='MERGE' else '') for r in rr])))
    return review,out

def main():
    start=perf_counter()
    cases=jl(H/'evidence/runtime_candidates.jsonl')
    fresh=read(H/'evidence/frozen_thresholds.json')
    assert {x['image_id'] for x in cases if x['split']=='dev'}==set(fresh['dev_image_ids'])
    split={x['image_id']:x['split'] for x in cases}
    text={r['image_id']:r['text'] for r in jl(NATIVE_PATH)}
    assert set(text)==set(split)
    groups=prepare(cases,fresh['reference_rank_tables'])
    traces,outputs=delete_runs(groups,fresh['thresholds'],text,fresh['primary'])
    merge_review,merge_out=merge_runs(groups,fresh['thresholds']['M4'][fresh['primary']],text)
    dump(H/'EXP-A/primary_candidate_decisions.jsonl',traces)
    dump(H/'evidence/sealed_outputs.jsonl',outputs)
    dump(H/'EXP-C/mixed_decisions.jsonl',merge_review)
    dump(H/'evidence/sealed_mixed_outputs.jsonl',merge_out)
    (H/'evidence/apply_wall_s.txt').write_text(f'{perf_counter()-start:.6f}\n')
    print(len(traces),len(outputs),sum(r['action']=='AUTO_EXTRACTIVE_MERGE_CANDIDATE' for r in merge_review))

if __name__=='__main__':
    main()
