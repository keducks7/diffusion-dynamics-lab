"""Online selection from the current MASK state and current native predictions."""
from collections import defaultdict
from statistics import mean

from virtual import MASK,EOT,FUNCTION

KINDS={"R1","R2"}


def eligible_event(k):
    return k[0] in KINDS and any(w not in FUNCTION for w in k[1])


def apply(state,ids,positions):
    updated=list(state)
    for i in positions:updated[i]=ids[i]
    return updated


def clipped(state):
    return tuple(state[:state.index(EOT)]) if EOT in state else tuple(state)


def choose(det,state,pred,confidence,native,arm,target=None):
    primary=set(native)
    real,_,_,_=det.run(clipped(state))
    virtual=apply(state,pred,(i for i,z in enumerate(state) if z==MASK))
    # A not-yet-committed EOT is a boundary, with legal writes determined only by the real state.
    v_events,_,v_words,_=det.run(tuple(virtual))
    planned=apply(state,pred,primary)
    p_events,p_bad,p_words,_=det.run(clipped(planned))
    word_coordinates=defaultdict(set)
    for _,span in v_words|p_words:
        if all(i<len(state) for i in span):
            group=tuple(j for j in span if state[j]==MASK)
            if group and all(confidence[j] is not None and pred[j] not in det.special for j in group):
                for j in group:word_coordinates[j].add(group)
    valid_groups={g for alternatives in word_coordinates.values() for g in alternatives
                  if all(word_coordinates[j]=={g} for j in g)}

    def seeds(tset,include_virtual):
        cand=apply(state,pred,tset)
        events,bad,_,_=det.run(clipped(cand))
        new={k for k in events.keys()-real.keys() if eligible_event(k)}
        touched={
           k:set(k[2]+k[3])&tset
           for k in new
        }
        if include_virtual:
            for k,(a,b) in v_events.items():
                if k in real or k in new or not eligible_event(k):continue
                for ref,part in ((a,b),(b,a)):
                    if not all(state[i]!=MASK for _,rr in ref for i in rr):continue
                    advanced={i for _,rr in part if all(cand[j]!=MASK for j in rr) and any(state[j]==MASK for j in rr)
                              for i in rr if i in tset and state[i]==MASK}
                    if advanced:touched[k]=advanced
        return touched,bad

    watch,initial_bad=seeds(primary,arm.endswith("B2"))
    order=sorted((j for j,c in enumerate(confidence) if c is not None),key=lambda j:(-confidence[j],j))
    rank={j:i+1 for i,j in enumerate(order)}
    forbidden=set().union(*watch.values()) if watch else set()
    allowed_drop={g for g in valid_groups if set(g)<=primary}
    chosen=set(primary)
    blocked=set()
    failed=False
    ordinary=arm.startswith("B3")
    if ordinary and target:
        ordered=sorted((g for g in allowed_drop if not set(g)&forbidden),
                       key=lambda g:(abs(mean(rank.get(j,0) for j in g)-target["dropped_rank_mean"]),abs(mean(confidence[j] for j in g)-target["dropped_confidence_mean"]),g))
        need=target["deferred"]
        for span in ordered:
            if len(blocked)+len(span)<=need:
                blocked.update(span)
        chosen-=blocked
    elif not ordinary:
        while True:
            conflicts,_=seeds(chosen,arm=="B2")
            groups={g for g in allowed_drop if set(g)<=chosen and any(set(g)&coords for coords in conflicts.values())}
            if not groups:break
            span=min(groups,key=lambda g:(mean(confidence[i] for i in g),g))
            chosen.difference_update(span)
            blocked.update(span)

    incoming_ranked=sorted(valid_groups,key=lambda g:(-mean(confidence[j] for j in g),g))
    for span in incoming_ranked if blocked else ():
        if len(chosen)==len(primary):break
        add=set(span)
        if add&(chosen|blocked) or len(add)>len(primary)-len(chosen):continue
        trial=chosen|add
        conflicts,bad=seeds(trial,arm=="B2")
        if any(lo<=i<hi for i in add for lo,hi in bad):continue
        if not ordinary and conflicts.keys()-seeds(chosen,arm=="B2")[0].keys():continue
        chosen=trial
    if len(chosen)<len(primary):
        failed=True
        restorables=sorted((g for g in allowed_drop if set(g)<=blocked),key=lambda g:(-mean(confidence[i] for i in g),g))
        while len(chosen)<len(primary):
            legal=[g for g in restorables if not set(g)&chosen and len(g)<=len(primary)-len(chosen)]
            if not legal:break
            span=(legal[0] if ordinary else min(legal,key=lambda g:(len(seeds(chosen|set(g),arm=="B2")[0]),legal.index(g))))
            chosen.update(span)
        if len(chosen)!=len(primary):chosen=set(primary)
    assert len(chosen)==len(primary)
    assert all(state[i]==MASK for i in chosen-primary)
    # Native EOS writes stay pinned. Extra writes can only come from vetted lexical groups.
    assert {i for i in chosen if pred[i]==EOT}=={i for i in primary if pred[i]==EOT}
    dropped=sorted(primary-chosen)
    def total(positions):
        return sum(confidence[i] for i in positions if confidence[i] is not None)
    return sorted(chosen),dict(native_planned_conflicts=len(watch),native_conflicts_by_type={
           kind:sum(k[0]==kind for k in watch) for kind in KINDS},conflicts_in_adjusted_plan=len(seeds(chosen,arm.endswith("B2"))[0]),
           deferred_positions=dropped,deferred=len(dropped),replacement_positions=sorted(chosen-primary),fallback_used=failed,
           confidence_mass_loss=total(primary)-total(chosen),
           confidence_rank_loss=sum(rank.get(j,0) for j in chosen)-sum(rank.get(j,0) for j in primary),
           dropped_rank_mean=mean(rank.get(j,0) for j in dropped) if dropped else 0.,
           matched_reference_rank_loss=target["confidence_rank_loss"] if target else None,
           dropped_confidence_mean=mean(confidence[j] for j in dropped) if dropped else 0.,
           matched_reference_deferred=target["deferred"] if target else None,
           matched_reference_loss=target["confidence_mass_loss"] if target else None,
           match_count_exact=len(dropped)==target["deferred"] if target else None)
