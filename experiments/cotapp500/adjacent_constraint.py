"""Opt-in raw adjacent-ID constraint for the single-commit paper protocol."""
def bans(seq, mask_id, excluded):
    excluded=set(excluded)|{mask_id}
    return {p:{seq[q] for q in (p-1,p+1) if 0<=q<len(seq) and seq[q] not in excluded}
            for p,t in enumerate(seq) if t==mask_id}

def audit(ids, eos=126348, mask=126336):
    end=ids.index(eos) if eos in ids else len(ids)
    effective=ids[:end]
    assert mask not in effective, 'Unresolved mask before EOS'
    assert all(a!=b for a,b in zip(effective,effective[1:])), 'Adjacent constraint violation'
    return True

def cpu_checks():
    assert bans([7,0,8],0,{99})=={1:{7,8}}
    assert bans([0,7],0,{99})=={0:{7}}
    assert bans([7,0],0,{99})=={1:{7}}
    assert bans([0,0],0,{99})=={0:set(),1:set()}
    assert bans([99,0,7],0,{99})=={1:{7}}
    assert audit([7,8,126348,7,7])
    for ids in ([7,7],[7,126336]):
        try:audit(ids)
        except AssertionError:pass
        else:raise AssertionError('Invalid sequence accepted')
    # Inductive one-position commits enforce both neighbours, in any order.
    seq=[0]*8
    for p in [3,7,1,5,0,2,4,6]:
        allowed=next(t for t in [7,8,9] if t not in bans(seq,0,{99})[p]);seq[p]=allowed
    audit(seq,eos=99,mask=0)
    return dict(checks=9,passed=True,GPU_gate_passed=False)
