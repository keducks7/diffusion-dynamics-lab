"""Replay sealed remasking states and branch once at the archived native quota."""
import json
from pathlib import Path
from time import perf_counter

import torch

from base_worker import Engine,save
from ebr_runtime import EOS,MASK,canonical_sha,digest
from repair_core_executed import full_forward_isolation
from runtime_e8 import BASE,load,prefill


def priority_commit(e,x,d,quota,isolated,priority):
    assert len(priority)<=quota and len(set(priority))==len(priority)
    assert not set(priority)&set(isolated)
    assert all(x[j]==MASK and j<len(x)-1 for j in priority)
    remaining=quota-len(priority)
    if remaining:
        other,ids,_,y=e.propose(x,d,remaining,(*isolated,*priority))
        result=dict(zip(other,ids,strict=True))
    else:
        y=x.copy()
        result={}
    lp,top,_=d
    for j in priority:
        id=int(top[j])
        assert id not in e.special and y[j]==MASK
        y[j]=id
        result[j]=id
    positions=sorted(result)
    assert len(positions)==quota and y.count(MASK)==x.count(MASK)-quota
    return positions,[result[j] for j in positions],[float(lp[j,result[j]].exp()) for j in positions],y


def branch(e,s,arm,first):
    priority=s['controls'][arm]
    if priority is None:
        return dict(branch=arm,status='NOT_RUN_NO_LEGAL_DISJOINT_SPAN',frames=[])
    x=s['state'].copy()
    isolated=s['isolated'].copy()
    restore=dict(s['restore'])
    scope=set(s['target'])
    selected=s['selected']
    ref=s['reference']
    source={j:s['old'][j] for j in scope}
    frames=[];release=None
    t0=perf_counter()
    for offset,(f,q) in enumerate(zip(s['archived_suffix'],s['quota'],strict=True)):
        F=f['forward']
        assert x.count(MASK)-len(isolated)==sum(s['quota'][offset:])
        if offset==0:
            d=first
        else:
            raw,_=e.raw(x,arm)
            d=e.prob(raw,x)
        priority_now=priority if offset==0 else []
        pos,ids,prob,after_model=priority_commit(e,x,d,q,isolated,priority_now)
        assert all(v not in e.special for v in ids)
        watch=e.detail(d,[j for j in sorted(scope) if x[j]==MASK],source)
        outside=[j for j,v in enumerate(x) if v==MASK and j not in scope]
        restored=[]
        after=after_model.copy()
        if isolated and all(after[j]!=MASK for j in scope) and F<s['limit']:
            release=F
            restored=[[j,restore[j]] for j in isolated]
            for j,id in restored:
                assert after[j]==MASK and id not in e.special
                after[j]=id
        if arm=='B0':
            if (x!=f['before'] or pos!=f['positions'] or ids!=f['ids'] or after!=f['after']
                or restored!=f.get('explicit_restore',[])):
                return dict(branch=arm,status='NOT_RUN_B0_NATIVE_REPLAY_MISMATCH',frames=frames,
                            mismatch=dict(forward=F,commits=pos,archive_commits=f['positions'],
                                          observed_after_sha256=canonical_sha(after),archive_after_sha256=canonical_sha(f['after'])))
        n_iso=[] if restored else isolated.copy()
        frames.append(dict(forward=F,before=x,after_model=after_model,after=after,quota=q,
            positions=pos,ids=ids,commit_probabilities=prob,priority_positions=priority_now,
            target_topk=watch,outside_mask_positions=outside,outside_top1=d[1][outside].tolist(),
            outside_top1_p=d[2][outside].tolist(),isolated_before=isolated,
            explicit_restore=restored,isolated_after=n_iso,
            candidate_positions_unfilled=[j for j in selected if after[j]==MASK],
            candidate_ids_present=sum(after[j]==id for j,id in zip(selected,s['selected_ids'],strict=True))))
        x=after
        isolated=n_iso
    if isolated:
        return dict(branch=arm,status='NOT_FEASIBLE_NO_FORWARD_AFTER_RESTORE',frames=frames,
                    remaining_masks=x.count(MASK),seconds=perf_counter()-t0)
    assert x[-1]==EOS and EOS not in x[:-1] and MASK not in x and len(x)==s['gen_len']
    if arm=='B0':
        assert x==s['archived_final']
    return dict(branch=arm,status='MEASURED',frames=frames,final_ids=x,release_forward=release,
                remaining_masks=0,logical_nfe=s['limit'],seconds=perf_counter()-t0)


@torch.inference_mode()
def main():
    Path('run').mkdir(exist_ok=False)
    p=json.loads((BASE/'plan.json').read_text())
    assert digest(BASE/'plan.json')==json.loads((BASE/'seal.json').read_text())['plan_sha256']
    tok,m,proc=load(p)
    cases={}
    active=None
    try:
        with full_forward_isolation(m):
            for s in p['states']:
                active=s['label']
                x=s['state']
                assert canonical_sha(x)==s['state_sha256']
                for group in [s['selected'],*filter(None,s['controls'].values())]:
                    assert all(x[j]==MASK for j in group)
                prompt,geom=prefill(m,tok,proc,s)
                assert all(geom[k]==s['archive_geometry'][k] for k in (
                    'g0','raw_input_ids','prompt_embedding_sha256','image_sha256','vision_start','vision_end'))
                e=Engine(m,tok,prompt)
                raw,_=e.raw(x,'shared_initial')
                d=e.prob(raw,x)
                expected={int(j):v for j,v in s['first_diag'].items()}
                observed=e.detail(d,sorted(expected),{j:s['old'][j] for j in expected})
                delta=max(abs(v['old_probability']-expected[j]['old_probability']) for j,v in observed.items())
                ids_exact=all(v['topk_ids']==expected[j]['topk_ids'] and v['top1']==expected[j]['top1'] for j,v in observed.items())
                top_probs=max(abs(a-b) for j,v in observed.items() for a,b in zip(v['topk_p'],expected[j]['topk_p'],strict=True))
                seal=dict(label=active,state_sha256=s['state_sha256'],geometry=geom,
                          initial_top5_exact=ids_exact,old_probability_max_diff=delta,top5_probability_max_diff=top_probs,
                          status='PASS' if ids_exact and max(delta,top_probs)<=1e-10 else 'NOT_RUN_INITIAL_MISMATCH')
                results=[]
                if seal['status']=='PASS':
                    for arm in ('B0','B1','B2','B3'):
                        r=branch(e,s,arm,d)
                        results.append(r)
                        print(active,arm,r['status'],flush=True)
                        if arm=='B0' and r['status']!='MEASURED':
                            seal['status']=r['status']
                            break
                        save(active+'_arms.json',results)
                save(active+'_validation.json',seal)
                save(active+'_arms.json',results)
                print(active,seal['status'],flush=True)
                cases[active]=dict(calls=dict(e.calls),seconds=dict(e.elapsed),arms=[(r['branch'],r['status']) for r in results])
                del e,raw,d,prompt
        save('complete.json',dict(cases=cases,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                                  actual_forwards=sum(sum(c['calls'].values()) for c in cases.values())))
    except Exception as exc:
        save('failed.json',dict(case=active,error=repr(exc),partial=cases))
        raise


if __name__=='__main__':
    main()
