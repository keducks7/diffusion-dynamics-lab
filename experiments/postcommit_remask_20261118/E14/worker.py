"""Same-budget preventive remask at the first real precommit planner signal."""
import json
from pathlib import Path
from time import perf_counter

import torch
from tokenizers import Tokenizer

from base_worker import Engine,save
from ebr_runtime import EOS,MASK,VIEW,canonical_sha,digest
from repair_core_executed import full_forward_isolation
from runtime_e8 import BASE,load,prefill
from events import risk


def branch(e,s,arm,first):
    first_frame=s['native_suffix'][0]
    m=s['measurement']
    t=s['event']
    veto=t['pending'] if arm in ('B1','B3') else []
    remask=t['remask'] if arm in ('B2','B3') else []
    quota=m['remask_quota'] if remask else m['baseline_quota']
    initial_proposals=dict(zip(first_frame['positions'],first_frame['proposed'],strict=True))
    watch=sorted(set(t['first']+t['second']))
    old={j:(s['state'][j] if s['state'][j]!=MASK else initial_proposals[j]) for j in watch}
    assert sum(quota)==s['state'].count(MASK)+len(remask)
    assert quota[0]==len(first_frame['positions'])
    x=s['state'].copy()
    frames=[];t0=perf_counter()
    for i,q in enumerate(quota):
        F=t['forward']+i
        if i==0:
            d=first
        else:
            raw,_=e.raw(x,arm)
            d=e.prob(raw,x,native=True)
        pos,ids,conf,y=e.propose(x,d,q,held=veto if i==0 else (),native=True)
        if any(a in e.special for a in ids):
            return dict(arm=arm,status='NOT_FEASIBLE_NATIVE_PRODUCED_SPECIAL',frames=frames,
                        bad_forward=F,bad_ids=[a for a in ids if a in e.special])
        commits=y.copy()
        revoked=[]
        if i==0:
            for j in remask:
                assert x[j]==s['state'][j] and j not in pos and x[j] not in e.special
                revoked.append([j,x[j]])
                y[j]=MASK
        assert y.count(MASK)==sum(quota[i+1:])
        if arm=='B0':
            record=s['native_suffix'][i]
            if x!=record['before'] or pos!=record['positions'] or ids!=record['proposed'] or y!=record['after']:
                return dict(arm=arm,status='NOT_RUN_B0_REPLAY_MISMATCH',frames=frames,bad_forward=F,
                            actual_positions=pos,expected_positions=record['positions'])
        diagnostics=[
            dict(position=j,status='MASK_PREDICTED',original_id=old[j],top1=int(d[1][j]),
                 top1_probability=float(d[2][j]),old_id_probability=float(d[0][j,old[j]].exp()))
            if x[j]==MASK else
            dict(position=j,status='ALREADY_COMMITTED',original_id=old[j],before_id=x[j],
                 top1=None,top1_probability=None,old_id_probability=None)
            for j in watch
        ]
        base_quota=m['baseline_quota'][i]
        extra=q-base_quota
        # Audit allocation bookkeeping within this branch. This tail of
        # the chosen ranking is not a causal arm-to-arm token match.
        extras=[]
        if extra:
            eligible=torch.tensor([a==MASK and j<len(x)-1 for j,a in enumerate(x)],device=d[2].device)
            scores=d[2].new_full((e.g0+len(x),),-torch.inf)
            scores[e.g0:]=d[2].masked_fill(~eligible,-torch.inf)
            ordered=(scores.topk(q).indices-e.g0).tolist()
            assert set(ordered)==set(pos)
            committed_ids=dict(zip(pos,ids,strict=True))
            extras=[[j,committed_ids[j]] for j in ordered[base_quota:]]
            assert len(extras)==extra
        frames.append(dict(forward=F,before=x,archive_score_condition_sha256=canonical_sha(x),
            target_predictions=diagnostics,positions=pos,ids=ids,probabilities=conf,quota=q,
            native_slot_count=base_quota,extra_natural_write_count=extra,extra_natural_writes=extras,
            after_natural_commit=commits,after=y,
            revoked=revoked,veto=veto if i==0 else []))
        x=y
    assert x[-1]==EOS and EOS not in x[:-1] and MASK not in x
    if arm=='B0':
        assert x==s['native']
    return dict(arm=arm,status='MEASURED',frames=frames,final_ids=x,native_logic_nfe=s['limit'],
        trigger_count=1 if (veto or remask) else 0,remask_count=len(remask),
        natural_commits=sum(quota),extra_natural_writes=sum(f['extra_natural_write_count'] for f in frames),
        measured_suffix_frames=len(frames),
        measured_seconds_excluding_shared_initial=perf_counter()-t0,
        final_mask_count=0)


@torch.inference_mode()
def main():
    Path('run').mkdir(exist_ok=False)
    plan=json.loads((BASE/'plan.json').read_text())
    assert digest(BASE/'plan.json')==json.loads((BASE/'seal.json').read_text())['plan_sha256']
    p=[s for s in plan['states'] if s['role']=='mechanism_positive']
    assert p
    tok,m,proc=load(plan)
    detector=Tokenizer.from_file(str(VIEW/'tokenizer.json'))
    detector_special={i for i,z in detector.get_added_tokens_decoder().items() if z.special}|{MASK,EOS,126080,126081,126346,126347}
    record={}
    try:
        with full_forward_isolation(m):
            for s in p:
                case=s['case']
                assert canonical_sha(s['state'])==s['state_sha256']
                t=perf_counter()
                prompt,g=prefill(m,tok,proc,s)
                torch.cuda.synchronize()
                vis=perf_counter()-t
                assert all(g[k]==s['geometry'][k] for k in (
                    'g0','raw_input_ids','prompt_embedding_sha256','image_sha256','vision_start','vision_end'))
                e=Engine(m,tok,prompt)
                x=s['state']
                raw,_=e.raw(x,'shared_trigger')
                first=e.prob(raw,x,native=True)
                f=s['native_suffix'][0]
                pos,ids,c,_=e.propose(x,first,len(f['positions']),native=True)
                actual,bad=risk(detector,x,pos,ids,detector_special)
                expected=s['event']
                sig=lambda r:(r['kind'],r['words'],r['ref'],r['forming'],r['remask'],r['pending'])
                exact=pos==f['positions'] and ids==f['proposed']
                signal=any(sig(r)==sig(expected) for r in actual)
                ok=exact and signal
                proof=dict(case=case,geometry=g,state_sha256=s['state_sha256'],native_first_plan_exact=exact,
                           legal_online_trigger_reproduced=signal,confidence_max_delta=max(
                            abs(a-b) for a,b in zip(c,f['commit_confidence'],strict=True)),
                           real_plan=pos,real_ids=ids,visible_event=expected,word_alignment_rejections=bad,
                           status='PASS' if ok else 'NOT_RUN_TRIGGER_GATE')
                save(case+'_validation.json',proof)
                results=[]
                if ok:
                    for arm in ('B0','B1','B2','B3'):
                        r=branch(e,s,arm,first)
                        if arm=='B0':
                            proof['native_suffix_exact']=(r['status']=='MEASURED')
                            save(case+'_validation.json',proof)
                        results.append(r)
                        save(case+'_arms.json',results)
                        print(case,arm,r['status'],flush=True)
                        if arm=='B0' and r['status']!='MEASURED':break
                record[case]=dict(vision_preparation_seconds=vis,status=proof['status'],calls=dict(e.calls),
                                 model_seconds=dict(e.elapsed),outputs=[r['status'] for r in results])
                del e,first,raw,prompt
        save('complete.json',dict(cases=record,actual_forward=sum(sum(c['calls'].values()) for c in record.values()),
                                  peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20))
    except Exception as e:
        save('failed.json',dict(error=repr(e),prior=record))
        raise

if __name__=='__main__':main()
