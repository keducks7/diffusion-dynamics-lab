"""Active-block continuation, with optional read-only suppression of reference embeddings."""
from pathlib import Path
from time import perf_counter
import sys
from importlib.util import module_from_spec, spec_from_file_location

ROOT=Path.cwd()
HOME=Path(__file__).resolve().parent
STUDY=ROOT/'checkout/experiments/postcommit_remask_20261118'
sys.path[:0]=[str(STUDY/'DVLM-Repetition'),str(STUDY/'PR3')]
from records import MASK,EOT,read,sha,append,save,validate_path
from generate import Admission,setup,selection,measurement
import runtime_e8
from observe import js_log
from length_worker import generate as qa_generate
import torch

spec=spec_from_file_location('exp12_pr3_worker',STUDY/'PR3/worker.py')
worker=module_from_spec(spec)
spec.loader.exec_module(worker)
BEngine=worker.BEngine

def verify(case):
    import json,hashlib
    path=Path(case['source_path'])
    assert sha(path)==case['trace_sha']
    native=validate_path(read(path))
    assert native['image_sha256']==case['image_sha']==sha(ROOT/'images'/case['image_row']['image'])
    before=native['trace'][case['frame_index']]['before']
    assert before==case['before']
    assert hashlib.sha256(json.dumps(before,separators=(',',':')).encode()).hexdigest()==case['state_sha']
    assert all(case['block_start']<=j<case['block_end'] for span in case['positions'].values() for j in span)
    sets=[{j for j in case['positions'][k] if before[j]!=MASK} for k in ('B','C','D')]
    assert sets[0] and sets[0]<sets[1]<sets[2]
    assert [sorted(x) for x in sets]==[case['remasked'][k] for k in ('B','C','D')]
    assert case['active_masks']+len(sets[2])<=case['block_budget']
    assert set(case['reference_positions']).isdisjoint(sets[2])
    assert all(before[j] not in (MASK,EOT) for j in case['reference_positions'])
    return native

class NativeParityError(Exception):
    def __init__(self, nfe, reason):
        super().__init__(reason)
        self.nfe=nfe

@torch.inference_mode()
def run_state(model,tok,embedding,case,native,arm,*,positions=(),suppressed=(),anchor=None,probe=None,reuse_suffix=True):
    original=case['before'];state=original.copy()
    positions=list(positions);suppressed=list(suppressed)
    revoked=[j for j in positions if state[j]!=MASK]
    if arm in ('B','C','D','E','Oracle'):
        scope=case['oracle']['scope'] if arm=='Oracle' else 'B' if arm=='E' else arm
        expected=case['remasked'][scope]
        assert revoked==expected
    for j in revoked:state[j]=MASK
    assert all(original[j] not in (MASK,EOT) and j not in positions for j in suppressed)
    if anchor:
        anchor_positions,anchor_ids=anchor
        assert len(anchor_positions)==len(anchor_ids)>0
        assert all(j in positions and state[j]==MASK and t not in (MASK,EOT) for j,t in zip(anchor_positions,anchor_ids))
        for j,t in zip(anchor_positions,anchor_ids,strict=True):state[j]=t
    engine=BEngine(model,embedding)
    start=perf_counter();traces=[];dist=None;stats=None;budget=case['remaining_nfe']
    physical=0
    reused=0
    archived=native['trace']
    archive_used={}
    archive_index={}
    for idx,frame in enumerate(archived):
        block=frame['block_start']
        archive_used[idx]=sum(x['block_start']==block for x in archived[:idx])
        archive_index[(block,tuple(frame['before']))]=idx
    torch.cuda.reset_peak_memory_stats()
    for lo in range(case['block_start'],256,32):
        used=case['used_in_active_block'] if lo==case['block_start'] else 0
        while used<32 and len(traces)<budget:
            stop=state.index(EOT) if EOT in state else 256
            eligible=[j for j in range(lo,min(lo+32,stop)) if state[j]==MASK]
            if not eligible:break
            suppress_now=suppressed if lo==case['block_start'] else ()
            prior_idx=archive_index.get((lo,tuple(state)))
            if reuse_suffix and physical and not suppress_now and prior_idx is not None:
                tail=archived[prior_idx:]
                same_block_n=sum(x['block_start']==lo for x in tail)
                if len(traces)+len(tail)<=budget and used+same_block_n<=32:
                    traces.extend(dict(block_start=x['block_start'],writes=x['writes'],fallback=x['fallback'],
                                       source='VERIFIED_EXACT_STATE_ARCHIVE') for x in tail)
                    state=tail[-1]['after'].copy()
                    reused=len(tail)
                    break
            # The published token state and write eligibility retain the reference.
            model_state=state.copy()
            for j in suppress_now:model_state[j]=MASK
            top,prob,logs,confidence=engine.predict(model_state,'frozen_state')
            physical+=1
            if not traces and probe:
                q,t=probe
                p=logs[q,t]
                stats=dict(query=q,token_ids=t,logp=p.tolist(),rank=(logs[q]>p[:,None]).sum(-1).add(1).tolist())
                dist=logs[q].cpu()
            score=confidence.new_full((256,),-torch.inf)
            score[eligible]=confidence[eligible]
            selected,fallback=selection(score,top,state,.90)
            js=selected.nonzero().flatten().tolist()
            ids=top[js].tolist()
            if arm=='A':
                expected=archived[case['frame_index']+len(traces)]
                matched=(expected['before']==state and expected['block_start']==lo
                         and all(top[j].item()==expected['virtual'][j] for j,t in enumerate(state) if t==MASK)
                         and list(map(list,zip(js,ids)))==expected['writes'] and fallback==expected['fallback']
                         and all(abs(x-y)<1e-5 for x,y in zip(confidence[js].tolist(),expected['commit_probabilities'],strict=True)))
                if not matched:raise NativeParityError(physical,f'Archived prediction/write mismatch at F{expected["forward"]}')
            for j,t in zip(js,ids,strict=True):state[j]=t
            traces.append(dict(block_start=lo,writes=list(map(list,zip(js,ids))),fallback=fallback,source='FORWARD'))
            del top,prob,logs,confidence,score,selected
            used+=1
        stop=state.index(EOT) if EOT in state else 256
        if reused or MASK not in state[:stop] or lo>=stop or MASK in state[lo:min(stop,lo+32)]:break
    torch.cuda.synchronize()
    ids=state[:stop]
    if arm=='A' and (ids!=native['ids'] or state!=archived[-1]['after'] or len(traces)!=case['archive_remaining_nfe']):
        raise NativeParityError(physical,'Archived termination or NFE differs')
    raw_native=archived[-1]['after']
    ref=case['positions']['B'] if arm=='A' else positions
    forced=set(anchor[0]) if anchor else set()
    unforced=[j for j in ref if j not in forced]
    changed=[j for j,(a,b) in enumerate(zip(state,raw_native,strict=True)) if a!=b]
    assert all(original[j]==MASK or j in revoked for j in changed)
    return dict(image_id=case['image_id'],frame=case['frame'],arm=arm,
                status='MEASURED' if MASK not in ids else 'BUDGET_INCOMPLETE',
                nfe=physical,logical_nfe=len(traces),reused_suffix_forwards=reused,budget=budget,commits=sum(len(t['writes']) for t in traces),
                mask_count=ids.count(MASK),span_complete=all(j<stop and state[j]!=MASK for j in ref),
                full_complete=MASK not in ids,id_recovery_n=sum(state[j]==raw_native[j] and j<stop for j in unforced),
                id_recovery_den=len(unforced),requested=ref,revoked=revoked,suppressed=suppressed,forced=anchor,
                changed_positions=changed,trace=traces,raw_ids=state,ids=ids,eot=stop,
                text=tok.decode(ids,skip_special_tokens=True),
                target_text=tok.decode([state[j] for j in ref],skip_special_tokens=False),
                prefill_count=0,latency=perf_counter()-start,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                probe=stats),dist
