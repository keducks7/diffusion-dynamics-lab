"""Fixed-frame commitment counterfactuals with shared first Forward."""
import inspect
import json
import math
import os
from pathlib import Path
import time

import torch
from transformers import __version__ as transformers_version

from block_worker import image_inputs
from ebr_runtime import (BANNED, COUNTS, EOS, MASK, VIEW, Tokenizer, canonical_sha, digest,
                         load_pretrained_model, save, tensor_sha)
from prediction import detect, signature
from repair_core_executed import full_forward_isolation

HERE=Path(__file__).resolve().parent
OUT=HERE/'run'


def filled(ids,positions,top):
    out=ids.copy()
    for p in positions:
        assert ids[p]==MASK and 0<=p<127
        out[p]=top[p]
    return out


def new_events(tk,special,before,after):
    old,bad0=detect(tk,before,special)
    new,bad1=detect(tk,after,special)
    keys={signature(x) for x in old}
    return [e for e in new if signature(e) not in keys],[bad0,bad1]


class Runner:
    def __init__(self,model,prompt,row,tok,detector_special,continuation_special):
        self.model=model
        self.prompt=prompt
        self.row=row
        self.tok=tok
        self.detector_special=detector_special
        self.continuation_special=continuation_special
        self.mask_embedding=model.model.embed_tokens(torch.tensor([MASK],device=prompt.device))
        self.t=row['forward']
        self.i=row['i']
        self.j=row['context_j']

    def probabilities(self,logits,masked):
        top=logits.argmax(-1)
        p=logits.double().softmax(-1).gather(1,top[:,None]).squeeze(1)
        return top,p

    def top_positions(self,confidence,masked,n,exclude=None):
        g0=self.row['g0']
        scores=confidence.new_full((g0+128,),-torch.inf)
        scores[g0:g0+127]=confidence[:127].masked_fill(~masked[:127],-torch.inf)
        if exclude is not None:
            scores[g0+exclude]=-torch.inf
        indices=torch.topk(scores,k=n).indices.sort().values
        assert bool(torch.isfinite(scores[indices]).all())
        return (indices-g0).tolist()

    def predict(self,ids,quota,arm,extra_filter=False):
        g0=self.row['g0']
        expected=torch.tensor([ids],device=self.prompt.device)
        embeds=torch.cat((self.prompt,self.model.model.embed_tokens(expected)),dim=1)
        masked=torch.all(torch.abs(embeds[0,g0:]-self.mask_embedding)<1e-5,dim=-1)
        assert torch.equal(masked,expected[0].eq(MASK))
        assert ids.index(EOS)==127 and not masked[127:].any()
        torch.cuda.synchronize()
        start=time.perf_counter()
        with torch.cuda.amp.autocast(enabled=True):
            h=self.model.model(inputs_embeds=embeds,output_hidden_states=False)[0]
            raw=self.model.lm_head(h)[0,g0:].float()
        COUNTS[arm]+=1
        base=raw.clone()
        for token in BANNED:
            base[masked,token]=-torch.inf
        native_top,native_conf=self.probabilities(base,masked)
        assert int(masked.sum())>=quota
        native4=self.top_positions(native_conf,masked,4)
        if extra_filter:
            for token in sorted(self.continuation_special-set(BANNED)):
                base[masked,token]=-torch.inf
            top,confidence=self.probabilities(base,masked)
        else:
            top,confidence=native_top,native_conf
        original=self.top_positions(confidence,masked,quota)
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-start
        return dict(native_top1=native_top.tolist(),native_confidence=native_conf.tolist(),
                    policy_top1=top.tolist(),policy_confidence=confidence.tolist(),
                    native_four_positions=native4,unmodified_positions=original,quota=quota,
                    special_filter='E5E_T2M_pre_EOS' if extra_filter else 'native_four',
                    forward_seconds=elapsed)

    def trace_step(self,forward,before,pred,chosen,remask=None,mask_held=None):
        assert len(set(chosen))==pred['quota'] and all(before[p]==MASK for p in chosen)
        selected=[pred['policy_top1'][p] for p in chosen]
        assert all(v not in self.continuation_special for v in selected)
        original=filled(before,pred['unmodified_positions'],pred['policy_top1'])
        after_commit=filled(before,chosen,pred['policy_top1'])
        after=after_commit.copy()
        if remask is not None:
            assert remask in chosen and after[remask]!=MASK
            after[remask]=MASK
        if mask_held is not None:
            assert before[mask_held]==after[mask_held]==MASK and mask_held not in chosen
        draft,invalid=new_events(self.tok,self.detector_special,before,original)
        changed,invalid_after=new_events(self.tok,self.detector_special,before,after)
        during,invalid_commit=new_events(self.tok,self.detector_special,before,after_commit)
        return dict(forward=forward,before=before,mask_input=[i for i,t in enumerate(before) if t==MASK],
                    positions=chosen,proposed=selected,confidence=[pred['policy_confidence'][p] for p in chosen],
                    after_commit=after_commit,after=after,mask_remaining=after.count(MASK),remask_after_commit=remask,
                    held_through_forward=mask_held,eos=after.index(EOS),i_is_mask=after[self.i]==MASK,
                    j_is_mask=after[self.j]==MASK,d2_original_plan=draft,d2_actual_commit=during,
                    d2_retained_state=changed,roundtrip_invalid=dict(original=invalid,actual=invalid_commit,
                    retained=invalid_after),**pred)

    def continuation(self,frames,ids,arm,first,extra_filter=False,hold=None):
        total_forward=33-first
        if hold is not None and (total_forward<2 or ids[hold]!=MASK):
            return None
        remaining_masks=ids.count(MASK)
        alloc=self.model.get_num_transfer_tokens(torch.tensor([ids],device=self.prompt.device).eq(MASK),
                                                 total_forward)[0].tolist()
        assert sum(alloc)==remaining_masks and min(alloc)>0
        if hold is not None and remaining_masks-1<alloc[0]:
            return None
        for index,quota in enumerate(alloc):
            current=first+index
            pred=self.predict(ids,quota,arm,extra_filter)
            chosen=pred['unmodified_positions']
            held=hold if index==0 else None
            if held is not None:
                assert index==0
                allowed=[p for p,y in enumerate(ids[:127]) if y==MASK and p!=held and
                         pred['policy_top1'][p] not in self.continuation_special]
                if len(allowed)<quota:
                    return None
                if held in chosen:
                    replacement=min((p for p in allowed if p not in chosen),
                                    key=lambda p:(-pred['policy_confidence'][p],p))
                    chosen=sorted([p for p in chosen if p!=held]+[replacement])
            step=self.trace_step(current,ids,pred,chosen,mask_held=held)
            frames.append(step)
            ids=step['after']
        assert len(frames)==33-self.t and ids.count(MASK)==0 and ids.index(EOS)==127
        if hold is not None:
            assert frames[0]['held_through_forward']==hold and frames[1]['before'][hold]==MASK
        return dict(arm=arm,source='new_gpu',final_ids=ids,trace=frames,logical_generation_nfe=32,
                    remaining_nfe=len(frames),first_forward=self.t,
                    new_model_forwards=sum(int(f['forward']!=self.t or arm in ('A_native','E_context_hold')) for f in frames),
                    shared_first_forward=arm in ('B_risk_veto','C_matched_veto','D_target_t2m'),
                    per_forward_seconds=sum(f['forward_seconds'] for f in frames))

    def control(self,live):
        ids=self.row['before']
        i=self.i
        plan=live['unmodified_positions']
        projected=filled(ids,plan,live['policy_top1'])
        events,invalid=new_events(self.tok,self.detector_special,ids,projected)
        triggered=[e for e in events if e['kind']=='Partial_R3' and i in e['first']+e['second']]
        live_plan_ok=plan==self.row['archived_step']['positions'] and (
            [live['policy_top1'][p] for p in plan]==self.row['archived_step']['proposed'])
        hit=i in plan and ids[i]==MASK and bool(triggered)
        participating={p for e in events for p in e['first']+e['second']}
        eligible=[p for p in plan if p!=i and p not in participating and
                  live['policy_top1'][p] not in self.detector_special and ids[p]==MASK]
        confidence=live['policy_confidence']
        match=min(eligible,key=lambda p:(abs(confidence[p]-confidence[i]),abs(p-i),p),default=None)
        pool=[p for p,y in enumerate(ids[:127]) if y==MASK and p not in plan and
              live['policy_top1'][p] not in self.detector_special and math.isfinite(confidence[p])]
        alternate=min(pool,key=lambda p:(-confidence[p],p),default=None)
        return dict(native_first_plan=plan,live_plan_matches_archive=live_plan_ok,
                    online_d2=events,target_d2=triggered,target_triggered=hit,roundtrip_invalid=invalid,
                    matched_eligible=eligible,matched=match,matched_confidence_gap=(abs(confidence[match]-confidence[i])
                                                                               if match is not None else None),
                    matched_position_gap=abs(match-i) if match is not None else None,
                    replacement_available=len(pool),replacement=alternate,
                    target_confidence=confidence[i],
                    matched_confidence=confidence[match] if match is not None else None,
                    replacement_confidence=confidence[alternate] if alternate is not None else None,
                    native_budget=4,raw_probs_source='single live native Forward on frozen x_t')

    def run(self,meta):
        s=self.row
        t=self.t
        pre=s['before']
        source_inputs_sha=canonical_sha(pre)
        assert source_inputs_sha==s['before_sha256'] and pre[self.i]==MASK
        assert pre[self.j] not in self.detector_special
        live=self.predict(pre,4,'A_native')
        control=self.control(live)
        control.update(case=s['case'],target=self.i,context_j=self.j,forward=t,seed=0,
                       state_sha256=source_inputs_sha,logit_support='native_four_special_filter')
        save(OUT/'frozen_controls.json',control)
        native_step=self.trace_step(t,pre,live,live['unmodified_positions'])
        assert native_step['after']==s['after'] and canonical_sha(native_step['after'])==s['after_sha256']
        native=self.continuation([native_step],native_step['after'],'A_native',t+1)
        comparisons=[]
        for fresh,old in zip(native['trace'],s['trace'],strict=True):
            wrong=[k for k in ('forward','before','after','positions','proposed') if fresh[k]!=old[k]]
            delta=max(abs(x-y) for x,y in zip(fresh['confidence'],old['confidence'],strict=True))
            comparisons.append(dict(forward=fresh['forward'],mismatch=wrong,archive_probability_abs_delta=delta))
        passed=not any(r['mismatch'] for r in comparisons) and native['final_ids']==s['original_ids']
        save(OUT/'A_native.json',native)
        save(OUT/'validation.json',dict(**meta,native_replay_passed=passed,native_comparisons=comparisons,
                                        current_same_as_archive=control['live_plan_matches_archive'],
                                        target_d2_triggered=control['target_triggered']))
        assert passed and control['live_plan_matches_archive']
        print(s['case'],'native exact and D2',control['target_triggered'],flush=True)
        done={'A_native':'MEASURED'}
        for arm,remove in (('B_risk_veto',self.i),('C_matched_veto',control['matched']),('D_target_t2m',None)):
            if not control['target_triggered'] or (arm!='D_target_t2m' and
                                                 (remove is None or control['replacement'] is None)):
                done[arm]='NOT_RUN_no_legal_live_trigger_or_control'
                continue
            remask=self.i if arm=='D_target_t2m' else None
            chosen=(live['unmodified_positions'] if remask is not None else
                    sorted([p for p in live['unmodified_positions'] if p!=remove]+[control['replacement']]))
            first=self.trace_step(t,pre,live,chosen,remask)
            if remove is not None:
                assert first['after'][remove]==MASK and first['mask_remaining']==pre.count(MASK)-4
            else:
                assert first['after_commit'][self.i]!=MASK and first['after'][self.i]==MASK
                assert first['mask_remaining']==pre.count(MASK)-3
            result=self.continuation([first],first['after'],arm,t+1,remask is not None)
            assert result and result['trace'][1]['quota']==(5 if remask is not None else 4)
            save(OUT/(arm+'.json'),result)
            done[arm]='MEASURED'
            print(s['case'],arm,flush=True)
        if not all(done.get(arm)=='MEASURED' for arm in ('A_native','B_risk_veto','C_matched_veto','D_target_t2m')):
            return dict(arms=done,f2='NOT_RUN_F1_incomplete',actual_language_model_forwards=sum(COUNTS.values()),counts=dict(COUNTS))
        reference=s['e5e_context_t2m']['branch']
        ctx=pre.copy()
        ctx[self.j]=MASK
        assert ctx==reference['initial_ids'] and reference['j']==self.j
        held=self.continuation([],ctx,'E_context_hold',t,True,self.j)
        if held is None:
            done['E_context_hold']='NOT_RUN_quota_infeasible'
        else:
            rep=reference['trace'][0]
            assert held['trace'][0]['unmodified_positions']==rep['positions']
            assert [held['trace'][0]['policy_top1'][p] for p in rep['positions']]==rep['proposed']
            assert [r['quota'] for r in held['trace']]==reference['quota']
            save(OUT/'E_context_hold.json',held)
            done['E_context_hold']='MEASURED'
        done['E_context_no_hold']='REUSED_EXACT_ARCHIVE'
        print(s['case'],'F2',done['E_context_hold'],flush=True)
        return dict(arms=done,f2=done['E_context_hold'],actual_language_model_forwards=sum(COUNTS.values()),counts=dict(COUNTS))


@torch.inference_mode()
def main():
    OUT.mkdir(exist_ok=True)
    plan=json.loads((HERE/'plan.json').read_bytes())
    assert json.loads((HERE/'seal.json').read_bytes())['plan_sha256']==digest(HERE/'plan.json')
    chosen=(HERE/'case.txt').read_text().strip()
    row=next(s for s in plan['states'] if s['case']==chosen)
    assert torch.cuda.device_count()==1
    torch.manual_seed(plan['policy']['seed'])
    os.environ['LLADA_CONF_GEN_ONLY']='1'
    tok,model,processor,_=load_pretrained_model(str(VIEW),None,'llava_llada',device_map='cuda:0',attn_implementation='sdpa')
    model.eval()
    assert next(model.parameters()).dtype==torch.float16 and model.model.config._attn_implementation=='sdpa'
    assert digest(VIEW/'tokenizer.json')==plan['tokenizer_sha256']
    for name,source in [('live_original_sampler_sha256',inspect.unwrap(model.generate_with_embeds)),
                        ('live_original_forward_sha256',type(model.model))]:
        assert digest(Path(inspect.getfile(source)))==plan['source_lock'][name]
    detector=Tokenizer.from_file(str(VIEW/'tokenizer.json'))
    special={i for i,z in detector.get_added_tokens_decoder().items() if z.special}|{MASK,EOS,*BANNED}
    assert special==set(plan['policy']['risk_detector_special_ids'])
    t2m_special=set(tok.all_special_ids)|{MASK,EOS,*BANNED}
    assert sorted(t2m_special)==row['e5e_validation']['continuation_special_ids']
    prompt,span=image_inputs(model,tok,processor,dict(row,expanded_prompt_tokens=row['g0']))
    previous=row['e5e_validation']
    absolute=tensor_sha(torch.arange(row['g0']+128,device=prompt.device)[None])
    assert previous['absolute_position_ids_sha256']==absolute
    assert previous['prompt_image_embedding_sha256']==tensor_sha(prompt)
    meta=dict(case=chosen,gpu=os.environ['CUDA_VISIBLE_DEVICES'],gpu_name=torch.cuda.get_device_name(),
          torch=torch.__version__,cuda=torch.version.cuda,transformers=transformers_version,
          image_sha256=row['image_sha256'],embedding_sha256=tensor_sha(prompt),absolute_positions_sha256=absolute,
          image_embedding_matches_E5E=True,source_state_sha256=row['before_sha256'],vision_span=span,
          continuation_special_ids=sorted(t2m_special),prior_E5E_validation_sha256=row['e5e_validation_sha'])
    with full_forward_isolation(model):
        r=Runner(model,prompt,row,detector,special,t2m_special).run(meta)
    save(OUT/'complete.json',dict(**r,case=chosen,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20))


if __name__=='__main__':
    try:
        main()
    except Exception as e:
        if OUT.is_dir():save(OUT/'failed.json',dict(error=repr(e),counts=dict(COUNTS)))
        raise
