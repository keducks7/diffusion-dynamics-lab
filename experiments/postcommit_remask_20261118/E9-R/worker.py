"""Run sealed fixed-state T2M, real holding, suffix anchors and early controls."""
import hashlib
import json
import math
from collections import Counter,OrderedDict
from pathlib import Path
import re
import time

import torch
from runtime_e8 import BASE,load,prefill
from ebr_runtime import EOS,MASK,BANNED,tensor_sha,canonical_sha,digest,visibility
from tokenizers import Tokenizer
from prediction import detect,signature
from soft import local_occurrences,lexical
from e1 import WORD,FUNCTION
from legacy import VIEW
from repair_core_executed import full_forward_isolation

OUT=Path.cwd()/'run'
POLICY=dict(phrase_range_words=[4,8],minimum_content_words=2,local_token_window_max=16)

def save(name,data):
    p=OUT/name
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')))
    tmp.replace(p)

class Ineligible(Exception):
    pass

class Engine:
    def __init__(self, model, prompt, geometry, tok, state):
        self.model=model
        self.prompt=prompt
        self.g0=int(prompt.shape[1])
        self.geometry=dict(g0=self.g0,length=self.g0+128,
            vision=(geometry['vision_start'],geometry['vision_end']))
        self.tk=Tokenizer.from_file(str(VIEW/'tokenizer.json'))
        self.special={i for i,z in self.tk.get_added_tokens_decoder().items() if z.special}|{MASK,EOS,*BANNED}
        self.edit_special=set(tok.all_special_ids)|{MASK,EOS,*BANNED}
        assert sorted(self.edit_special)==state['e5e_validation']['continuation_special_ids']
        self.source=state
        self.real=Counter()
        self.now=Counter()
        self.elapsed=Counter()
        self.memo=OrderedDict()
        self.pinned={}
        self.natives={}
        self.initial_candidates=[]
        self.diags=[]
        self.attention=[]
        self.recovery=[]
        self.lifecycle=[]

    def reset_cache(self):
        self.memo.clear()
        self.pinned.clear()
        torch.cuda.empty_cache()

    def forward(self,before,category,pin=False,observe=(),force=False):
        assert len(before)==128 and before[127]==EOS and EOS not in before[:127]
        key=tuple(before)
        if not force and not observe:
            if key in self.pinned:
                self.now[category]+=1
                return self.pinned[key].to(self.prompt.device),[],False
            if key in self.memo:
                self.memo.move_to_end(key)
                self.now[category]+=1
                return self.memo[key].to(self.prompt.device),[],False
        ids=torch.tensor([before],device=self.prompt.device)
        x=torch.cat((self.prompt,self.model.model.embed_tokens(ids)),1)
        mask_emb=self.model.model.embed_tokens(torch.tensor([MASK],device=x.device))
        assert torch.equal(torch.all(torch.abs(x[0,self.g0:]-mask_emb)<1e-5,dim=-1),ids[0].eq(MASK))
        from contextlib import nullcontext
        obs=visibility(sorted(observe),(),(),self.geometry) if observe else nullcontext(([],[]))
        torch.cuda.synchronize()
        start=time.perf_counter()
        with obs as (attn,_) ,torch.autocast('cuda',dtype=torch.float16):
            h=self.model.model(inputs_embeds=x,output_hidden_states=False)[0]
            r=self.model.lm_head(h)[0,self.g0:].clone()
        torch.cuda.synchronize()
        self.real[category]+=1
        self.elapsed[category]+=time.perf_counter()-start
        if not force:
            if pin:self.pinned[key]=r.cpu()
            else:
                self.memo[key]=r.cpu()
                if len(self.memo)>12:self.memo.popitem(last=False)
        return r,attn,True

    def distribution(self,raw,before,native=False):
        x=raw.float()
        mask=torch.tensor(before,device=x.device).eq(MASK)
        for k in BANNED if native else self.edit_special:
            x[mask,k]=-torch.inf
        lp=x.double().log_softmax(-1)
        pp=lp.exp()
        top=x.argmax(-1)
        conf=pp.gather(1,top[:,None]).squeeze(1)
        return x,lp,pp,top,conf

    def pick(self,before,dist,quota,excluded=(),anchor=None):
        _,_,_,top,conf=dist
        eligible=torch.tensor([v==MASK and i not in excluded and i!=anchor and i<127
                               for i,v in enumerate(before)],device=top.device)
        allowed=int(eligible.sum())+int(anchor is not None)
        if allowed<quota:
            raise Ineligible(f'quota {quota} exceeds eligible {allowed}')
        scores=conf.new_full((self.g0+128,),-torch.inf)
        scores[self.g0:]=conf.masked_fill(~eligible,-torch.inf)
        p=(scores.topk(quota-int(anchor is not None)).indices-self.g0).tolist()
        if anchor is not None:
            if anchor in excluded or before[anchor]!=MASK:
                raise Ineligible('forced anchor is not an eligible MASK')
            p.append(anchor)
        p.sort()
        chosen=top[p].tolist()
        if any(x in self.edit_special for x in chosen):
            raise Ineligible('native proposal is an invalid continuation ID')
        return p,chosen,conf[p].tolist()

    def branch(self,name,initial,remask,reference,watch,quota,t,hold,category,force_at=None,exclusion_first=(),anchor=None,verify_exposure=False):
        start=time.perf_counter()
        x=initial.copy()
        historical={p:initial[p] for p in remask}
        for p in remask:
            assert p<127 and initial[p] not in self.edit_special
            x[p]=MASK
        capacity=x.count(MASK)
        assert sum(quota)==capacity
        qstatus=[]
        # Simulate the fixed hold releases and the early first-step exclusion.
        # Protected target entries remain outside the eligible pool while held.
        remaining=capacity
        for idx,q in enumerate(quota):
            n_ex=len(set(watch if idx<hold else ())|set(exclusion_first if idx==0 else ()))
            if idx>=hold and idx>0:n_ex=0
            if remaining-n_ex<q:
                return dict(name=name,status='NOT_RUN_quota_infeasible',quota=quota,hold=hold,
                            trace=[],remask=remask,invalid_step=t+idx,remaining=remaining,excluded=n_ex,budget=category)
            qstatus.append([t+idx,remaining,n_ex,q])
            remaining-=q
        assert remaining==0
        frames=[]
        used=0
        try:
            for idx,q in enumerate(quota):
                step=t+idx
                raw,_,spent=self.forward(x,category,pin=(idx==0))
                used+=spent
                dist=self.distribution(raw,x)
                exclude=set(watch if idx<hold else ())|set(exclusion_first if idx==0 else ())
                candidate=anchor if (force_at is None and idx==0) or idx==force_at else None
                active_watch=[p for p in watch if x[p]==MASK]
                rows=self.target_stats(dist,x,active_watch,historical,step)
                p,ids,probs=self.pick(x,dist,q,exclude,anchor=candidate)
                after=x.copy()
                for k,v in zip(p,ids,strict=True):
                    assert after[k]==MASK
                    after[k]=v
                f=dict(forward=step,before=x,after=after,quota=q,positions=p,ids=ids,probabilities=probs,diagnostics=rows,
                    watch_mask_before=active_watch,watch_mask_after=[i for i in watch if after[i]==MASK],held=sorted(exclude),
                    context_writes=[dict(position=k,id=v) for k,v in zip(p,ids,strict=True) if k not in watch],
                    forced_anchor=dict(position=candidate,id=after[candidate]) if candidate is not None else None,
                    same_position_risk=self.same_risk(dist,x,watch,reference),
                    actual_new_forward=bool(spent))
                frames.append(f)
                assert after.count(MASK)==x.count(MASK)-q and after[-1]==EOS
                x=after
        except Ineligible as error:
            return dict(name=name,status='INELIGIBLE',reason=str(error),trace=frames,remask=remask,hold=hold,budget=category)
        assert MASK not in x and x[-1]==EOS
        exposure=(len(frames[1]['watch_mask_before']) if len(frames)>1 and anchor is not None else None)
        return dict(name=name,status='MEASURED' if not verify_exposure or exposure else 'MEASURED_NO_ACTIVE_EXPOSURE',
                    hold=hold,trace=frames,remask=remask,budget=category,anchor=anchor,
                    next_forward_active_target=exposure,logical_remaining_forwards=len(frames),
                    logical_nfe=32 if category!='extra_revision' else 36,real_new_forward_calls=used,
                    seconds=time.perf_counter()-start,final_ids=x,remasked_prior_ids=historical,
                    total_quotas=sum(quota),quota_simulation=qstatus)

    def target_stats(self,dist,state,indices,old,step):
        x,lp,pp,top,conf=dist
        out=[]
        for p in indices:
            assert state[p]==MASK
            t=x[p].topk(5)
            id=old.get(p)
            log=lp[p]
            prob=pp[p]
            out.append(dict(pos=p,step=step,original_id=id,original_probability=float(prob[id]) if id is not None else None,
                 original_rank=int((x[p]>x[p,id]).sum())+1 if id is not None else None,
                 top1=int(top[p]),top1_p=float(conf[p]),top5_ids=t.indices.tolist(),
                 top5_p=prob[t.indices].tolist(),margin=float(t.values[0]-t.values[1]),
                 entropy=float(-(prob*torch.where(log.isfinite(),log,0.)).sum())))
        return out

    def same_risk(self,dist,state,span,ref):
        _,_,_,top,_=dist
        if not span or not ref or len(ref)!=len(span):return None
        current=[int(top[p]) if state[p]==MASK else state[p] for p in span]
        reference=[state[p] for p in ref]
        left=self.tk.decode(current,skip_special_tokens=False)
        right=self.tk.decode(reference,skip_special_tokens=False)
        words=lambda s:re.findall(WORD,s.casefold())
        return dict(raw_equal=current==reference,provisional_word_equal=words(left)==words(right),
                    provisional_ids=current,reference_ids=reference)

    def revoke(self,x,positions):
        z=x.copy()
        for p in positions:
            assert z[p] not in self.special
            z[p]=MASK
        return z

    def anchor_candidates(self,label,state,dist,span,reference,old,excluded=(),internal=False):
        _,_,_,top,conf=dist
        z=[int(top[p]) if v==MASK and int(top[p]) not in self.special else v for p,v in enumerate(state)]
        _,_,_,proved=local_occurrences(z,POLICY)
        complete_single={p for g in lexical(z) for w,ps,_ in g if len(ps)==1 for p in ps}
        w0={x.casefold() for x in re.findall(WORD,self.tk.decode([old[p] for p in span if old[p]!=MASK],skip_special_tokens=False))}
        w1={x.casefold() for x in re.findall(WORD,self.tk.decode([state[p] for p in reference if state[p]!=MASK],skip_special_tokens=False))}
        rep=set()
        for view in (state,z):
            for e in detect(self.tk,view,self.special)[0]:
                rep.update(e['first']+e['second'])
        coords=span[len(span)//2:] if internal else list(range(max(span)+1,127))
        rows=[]
        for p in coords:
            v=int(top[p])
            w=self.tk.decode([v],skip_special_tokens=False).strip().casefold()
            complete=p in complete_single
            scope=p in proved
            atomic=bool(re.fullmatch(WORD,w))
            source=sorted({state[i] for i in (p-1,p+1) if 0<=i<127 and state[i]!=MASK})
            why=[]
            if state[p]!=MASK:why.append('not_masked')
            if v in self.special:why.append('special')
            if not atomic:why.append('not_lexical_word_token')
            if p in excluded:why.append('currently_excluded')
            if p in rep:why.append('in_current_committed_or_predicted_repeat')
            if v in source:why.append('equals_adjacent_visible_id')
            if w in w0 and w in w1:why.append('present_in_both_observed_copies')
            if internal and (not complete or w in FUNCTION or v==old[p]):why.append('internal_requires_new_complete_content_word')
            rows.append(dict(label=label,position=p,token_id=v,word=w,confidence=float(conf[p]),
                   whole_word_verified=complete,boundary_position_verified=scope,content_word=atomic and w not in FUNCTION,
                   eligible=not why,reason=why,internal=internal))
        eligible=[a for a in rows if a['eligible']]
        ranked=sorted(eligible,key=lambda a:(not a['whole_word_verified'],not a['content_word'],not a['boundary_position_verified'],
                          -a['confidence'],a['position']))
        primary=ranked[0] if ranked else None
        normal=None
        if primary and not internal:
            pool=[a for a in eligible[::] if a['position']!=primary['position']]
            normal=min(pool,key=lambda a:(a['token_id']==primary['token_id'],
                         a['whole_word_verified']!=primary['whole_word_verified'],
                         abs(a['confidence']-primary['confidence']),abs(a['position']-primary['position']),a['position']),default=None)
        for a in rows:
            a['selection']='external_or_internal' if a is primary else 'matched' if a is normal else None
        self.initial_candidates.extend(rows)
        return primary,normal

    def anchor_diagnostics(self,state,watch,ref,selected,matched,old):
        raw,attn,_=self.forward(state,'offline_anchor_probes',observe=watch)
        base=self.distribution(raw,state)
        ref_set=set(ref)
        def attend(phase,obs,p):
            for r in obs:
                mass=r['prob']
                va,vb=self.geometry['vision']
                row=dict(condition=phase,query=r['pos'],layer=r['layer'])
                for n,idx in [('image',list(range(va,vb))),('reference',[self.g0+i for i in sorted(ref_set)]),
                              ('anchor',[self.g0+p] if p is not None else [])]:
                    row[n+'_keys']=len(idx)
                    row[n+'_mean_head_mass']=float(mass[:,idx].sum(-1).mean()) if idx else None
                self.attention.append(row)
        attend('anchor_free',attn,None)
        for title,item in [('native_anchor',selected),('matched_anchor',matched)]:
            if item is None:continue
            p=item['position']
            x=state.copy()
            x[p]=item['token_id']
            raw,attn,_=self.forward(x,'offline_anchor_probes',observe=watch)
            d=self.distribution(raw,x)
            attend(title,attn,p)
            k0=self.target_stats(base,state,watch,old,0)
            k1=self.target_stats(d,x,watch,old,0)
            probs0,probs1=base[2],d[2]
            for before,after in zip(k0,k1,strict=True):
                i=before['pos']
                a,b=base[1][i],d[1][i]
                m=torch.logaddexp(a,b)-math.log(2)
                js=float(((probs0[i]*torch.where(a.isfinite(),a-m,0.)+
                           probs1[i]*torch.where(b.isfinite(),b-m,0.))*0.5).sum())
                assert -1e-10<=js<=0.694
                self.diags.append(dict(condition=title,position=i,anchor_position=p,anchor_id=x[p],
                    anchor_word=item['word'],same_reference=all(x[i]==state[i] for i in ref),
                    fixed_other_tokens_sha256=canonical_sha(state),modified_state_sha256=canonical_sha(x),
                    old_p_before=before['original_probability'],old_p_after=after['original_probability'],
                    top1_before=before['top1'],top1_after=after['top1'],top1_flip=before['top1']!=after['top1'],
                    top5_before=before['top5_ids'],top5_after=after['top5_ids'],
                    top2_before=before['top5_ids'][:2],top2_after=after['top5_ids'][:2],
                    entropy_before=before['entropy'],entropy_after=after['entropy'],js_nats=max(0.,js)))
        # Retain the whole predicted span, rather than infer results from a single position.
        return dict(anchor_free=self.target_stats(base,state,watch,old,0),
                    selected=selected,matched=matched,causal_mask_modified=False)

    def verify_native(self):
        s=self.source
        torch.cuda.synchronize()
        start=time.perf_counter()
        scores=[]
        forecasts={}
        persisted={}
        for f in s['trace'][s['earliest_native']-1:]:
            t=f['forward']
            before=f['before']
            assert persisted.get(t-1,before)==before
            raw,_,_=self.forward(before,'native_qualification')
            d=self.distribution(raw,before,native=True)
            p,ids,ps=self.pick(before,d,4)
            after=before.copy()
            for i,id in zip(p,ids,strict=True):after[i]=id
            exact=(p==f['positions'] and ids==f['proposed'] and after==f['after'])
            scores.append(dict(forward=t,exact_state_and_commit=exact,commit_positions=p,commit_ids=ids,
               max_abs_archive_probability_difference=max(abs(a-b) for a,b in zip(ps,f['confidence'],strict=True)),
               input_state_sha256=canonical_sha(before),output_state_sha256=canonical_sha(after)))
            if not exact:
                save(s['case']+'_validation.json',dict(status='NOT_RUN_native_gate_failed',scores=scores))
                raise Ineligible(f'native gate mismatch at {t}')
            persisted[t]=after
            if any(x['f']==t for x in s['early']):
                forecasts[t]=d[3].tolist()
                self.pinned[tuple(before)]=raw.cpu()
        v=dict(status='passed',first=s['earliest_native'],last=32,
               actual_native_diagnostic_forwards=len(scores),elapsed=time.perf_counter()-start,
               final_ids_exact=persisted[32]==s['original_ids'],raw_eos=persisted[32].index(EOS),
               native_remaining=[x['remaining'] for x in s['stages']],
               historical_threshold='Existing exact archive state and chosen ID equality. As in E7 record probability differences without numeric widening.',
               direct_archive=s['archive_trace_sha256'],scores=scores,early_trigger_runtime_top1=forecasts)
        assert v['final_ids_exact'] and v['raw_eos']==127
        for e in s['early']:
            t=e['f']
            f=s['trace'][t-1]
            assert canonical_sha(f['before'])==e['state_sha256']
            assert [forecasts[t][i] for i in f['positions']]==f['proposed']
            if e['words'] is not None:
                obs=forecasts[t]
                view=[obs[p] if v0==MASK and obs[p] not in self.special else v0 for p,v0 in enumerate(f['before'])]
                found=local_occurrences(view,POLICY)[0]
                event=found.get(tuple(e['words']),{})
                v.setdefault('early_token_boundary_gate',{})[t]=(tuple(e['first']) in event and tuple(e['second']) in event)
            else:
                prospective=f['after']
                before=f['before']
                new={signature(q) for q in detect(self.tk,prospective,self.special)[0]}-{signature(q) for q in detect(self.tk,before,self.special)[0]}
                v.setdefault('early_token_boundary_gate',{})[t]=any(k[0]=='Partial_R3' and list(k[2])==e['forming']
                        and list(k[3])==e['reference'] for k in new)
        self.natives=v
        save(s['case']+'_validation.json',v)
        return v

    def run_full(self):
        s=self.source
        a,b=s['stages']
        result=[]
        for spec in (a,b):
            initial=spec['after']
            assert canonical_sha(initial)==spec['sha256']
            span=spec['span']
            n=spec['quotas']['quotas']
            label=spec['stage']
            category='extra_revision' if spec['remaining']==0 else 'native_budget_branches'
            k=spec['matching']['normal']
            for name,p in [(label,span),(label+'_normal',k['positions'] if k else None)]:
                if p is None:
                    obj=dict(name=name,status='NOT_RUN_no_same_K_control',remask=[],budget=category,trace=[])
                else:
                    obj=self.branch(name,initial,p,spec['reference'] if p==span else [],p,n,spec['forward']+1,0,category)
                result.append(obj)
                print(s['case'],name,obj['status'],flush=True)
        save(s['case']+'_R1.json',result)
        return result

    def run_hold(self):
        a=self.source['stages'][0]
        x=self.revoke(a['after'],a['span'])
        pr,_,_=self.forward(x,'native_budget_branches',pin=True)
        # The cached tensor came from the actual first full-remask Forward.
        ident,_,_=self.forward(x,'identity_diagnostic',force=True)
        identity=dict(input_sha256=canonical_sha(x),equal_raw_logits=bool(torch.equal(pr,ident)),
                      max_abs_raw_logit_gap=float((pr.float()-ident.float()).abs().max()),
                      reference_sha256=tensor_sha(pr),repeated_sha256=tensor_sha(ident),extra_diagnostic_forwards=1)
        r=[]
        for h in (1,3):
            z=self.branch(f'hold_{h}',a['after'],a['span'],a['reference'],a['span'],a['quotas']['quotas'],
                          a['forward']+1,h,'native_budget_branches')
            r.append(z)
            print(self.source['case'],z['name'],z['status'],flush=True)
        save(self.source['case']+'_R2.json',dict(identity=identity,branches=r))
        return r

    def run_anchor_and_combinations(self):
        a=self.source['stages'][0]
        x=self.revoke(a['after'],a['span'])
        suffix=[p for p in range(max(a['span'])+1,127) if x[p]==MASK]
        result=[]
        diag={}
        if not suffix:
            stat=['external_minwait','external_H3','matched_H3','internal_minwait']
            result.extend(dict(name=n,status='NO_LEGAL_ANCHOR',trace=[],budget='native_budget_branches',
                               reason='No MASK after end of frozen span',remask=a['span']) for n in stat)
        else:
            raw,_,_=self.forward(x,'native_budget_branches',pin=True)
            selected,matched=self.anchor_candidates('late_external',x,self.distribution(raw,x),a['span'],a['reference'],a['after'])
            if selected:
                d=self.anchor_diagnostics(x,a['span'],a['reference'],selected,matched,{p:a['after'][p] for p in a['span']})
                diag=d
            for name,h,choice in [('external_minwait',1,selected),('external_H3',3,selected),('matched_H3',3,matched)]:
                if choice:
                    r=self.branch(name,a['after'],a['span'],a['reference'],a['span'],a['quotas']['quotas'],
                        a['forward']+1,h,'native_budget_branches',anchor=choice['position'],verify_exposure=True)
                else:
                    r=dict(name=name,status='NO_LEGAL_ANCHOR',trace=[],budget='native_budget_branches',remask=a['span'])
                result.append(r)
            if selected and any(z['status']=='MEASURED' for z in result):
                internal,_=self.anchor_candidates('late_internal',x,self.distribution(raw,x),a['span'],a['reference'],a['after'],internal=True)
                if internal:
                    # Hold the rest of the span one step, leaving only the
                    # selected internal anchor eligible for the first write.
                    q=internal['position']
                    while_wait=[p for p in a['span'] if p!=q]
                    r=self.branch('internal_minwait',a['after'],a['span'],a['reference'],a['span'],a['quotas']['quotas'],
                        a['forward']+1,0,'native_budget_branches',exclusion_first=while_wait,anchor=q,verify_exposure=True)
                else:
                    r=dict(name='internal_minwait',status='NO_LEGAL_ANCHOR',trace=[],budget='native_budget_branches',remask=a['span'])
            else:
                r=dict(name='internal_minwait',status='NOT_RUN_external_not_measured',trace=[],budget='native_budget_branches',remask=a['span'])
            result.append(r)
        save(self.source['case']+'_R3_R5.json',dict(branches=result,counterfactual=diag,
                 candidates=self.initial_candidates,comparisons=self.diags,attention=self.attention,
                 first_state_sha256=canonical_sha(x),suffix_initial_masks=suffix))
        print(self.source['case'],'anchor',[(v['name'],v['status']) for v in result],flush=True)

    def run_early(self):
        s=self.source
        for e in s['early']:
            f=e['f']
            k=e['remask']
            ref=e['reference']
            scope=e['forming']
            pending=e['pending']
            base=s['trace'][f-1]['before']
            safe=self.natives['early_token_boundary_gate'][f]
            pairs=[]
            if safe:
                x=self.revoke(base,k)
                quota=e['mask_plan']['quotas']
                raw,_,_=self.forward(x,'native_budget_branches',pin=True)
                # Anchor and non-anchor arms use the same rule at their own
                # corresponding available first input, before any branch updates.
                known=x.count(MASK)>0 and any(x[i]==MASK for i in range(max(scope)+1,127))
                chosen,_=self.anchor_candidates(f'early_F{f}_T2M',x,self.distribution(raw,x),scope,ref,base) if known else (None,None)
                if chosen and not k:
                    anchor_only=chosen  # same tensor, same ranking. Avoid duplicate pool.
                elif any(base[i]==MASK for i in range(max(scope)+1,127)):
                    original,_,_=self.forward(base,'native_budget_branches',pin=True)
                    anchor_only,_=self.anchor_candidates(f'early_F{f}_anchor_only',base,self.distribution(original,base),
                                                         scope,ref,base)
                else:
                    anchor_only=None
                for label,h,anchor,anchored in [('early_full',0,None,False),('early_hold',3,None,False),
                                     ('early_external',1,chosen,True),('early_hold_external',3,chosen,True),
                                     ('anchor_only',0,anchor_only,True)]:
                    if anchored and not anchor:
                        pairs.append(dict(name=label,status='NO_LEGAL_ANCHOR',trace=[],budget='native_budget_branches',remask=[] if label=='anchor_only' else k))
                        continue
                    no_t2m=label=='anchor_only'
                    cut=[] if no_t2m else k
                    order=[4]*(33-f) if no_t2m else quota
                    assert sum(order)==base.count(MASK)+len(cut)
                    branch=self.branch(label,base,cut,ref,scope,order,f,h,'native_budget_branches',
                        exclusion_first=[] if no_t2m else pending,
                        anchor=anchor['position'] if anchor else None,verify_exposure=anchored)
                    branch['uses_only_deferral']=not cut and not no_t2m
                    branch['first_commit_deferral']=[] if no_t2m else pending
                    pairs.append(branch)
            else:
                pairs.append(dict(name='native_qualification',status='NOT_RUN_live_risk_mismatch',trace=[]))
            c=[a for a in self.initial_candidates if a['label'].startswith(f'early_F{f}_')]
            save(f"{s['case']}_R4_F{f}.json",dict(early=e,live_gate=safe,branches=pairs,candidates=c))
            print(s['case'],'early',f,[(v['name'],v['status']) for v in pairs],flush=True)

@torch.inference_mode()
def main():
    OUT.mkdir(exist_ok=False)
    plan=json.loads((BASE/'plan.json').read_text())
    assert digest(BASE/'plan.json')==json.loads((BASE/'seal.json').read_text())['plan_sha256']
    tok,m,proc=load(plan)
    engines=[]
    try:
        with full_forward_isolation(m):
            for s in plan['states']:
                p,g=prefill(m,tok,proc,s)
                assert g['g0']==s['expanded_prompt_tokens']
                assert g['prompt_embedding_sha256']==s['e5e_validation']['prompt_image_embedding_sha256']
                contiguous=torch.arange(s['expanded_prompt_tokens']+128,device=p.device)[None]
                assert tensor_sha(contiguous)==s['e5e_validation']['absolute_position_ids_sha256']
                e=Engine(m,p,g,tok,s)
                engines.append(e)
                try:
                    e.verify_native()
                except Ineligible:
                    continue
                save(s['case']+'_geometry.json',g)
            for e in engines:
                if not e.natives:continue
                e.run_full()
            for e in engines:
                if not e.natives:continue
                e.run_hold()
            for e in engines:
                if not e.natives:continue
                e.run_anchor_and_combinations()
            for e in engines:
                if not e.natives:continue
                e.run_early()
        save('complete.json',dict(cases={e.source['case']:dict(native_gate_passed=bool(e.natives),
                    forwards=dict(e.real),cache_hits=dict(e.now),elapsed_gpu_synchronized=dict(e.elapsed)) for e in engines},
                    peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                    actual_total_forwards=sum(sum(x.real.values()) for x in engines)))
    except Exception as exc:
        save('failed.json',dict(error=repr(exc),counts={e.source['case']:dict(e.real) for e in engines}))
        raise

if __name__=='__main__':main()
