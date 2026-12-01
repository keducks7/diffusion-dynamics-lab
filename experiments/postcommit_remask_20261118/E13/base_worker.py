"""Execute fixed same-slot diagnostic states, guided generation, and independent spans."""
from collections import Counter, OrderedDict
import hashlib
import json
import math
from pathlib import Path
import time

import torch
from runtime_e8 import BASE,load,prefill
from ebr_runtime import EOS,MASK,BANNED,tensor_sha,canonical_sha,digest
from repair_core_executed import full_forward_isolation

OUT=Path.cwd()/'run'

class Unable(Exception):
    pass

def save(name,value):
    p=OUT/name
    t=p.with_suffix('.tmp')
    t.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,separators=(',',':')))
    t.replace(p)

def js(a,b):
    u=torch.logaddexp(a,b)-math.log(2)
    x=(a.exp()*torch.where(a.isfinite(),a-u,0)+b.exp()*torch.where(b.isfinite(),b-u,0)).sum()*0.5
    assert -1e-10<=float(x)<=math.log(2)+1e-6
    return max(0.,float(x))

class Engine:
    def __init__(self,m,tok,prompt):
        self.m=m
        self.p=prompt
        self.g0=int(prompt.shape[1])
        self.special={*tok.all_special_ids,EOS,MASK,*BANNED}
        self.memo=OrderedDict()
        self.calls=Counter()
        self.shares=Counter()
        self.elapsed=Counter()

    def raw(self,state,group,pin=False):
        L=len(state)
        assert state[-1]==EOS and EOS not in state[:-1]
        key=tuple(state)
        if key in self.memo:
            self.shares[group]+=1
            self.memo.move_to_end(key)
            return self.memo[key].to(self.p.device),False
        t=torch.tensor([state],device=self.p.device)
        embeddings=torch.cat((self.p,self.m.model.embed_tokens(t)),1)
        assert embeddings.shape[1]==self.g0+L
        pattern=self.m.model.embed_tokens(torch.tensor([MASK],device=t.device))
        assert torch.equal(torch.all(torch.abs(embeddings[:,self.g0:]-pattern)<1e-5,dim=-1),t.eq(MASK))
        torch.cuda.synchronize()
        start=time.perf_counter()
        with torch.autocast('cuda',dtype=torch.float16):
            hidden=self.m.model(inputs_embeds=embeddings,output_hidden_states=False)[0]
            raw=self.m.lm_head(hidden)[0,self.g0:].clone()
        torch.cuda.synchronize()
        self.calls[group]+=1
        self.elapsed[group]+=time.perf_counter()-start
        if pin:
            self.memo[key]=raw.cpu()
            if len(self.memo)>8:self.memo.popitem(last=False)
        return raw,True

    def prob(self,raw,state,native=False):
        masked=torch.tensor(state,device=raw.device).eq(MASK)
        fl=raw.float().clone()
        for token in (BANNED if native else self.special):
            fl[masked,token]=-torch.inf
        logp=fl.double().log_softmax(-1)
        top=fl.argmax(-1)
        return logp,top,logp.gather(1,top[:,None]).squeeze(1).exp()

    def propose(self,state,d,q,held=(),forced=None,native=False):
        lp,top,conf=d
        L=len(state)
        exclude=set(held)
        anchor=forced[0] if forced else None
        if forced and (anchor in exclude or state[anchor]!=MASK or forced[1] in self.special):
            raise Unable('forced anchor unavailable')
        eligible=torch.tensor([z==MASK and p not in exclude and p!=anchor and p<L-1
                               for p,z in enumerate(state)],device=top.device)
        if int(eligible.sum())+int(bool(forced))<q:
            raise Unable('quota exceeds eligible MASKs')
        scores=conf.new_full((self.g0+L,),-torch.inf)
        scores[self.g0:]=conf.masked_fill(~eligible,-torch.inf)
        indices=(torch.topk(scores,q-int(bool(forced))).indices-self.g0).tolist()
        if forced:indices.append(anchor)
        indices.sort()
        ids=[forced[1] if p==anchor else int(top[p]) for p in indices]
        if not native and any(v in self.special for v in ids):raise Unable('unexpected special continuation')
        out=state.copy()
        for p,v in zip(indices,ids,strict=True):
            assert out[p]==MASK
            out[p]=v
        assert out.count(MASK)==state.count(MASK)-q and out[-1]==EOS
        return indices,ids,[float(lp[p,v].exp()) for p,v in zip(indices,ids,strict=True)],out

    def detail(self,dist,positions,old):
        lp,top,conf=dist
        out={}
        for p in positions:
            log=lp[p]
            val,i=log.topk(5)
            k=old[p]
            out[p]=dict(position=p,old_id=k,old_probability=float(log[k].exp()),
                        old_rank=int((log>log[k]).sum())+1,top1=int(top[p]),
                        topk_ids=i.tolist(),topk_p=val.exp().tolist(),margin=float(val[0]-val[1]),
                        entropy_nats=float(-(log.exp()*torch.where(log.isfinite(),log,0.)).sum()))
        return out

    def native_d(self,s):
        current=s['base_state']
        rows=[]
        first_mask=current.count(MASK)
        for f in s['advance']:
            assert f['before']==current
            raw,_=self.raw(current,'D_native_gate')
            d=self.prob(raw,current,native=True)
            p,v,c,x=self.propose(current,d,4,native=True)
            same=(p==f['positions'] and v==f['proposed'] and x==f['after'])
            rows.append(dict(forward=f['forward'],exact_commit=same,
                             max_probability_gap=max(abs(a-b) for a,b in zip(c,f['commit_confidence'],strict=True)),
                             state_sha256=canonical_sha(current)))
            if not same:return dict(status='NOT_RUN_native_commit_mismatch',checks=rows)
            current=x
        return dict(status='PASS' if current==s['original_ids'] else 'NOT_RUN_native_final_mismatch',
                    checks=rows,final_ids_exact=current==s['original_ids'],initial_mask=first_mask,remaining=len(rows))

    def run_branch(self,name,state,span,quotas,f,limit,group,hold=False,forced=None):
        first=state.copy()
        old={i:state[i] for i in span}
        for p in span:
            assert state[p] not in self.special
            first[p]=MASK
        assert sum(quotas)==first.count(MASK) and len(quotas)==limit-f+1
        excluded=set(span) if hold else set()
        if forced:excluded.remove(forced[0])
        if first.count(MASK)-len(excluded)<quotas[0]:
            return dict(name=name,status='NOT_RUN_quota',frames=[],quota=quotas)
        x=first
        frames=[]
        t0=time.perf_counter()
        try:
            for i,q in enumerate(quotas):
                true_force=forced if i==0 else None
                raw,spent=self.raw(x,group,pin=(i==0))
                d=self.prob(raw,x)
                positions,rel,probs,after=self.propose(x,d,q,excluded if i==0 else (),true_force)
                tracked=[p for p in span if x[p]==MASK]
                obs=self.detail(d,tracked,old)
                frames.append(dict(forward=f+i,before=x,after=after,positions=positions,ids=rel,
                    probabilities=probs,quota=q,actual_forward=spent,watched=obs,
                    target_active=tracked,known_anchor=true_force,
                    logical_condition='oracle_written_external' if true_force else 'native_ranked_commit'))
                x=after
        except Unable as err:
            return dict(name=name,status='INELIGIBLE',reason=str(err),frames=frames)
        assert MASK not in x and x[-1]==EOS and EOS not in x[:-1]
        if forced:
            assert frames[0]['after'][forced[0]]==forced[1] and set(frames[1]['target_active'])==set(span)-{forced[0]}
        return dict(name=name,status='MEASURED',frames=frames,logical_nfe=limit,remaining_forward=len(quotas),
            scope=span,hold=hold,anchor=forced,final_ids=x,seconds=time.perf_counter()-t0)

def condition(e,panel):
    stage=panel['stage']
    case=panel['case']
    point=panel['position']
    base=panel['base_state']
    masked=panel['initial_masked_state']
    assert canonical_sha(base)==panel['source_state_sha256']
    assert canonical_sha(masked)==panel['before_mask_sha256']
    assert {p for p,(a,b) in enumerate(zip(base,masked,strict=True)) if a!=b}==set(panel['scope'])
    assert all(masked[p]==MASK for p in panel['scope'])
    eligible=[p for p in panel['scope'] if p!=point]
    old={p:base[p] for p in panel['scope']}
    hypotheses={}
    rows=[]
    position_info={}
    state_validation={}
    for arm,id in panel['anchor_ids'].items():
        cur=masked.copy()
        if id is not None:cur[point]=id
        raw,_=e.raw(cur,'B_diagnostic',pin=(arm=='B0'))
        d=e.prob(raw,cur)
        q=e.detail(d,eligible,old)
        if arm=='B0':
            ref=e.detail(d,[point],old)[point]
            if (ref['topk_ids']!=panel['initial_top5_archived']['top5_ids'] or
                abs(ref['old_probability']-panel['initial_top5_archived']['original_probability'])>1e-10):
                return dict(status='NOT_RUN_archived_first_logit_gate_mismatch',case=case,stage=stage,
                            observed=ref,expected=panel['initial_top5_archived'])
            assert panel['anchor_ids']['B2'] in ref['topk_ids']
            for k,h in panel['anchor_ids'].items():
                if h is not None:
                    log=d[0][point]
                    position_info[k]=dict(b0_original_probability=float(log[h].exp()),b0_rank=int((log>log[h]).sum())+1)
        hypotheses[arm]=(cur,d[0][eligible],q)
        state_validation[arm]=dict(state_sha256=canonical_sha(cur),number_masks=cur.count(MASK),
            token_differences=[i for i,(a,b) in enumerate(zip(masked,cur,strict=True)) if a!=b],
            anchor_self_excluded=True,target_other_mask_count=len(eligible),anchor_id=id)
    assert all(all(cur[i]==MASK for i in eligible) and cur[-1]==EOS for cur,_,_ in hypotheses.values())
    for arm,(cur,lp,q) in hypotheses.items():
        for i,pos in enumerate(eligible):
            current=q[pos]
            row=dict(arm=arm,position=pos,anchor_position=point,**{k:v for k,v in current.items() if k!='position'})
            for comparison_arm in ('B0','B1','B4'):
                comparison=hypotheses[comparison_arm]
                other=comparison[2][pos]
                row['js_vs_'+comparison_arm]=js(comparison[1][i],lp[i])
                row['top1_diff_vs_'+comparison_arm]=current['top1']!=other['top1']
                row['old_probability_delta_vs_'+comparison_arm]=current['old_probability']-other['old_probability']
            rows.append(row)
    decoded=[dict(arm=k,positions=eligible,other_target_top1=[q[p]['top1'] for p in eligible],
                  target_provisional_sequence=[cur[p] if p==point and cur[p]!=MASK else
                                         q[p]['top1'] if p in q else ref['top1'] for p in panel['scope']])
            for k,(cur,_,q) in hypotheses.items()]
    return dict(status='MEASURED',case=case,stage=stage,slot=point,rows=rows,
                states=state_validation,position_info=position_info,provisional=decoded)

@torch.inference_mode()
def main():
    OUT.mkdir(exist_ok=False)
    plan=json.loads((BASE/'plan.json').read_text())
    assert digest(BASE/'plan.json')==json.loads((BASE/'seal.json').read_text())['plan_sha256']
    tok,m,proc=load(plan)
    all_counts={}
    active=None
    try:
        with full_forward_isolation(m):
            for s in plan['original_cases']:
                pp,geom=prefill(m,tok,proc,s)
                assert geom['g0']==s['expanded_prompt_tokens'] and geom['prompt_embedding_sha256']==s['e5e_validation']['prompt_image_embedding_sha256']
                assert tensor_sha(torch.arange(pp.shape[1]+128,device=pp.device)[None])==s['e5e_validation']['absolute_position_ids_sha256']
                engine=Engine(m,tok,pp)
                active=(s['case'],engine)
                for p in [x for x in plan['main'] if x['case']==s['case']]:
                    result=condition(engine,p)
                    tag=p['case']+'_'+p['stage']
                    save(tag+'_B.json',dict(result,geometry=geom))
                    print(tag,'B',result['status'],flush=True)
                    if result['status']!='MEASURED':continue
                    rs=[]
                    for j,k in enumerate(('C0','C1','C2','C3','C4','C5')):
                        if k in p['historical_reuse']:
                            old=p['historical_reuse'][k]
                            assert old['trace'][0]['before']==p['initial_masked_state'] and old['logical_nfe']==32
                            rs.append(dict(name=k,status='REUSED_EXACT_E9R',old_arm=old['name'],
                                           final_ids=old['final_ids'],logical_nfe=32,frames=old['trace'],
                                           remaining_forward=len(p['quotas']),scope=p['scope']))
                        else:
                            forced=None if j<2 else (p['position'],p['anchor_ids'][f'B{j-1}'])
                            rs.append(engine.run_branch(k,p['base_state'],p['scope'],p['quotas'],p['f']+1,32,
                                                        'C_native_budget',hold=j>=1,forced=forced))
                        print(tag,k,rs[-1]['status'],flush=True)
                    save(tag+'_C.json',dict(case=p['case'],stage=p['stage'],arms=rs))
                all_counts[s['case']]=dict(calls=dict(engine.calls),shares=dict(engine.shares),seconds=dict(engine.elapsed))
                del engine,pp
            for s in plan['D']:
                pp,geom=prefill(m,tok,proc,s)
                assert geom['g0']==s['expanded_prompt_tokens']
                engine=Engine(m,tok,pp)
                case=s['case']
                active=(case,engine)
                assert canonical_sha(s['base_state'])==s['before_state_hash']
                v=engine.native_d(s)
                save(case+'_D_gate.json',dict(v,geometry=geom,source_sha256=s['source_sha256']))
                print(case,'D native',v['status'],flush=True)
                if v['status']=='PASS':
                    rs=[]
                    for n,scope,q,h in [('partial_span',s['partial'],s['quotas_partial'],False),
                            ('full_span',s['span'],s['quotas_full'],False),
                            ('full_span_hold_1',s['span'],s['quotas_full'],True)]:
                        rs.append(engine.run_branch(n,s['base_state'],scope,q,s['forward']+1,64,'D_native_budget',hold=h))
                        print(case,n,rs[-1]['status'],flush=True)
                    save(case+'_D.json',dict(case=case,arms=rs))
                all_counts[case]=dict(calls=dict(engine.calls),shares=dict(engine.shares),seconds=dict(engine.elapsed))
                del pp,engine
        save('complete.json',dict(cases=all_counts,actual_calls=sum(sum(r['calls'].values()) for r in all_counts.values()),
                                  peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20))
    except Exception as exc:
        save('failed.json',dict(error=repr(exc),completed_counts=all_counts,active=active[0] if active else None))
        raise
if __name__=='__main__':main()
