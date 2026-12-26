"""Temporary CPU-verified state probes and native-threshold interventions."""
import argparse,gzip,hashlib,io,json,math,os,sys,time
from pathlib import Path
from types import SimpleNamespace
ROOT=Path.cwd()
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'EXP12'))
from engine import BEngine,Admission,MASK,EOT,runtime_e8,setup,selection,torch
from observe import Attention,js_log

def load(p):
    if p.suffix=='.gz':
        with gzip.open(p,'rt') as f:return json.load(f)
    return json.loads(p.read_text())

def checked(case,panel):
    path=ROOT/'EXP24/paths/C6'/f"{case['image_id']}.json.gz"
    blob=path.read_bytes()
    assert hashlib.sha256(blob).hexdigest()==case['sha']
    native=json.loads(gzip.decompress(blob))
    frame=native['trace'][case['frame']-1]
    assert hashlib.sha256(json.dumps(frame['before'],separators=(',',':')).encode()).hexdigest()==case['state_sha']
    assert frame['block_start']//32==case['block']
    assert native['image_sha256']==panel[case['image_id']]['image_sha256']
    expected=frame['virtual'] if case.get('online') else native['ids']
    assert [expected[i] for i in case['target']]==case['original_ids']
    assert all(frame['before'][i]!=MASK for i in case['reference'])
    assert not set(case['target'])&set(case['reference'])
    return native

def plan(state,eligible,lp):
    confidence,top=lp.max(-1)
    confidence=confidence.exp()
    restricted=confidence.new_full((256,),-torch.inf)
    restricted[eligible]=confidence[eligible]
    mask,fall=selection(restricted,top,state,.90)
    js=mask.nonzero().flatten().tolist()
    return [[j,int(top[j])] for j in js],fall,top,confidence

def parity(state,eligible,lp,frame):
    writes,fall,top,confidence=plan(state,eligible,lp)
    assert writes==frame['writes'] and fall==frame['fallback']
    assert all(int(top[j])==frame['virtual'][j] for j,x in enumerate(state) if x==MASK)
    err=max((abs(float(confidence[j])-p) for (j,_),p in zip(writes,frame['commit_probabilities'],strict=True)),default=0)
    assert err<=1e-5
    return err

def state_positions(state,lo):
    stop=state.index(EOT) if EOT in state else 256
    return [j for j in range(lo,min(lo+32,stop)) if state[j]==MASK]

def predict(engine,state):
    top,p,lp,confidence=engine.predict(state,'probe')
    return lp

def candidate_metrics(lp, positions, ids):
    out=[]
    for j,v in zip(positions,ids):
        x=lp[j]
        best,rank=x.topk(5)
        out.append(dict(position=j,old_id=v,old_p=float(x[v].exp()),old_rank=int((x>x[v]).sum())+1,
                        top1=int(rank[0]),top5=rank.tolist(),top5_p=best.exp().tolist(),
                        entropy=float(-(x.nan_to_num(neginf=0)*x.exp()).sum()),margin=float(best[0]-best[1])))
    return out

def suppress(lp, state, eligible, old, arm, native_plan):
    focus=[j for j in eligible if j in old]
    changes=[]
    if arm=='F':
        hypothetical=dict(native_plan)
        if focus and all(hypothetical.get(j,state[j])==tok for j,tok in old.items()):
            # Ban a full original ID sequence only on its completion. Favor the least margin.
            touched=[j for j in focus if j in hypothetical]
            focus=[min(touched,key=lambda j:float(-lp[j].topk(2).values.diff()[0]))] if touched else []
        else:
            focus=[]
    if arm not in ('C','D','E','F'):
        return lp,changes
    revised=lp.clone()
    for j in focus:
        v=old[j]
        old_top=int(revised[j].argmax())
        if arm in ('C','F'):
            delta=None
            revised[j,v]=-torch.inf
        elif arm=='D':
            delta=2.
            revised[j,v]-=delta
        else:
            if old_top!=v:
                continue
            best=revised[j].topk(2).values
            delta=float(best[0]-best[1])+.01
            revised[j,v]-=delta
        revised[j]-=torch.logsumexp(revised[j],dim=-1)
        new=int(revised[j].argmax())
        changes.append(dict(position=j,old_id=v,old_top=old_top,new_top=new,old_p_before=float(lp[j,v].exp()),
                            old_p_after=float(revised[j,v].exp()),candidate_p=float(revised[j,new].exp()),logit_subtraction=delta))
    return revised,changes

def run_branch(engine,tok,case,native,arm,budgeted,mode):
    t=time.perf_counter()
    frames=native['trace']
    start=case['frame']-1
    block=case['block']*32
    x=frames[start]['before'].copy()
    old=dict(zip(case['target'],case['original_ids'],strict=True))
    cross=mode=='CROSS'
    revoked=sorted(j for j in old if x[j]!=MASK and (cross or block<=j<block+32))
    if arm=='A':
        revoked=[]
    if mode=='ACTIVE' and any(x[j]!=MASK and j not in revoked for j in old) and arm!='A':
        return dict(status='NOT_FEASIBLE_CLOSED_BLOCK',revoked=[],checks=0)
    for j in revoked:x[j]=MASK
    allowed_history={j for j in revoked if j<block}
    if not cross:
        assert not allowed_history
    capacity=native['nfe']-start if budgeted or arm=='A' else 256-start
    records=[]
    index={(f['block_start'],tuple(f['before'])):u for u,f in enumerate(frames)}
    for lo in range(block,256,32):
        used=sum(f['block_start']==lo for f in frames[:start])
        while used<32 and len(records)<capacity:
            eligible=sorted(set(state_positions(x,lo))|{j for j in allowed_history if x[j]==MASK})
            if not eligible:break
            if arm!='A' and records and not any(x[j]==MASK for j in old):
                # Exact saved inputs and block history allow re-use of a verified complete suffix.
                ix=index.get((lo,tuple(x)))
                if ix is not None:
                    tail=frames[ix:]
                    if len(records)+len(tail)<=capacity and used+sum(f['block_start']==lo for f in tail)<=32:
                        records.extend(dict(block_start=f['block_start'],writes=f['writes'],source='EXACT_ARCHIVE') for f in tail)
                        x=tail[-1]['after'].copy()
                        break
            lp=predict(engine,x)
            native_plan,_,native_top,native_conf=plan(x,eligible,lp)
            checks=None
            if arm=='A':
                f=frames[start+len(records)]
                assert x==f['before'] and lo==f['block_start']
                checks=parity(x,eligible,lp,f)
            edited,changes=suppress(lp,x,eligible,old,arm,native_plan)
            actual,fall,actual_top,actual_conf=plan(x,eligible,edited)
            assert all(j in eligible and x[j]==MASK for j,v in actual)
            if arm=='F':
                assert not changes or any(dict(actual).get(j,x[j])!=v for j,v in old.items())
            write_map=dict(actual)
            observed=[dict(position=j,old_id=old[j],original_top1=int(native_top[j]),
                           original_top1_p=float(native_conf[j]),old_p=float(lp[j,old[j]].exp()),
                           edited_top1=int(actual_top[j]),edited_top1_p=float(actual_conf[j]),
                           committed_id=write_map.get(j)) for j in eligible if j in old]
            for a in changes:a['actual_id']=write_map.get(a['position'])
            for j,v in actual:x[j]=v
            records.append(dict(block_start=lo,writes=actual,planned_without_suppression=native_plan,modifications=changes,
                                target_predictions=observed,fallback=fall,source='FORWARD',max_commit_p_error=checks))
            used+=1
            del lp,edited
        stop=x.index(EOT) if EOT in x else 256
        if MASK not in x[:stop] or state_positions(x,lo) or len(records)>=capacity:break
    torch.cuda.synchronize()
    stop=x.index(EOT) if EOT in x else 256
    missing=x[:stop].count(MASK)
    outside=[j for j,(a,b) in enumerate(zip(x,frames[start]['before'])) if b!=MASK and j not in revoked and a!=b]
    assert not outside
    if arm=='A':
        assert x==native['raw_ids'] and start+len(records)==native['nfe']
    status=('INCOMPLETE_MASK' if missing else 'EARLY_EOT' if stop<len(native['ids']) else
            'TARGET_NOT_FILLED' if any(x[j]==MASK for j in old) else 'MEASURED_COMPLETE')
    return dict(status=status,revoked=revoked,total_nfe=start+len(records),physical_suffix=sum(r['source']=='FORWARD' for r in records),
                archive_suffix=sum(r['source']=='EXACT_ARCHIVE' for r in records),native_nfe=native['nfe'],
                mask_count=missing,ids=x[:stop],eot=stop,text=tok.decode(x[:stop],skip_special_tokens=True),
                target_ids=[x[j] for j in old],target_text=tok.decode([x[j] for j in old],skip_special_tokens=False),
                target_old_ids=sum(x[j]==old[j] for j in old),trace=records,latency=time.perf_counter()-t,
                peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)

def probe26(model,tok,processor,image,embed,geo,case,native,emit):
    frames=native['trace']
    t=case['frame']
    target=case['target']
    reference=case['reference']
    at=frames[t-1]
    scope=[j for j in target if at['before'][j]==MASK]
    ids=[native['ids'][j] for j in scope]
    assert scope
    source_step=max(n for n,f in enumerate(frames,1) if any(j in reference for j,v in f['writes']))
    plan_by_step={}
    for step in sorted(set(case['steps']+[source_step])):
        fr=frames[step-1]
        positions=reference if step==source_step else target
        q=[i for i in positions if fr['before'][i]==MASK]
        if q:plan_by_step[step]={j:(reference if j not in reference else []) for j in q[:12]}
    stream=io.StringIO()
    obs=Attention(model,embed,geo,tok,image,stream,plan_by_step)
    previous_step=0
    source_vectors={}
    for step in sorted(plan_by_step):
        f=frames[step-1]
        if step!=previous_step+1:obs.previous={}
        obs.forward=step-1
        obs.begin(f['before'],f['block_start'],f['block_end'])
        with obs.installed():
            lp=predict(BEngine(model,embed),f['before'])
        obs.finish()
        error=parity(f['before'],f['eligible'],lp,f)
        if step==source_step:
            source_vectors=dict(obs.next)
        else:
            for (layer,j),(p,valid) in obs.next.items():
                if len(reference)!=len(target) or j not in target:continue
                ix=(layer,reference[target.index(j)])
                if ix not in source_vectors:continue
                q,there=source_vectors[ix]
                divergence=js_log(p.clamp_min(1e-30).log(),q.clamp_min(1e-30).log()).tolist()
                emit(dict(phase='visual_key_identity_overlap',image_id=case['image_id'],step=step,layer=layer,
                          target=j,reference=ix[1],reference_step=source_step,
                          js=[v if a and b else None for v,a,b in zip(divergence,valid,there)]))
        emit(dict(phase='attention_parity',image_id=case['image_id'],step=step,physical_nfe=1,max_commit_error=error,
                  count=len(plan_by_step[step]),visual_keys=obs.visual,visual_range=[obs.vision_start,obs.vision_end]))
        del lp
        previous_step=step
    for line in stream.getvalue().splitlines():
        emit(dict(phase='attention',image_id=case['image_id'],**json.loads(line)))
    arms=[('real',embed,[],geo)]
    if case['ordinary']:
        assert len(case['ordinary'])==len(reference)
        arms.extend([('mask_reference',embed,reference,geo),('mask_ordinary',embed,case['ordinary'],geo)])
    for variant in ('target','control'):
        if variant not in case.get('occlusion',{}):continue
        rec=case['occlusion'][variant]
        folder=runtime_e8.IMAGES
        try:
            runtime_e8.IMAGES=HERE/'visual'
            shifted,geometry=runtime_e8.prefill(model,tok,processor,image,image_name=rec['name'],image_sha=rec['sha'])
        finally:
            runtime_e8.IMAGES=folder
        assert all(geometry[k]==geo[k] for k in ('size','processed_shapes','g0','vision_start','vision_end','raw_input_ids','full_prompt'))
        arms.append(('occlude_'+variant,shifted,[],geometry))
    truth=None
    for name,emb,mask,geometry in arms:
        start=time.perf_counter()
        state=at['before'].copy()
        for j in mask:state[j]=MASK
        lp=predict(BEngine(model,emb),state)
        if name=='real':
            parity(state,at['eligible'],lp,at)
            truth=lp[scope].clone()
        positions=candidate_metrics(lp,scope,ids)
        divergences=js_log(lp[scope],truth).tolist()
        for q,z in zip(positions,divergences):q['js_vs_real']=max(z,0.)
        words=[int(lp[j].argmax()) if at['before'][j]==MASK else at['before'][j] for j in target]
        emit(dict(phase='counterfactual',image_id=case['image_id'],arm=name,step=t,
                  geometry=geometry,positions=positions,suppressed=mask,physical_nfe=1,
                  latency=time.perf_counter()-start,visual_extra_prefill=int(name.startswith('occlude')),
                  target_virtual=tok.decode(words,skip_special_tokens=False)))
        del lp

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--stage',choices=('26','27','28','28C'),required=True)
    p.add_argument('--method',choices=('C','D','E','F'))
    p.add_argument('--only',type=int,nargs='*')
    p.add_argument('--timing',nargs='*')
    args=p.parse_args()
    config=load(HERE/f'panel{args.stage[:2]}.json')
    panel={r['image_id']:r for r in load(ROOT/'EXP24/sample_manifest.json')['panel']}
    todo=[c for c in config['panel'] if not args.only or c['image_id'] in args.only]
    args.out.mkdir(exist_ok=False,parents=True)
    with (args.out/'admission.jsonl').open('x') as log,(args.out/'raw.jsonl').open('x') as out,Admission(ROOT/'gpu_locks',log),torch.inference_mode():
        def emit(d):
            out.write(json.dumps(d,ensure_ascii=False,allow_nan=False)+'\n')
            out.flush()
        tok,model,processor=setup(SimpleNamespace(images=ROOT/'EXP24/images',weight_receipt=ROOT/'profile/weight_verification.json'),
                                  ROOT/'run100',load(ROOT/'run100/manifest.json'))
        for outer in todo:
            try:
                c=outer.get('states',{}).get('precommit',outer)
                n=checked(c,panel)
                image=panel[c['image_id']]
                embed,geo=runtime_e8.prefill(model,tok,processor,image)
                assert geo['prompt_embedding_sha256']==n['geometry']['prompt_embedding_sha256']
                e=BEngine(model,embed)
                torch.cuda.reset_peak_memory_stats()
                if args.stage=='26':
                    probe26(model,tok,processor,image,embed,geo,c,n,emit)
                    continue
                if args.stage!='28C':
                    emit(dict(image_id=c['image_id'],arm='A',mode='NATIVE',frame=c['frame'],
                              **run_branch(e,tok,c,n,'A',True,'NATIVE')))
                if args.stage=='27':
                    for arm in ('B','C','D','E','F'):
                        emit(dict(image_id=c['image_id'],arm=arm,mode='ACTIVE',frame=c['frame'],
                                  **run_branch(e,tok,c,n,arm,False,'ACTIVE')))
                else:
                    for tag,case in outer['states'].items():
                        if args.timing and tag not in args.timing:
                            continue
                        checked(case,panel)
                        arms=[('B','ACTIVE'),('B','CROSS')] if args.stage=='28' else [(args.method,'CROSS')]
                        verified_active=None
                        f=n['trace'][case['frame']-1]
                        can_share=not any(f['before'][j]!=MASK and j//32!=case['block'] for j in case['target'])
                        for arm,mode in arms:
                            if mode=='CROSS' and verified_active is not None and can_share:
                                branch=dict(verified_active,reused_equivalent_active=True)
                            else:
                                branch=run_branch(e,tok,case,n,arm,True,mode)
                            if mode=='ACTIVE':verified_active=branch
                            emit(dict(image_id=case['image_id'],arm=arm,timing=tag,mode=mode,frame=case['frame'],
                                      detector='ORACLE_STAGE_AT_REPLAY_WARNING' if tag=='precommit' else 'ORACLE_STAGE',
                                      **branch))
                    if args.stage=='28' and outer.get('online_state'):
                        case=outer['online_state']
                        checked(case,panel)
                        snapshot=n['trace'][case['frame']-1]
                        lp=predict(e,snapshot['before'])
                        light_parity=parity(snapshot['before'],snapshot['eligible'],lp,snapshot)
                        del lp
                        emit(dict(image_id=case['image_id'],arm='B',timing='first_causal_partial_planned',
                                  mode='CROSS',frame=case['frame'],detector='CAUSAL_ONLINE_REPLAY',
                                  extra_diagnostic_nfe=1,verified_commit_error=light_parity,
                                  **run_branch(e,tok,case,n,'B',True,'CROSS')))
                del embed,e
            except (AssertionError,ValueError,FileNotFoundError) as error:
                if args.stage=='27':
                    emit(dict(image_id=outer['image_id'],status='INVALID_PARITY_OR_STATE',error=repr(error)))
                else:
                    emit(dict(image_id=outer['image_id'],status='INVALID_PARITY_OR_STATE',error=repr(error)))
                print(type(error).__name__,outer['image_id'],str(error),flush=True)
    (args.out/'complete.json').write_text(json.dumps(dict(stage=args.stage,images=len(todo))))

if __name__=='__main__':main()
