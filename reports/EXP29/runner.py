"""Frozen attention readout and finite attention-bias continuations on LLaDA-V."""
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from collections import defaultdict
import argparse,gzip,hashlib,io,json,os,random,sys,time,traceback
ROOT=Path.cwd()
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'exp25to28_run'))
from gpu_worker import (BEngine,Admission,MASK,EOT,runtime_e8,setup,torch,load,checked,plan,
                        parity,predict as full_predict,suppress,state_positions)
from engine import worker as native_engine
from spatial_grid import local_grid

OBS_LAYERS={8,16,24,31}
GUIDE_LAYERS={16,24,31}
MODE={
    'NATIVE':(0.,0.,0.),'SEQUENCE_BAN':(0.,0.,0.),'VISUAL':(1.,0.,0.),
    'REFERENCE':(0.,-1.,0.),'COMBINED':(1.,-1.,0.),'CONTROL':(0.,0.,-1.),
    'COVERAGE':(0.,0.,0.),'SHUFFLED':(0.,0.,0.),'ZERO':(0.,0.,0.),
}

def sha(x):
    return hashlib.sha256(json.dumps(x,separators=(',',':')).encode()).hexdigest()

def decode(tok,ids):
    return tok.decode(ids,skip_special_tokens=True)

def predict(engine,state):
    if not getattr(engine,'selective_head',False):
        return full_predict(engine,state)
    t=torch.tensor([state],device=engine.prompt.device)
    embeddings=torch.cat((engine.prompt,engine.m.model.embed_tokens(t)),1)
    with torch.autocast('cuda',dtype=torch.float16):
        h=engine.m.model(inputs_embeds=embeddings,output_hidden_states=False)[0]
        scores=engine.m.lm_head(h[:,engine.g:]).float()[0]
    for token in native_engine.ALLOWED_BLOCKED:
        scores[t[0].eq(MASK),token]=-torch.inf
    return scores.double().log_softmax(-1)

def vindex(model,emb,geo):
    start,end=geo['vision_start'],geo['vision_end']
    sep=model.model.image_newline.to(device=emb.device,dtype=emb.dtype)
    keep=(emb[0,start:end]!=sep).any(-1).nonzero().flatten().tolist()
    return [start+j for j in keep]

def context_keys(tok,case,image,geo):
    text=tok(image['prompt'],add_special_tokens=False).input_ids
    raw=geo['raw_input_ids']
    [start]=[j for j in range(len(raw)) if raw[j:j+len(text)]==text]
    offset=geo['vision_end']-geo['vision_start']-1
    return list(range(start+offset,start+offset+len(text)))

def candidate_metrics(lp,positions,ids):
    if not positions:
        return []
    logs=lp[positions]
    old=logs.gather(1,torch.tensor(ids,device=lp.device)[:,None])
    p=logs.exp()
    scores,top=logs.topk(5)
    stats=torch.stack([old[:,0].exp(),(logs>old).sum(-1)+1,
                       -(logs.nan_to_num(neginf=0)*p).sum(-1),scores[:,0]-scores[:,1]],dim=-1).cpu().tolist()
    top_ids=top.cpu().tolist()
    top_p=scores.exp().cpu().tolist()
    return [dict(position=j,old_id=v,old_p=p0,old_rank=int(rank),top1=t[0],top5=t,top5_p=ps,entropy=h,margin=m)
            for j,v,(p0,rank,h,m),t,ps in zip(positions,ids,stats,top_ids,top_p,strict=True)]

class Reader:
    def __init__(self,model,emb,geo,tok,case,image):
        self.model=model
        self.g=geo['g0']
        self.visual=vindex(model,emb,geo)
        assert self.visual
        try:self.grid=local_grid(geo,self.visual)
        except (ValueError,AssertionError):self.grid=None
        self.ref=case['reference']
        self.ordinary=case.get('ordinary',[])
        self.prompt=context_keys(tok,case,image,geo)

    @contextmanager
    def capture(self,state,watch,mode='NATIVE',coverage=None,detail=False):
        F=torch.nn.functional
        native_sdpa=F.scaled_dot_product_attention
        self.rows=[]
        self.hidden={}
        self.vectors={}
        counter=0
        maps=[]
        if detail and watch:
            for layer in sorted(OBS_LAYERS):
                def snap(module,args,res,layer=layer):
                    x=res[0] if isinstance(res,tuple) else res
                    self.hidden[layer]=x[0,[self.g+j for j in watch]].float().cpu().tolist()
                maps.append(self.model.model.layers[layer].register_forward_hook(snap))
        def bridge(q,k,v,attn_mask=None,dropout_p=0.,is_causal=False,*,scale=None,enable_gqa=False):
            nonlocal counter
            layer=counter
            counter+=1
            kwargs=dict(attn_mask=attn_mask,dropout_p=dropout_p,is_causal=is_causal)
            if scale is not None:kwargs['scale']=scale
            if enable_gqa:kwargs['enable_gqa']=True
            base=native_sdpa(q,k,v,**kwargs)
            if layer not in OBS_LAYERS or not watch:return base
            assert not is_causal and not dropout_p and q.shape[-2]==k.shape[-2]==self.g+len(state)
            if q.shape[1]!=k.shape[1]:
                assert enable_gqa and q.shape[1]%k.shape[1]==0
                factor=q.shape[1]//k.shape[1]
                k=k.repeat_interleave(factor,dim=1);v=v.repeat_interleave(factor,dim=1)
            qpos=[self.g+j for j in watch]
            qi=torch.tensor(qpos,device=q.device)
            vi=torch.tensor(self.visual,device=q.device)
            with torch.autocast('cuda',enabled=False):
                query=q[0].index_select(1,qi).float()
                score=(query@k[0].float().transpose(-1,-2))*(scale if scale is not None else q.shape[-1]**-.5)
                if attn_mask is not None:
                    raw=attn_mask.expand(1,q.shape[1],q.shape[-2],k.shape[-2])[0].index_select(1,qi)
                    if raw.dtype==torch.bool:score.masked_fill_(~raw,-torch.inf)
                    else:score+=raw.float()
                before=score.softmax(-1)
                dv,dr,dc=MODE[mode]
                if layer not in GUIDE_LAYERS:dv=dr=dc=0.
                bias=score.new_zeros(score.shape[-1])
                if dv:bias[vi]=dv
                if dr:bias[[self.g+j for j in self.ref if state[j]!=MASK]]=dr
                if dc:bias[[self.g+j for j in self.ordinary if state[j]!=MASK]]=dc
                if coverage is not None and layer in GUIDE_LAYERS:
                    bias[vi]=torch.tensor(coverage,device=q.device,dtype=bias.dtype)
                changed=bool((bias!=0).any())
                after=(score+bias).softmax(-1) if changed else before
                if changed or mode=='ZERO':
                    # Only replace the contribution of the bias at selected query rows.
                    # Same float32 Q/K/V path is used for each of the two terms.
                    change=(after@v[0].float())-(before@v[0].float())
                    z=base.clone()
                    z[0,:,qi,:]=(base[0].index_select(1,qi).float()+change).to(base.dtype)
                    base=z
                def scalars(dist):
                    va=dist.index_select(-1,vi)
                    mass=va.sum(-1)
                    normalized=va/mass.clamp_min(1e-12)[...,None]
                    ent=-(normalized*normalized.clamp_min(1e-30).log()).sum(-1)/__import__('math').log(len(self.visual))
                    return mass,normalized,ent
                m,w,h=scalars(before)
                am,aw,ah=scalars(after)
                ref=[self.g+j for j in self.ref if state[j]!=MASK]
                ctrl=[self.g+j for j in self.ordinary if state[j]!=MASK]
                body=[self.g+j for j,x in enumerate(state) if x not in (MASK,EOT)]
                mask=[self.g+j for j,x in enumerate(state) if x==MASK]
                text=body+self.prompt+mask
                own=after.gather(-1,qi[None,:,None].expand(after.shape[0],-1,-1)).squeeze(-1)
                own_in_text=after.new_tensor([p in text for p in qpos])
                text_mass=(after[:,:,text].sum(-1)-own*own_in_text).mean(0)
                clean_m=m>1e-8;clean_am=am>1e-8
                def region(data,coords):
                    return data[:,:,coords].sum(-1).mean(0)
                pack=torch.stack((m.mean(0),am.mean(0),(h*clean_m).sum(0)/clean_m.sum(0).clamp_min(1),
                    (ah*clean_am).sum(0)/clean_am.sum(0).clamp_min(1),
                    region(before,ref),region(after,ref),region(before,ctrl),region(after,ctrl),
                    text_mass,clean_m.sum(0),clean_am.sum(0)),dim=-1).cpu().tolist()
                for j,(mv,av,hv,avh,br,ar,bc,ac,tx,ck,ak) in zip(watch,pack,strict=True):
                    self.rows.append(dict(layer=layer,query=j,mask=state[j]==MASK,visual_before=mv,
                        visual_after=av,entropy_before=hv if ck else None,entropy_after=avh if ak else None,
                        reference_before=br,reference_after=ar,control_before=bc,control_after=ac,
                        text_after=tx,visual_text_ratio=av/tx if tx>1e-8 else None,biased=changed))
                if detail:
                    vector=((aw*clean_am[:,:,None]).sum(0)/clean_am.sum(0).clamp_min(1)[:,None]).cpu().tolist()
                    for j,z,stats in zip(watch,vector,pack,strict=True):
                        self.vectors[layer,j]=z if stats[-1] else None
            return base
        F.scaled_dot_product_attention=bridge
        try:
            yield self
            assert counter==32,counter
        finally:
            F.scaled_dot_product_attention=native_sdpa
            for hook in maps:hook.remove()

def native_asset(i,expected):
    p=ROOT/'EXP24/paths/C6'/f'{i}.json.gz'
    blob=p.read_bytes()
    assert hashlib.sha256(blob).hexdigest()==expected
    return json.loads(gzip.decompress(blob))

def verify_embedding(model,tok,processor,image,native):
    emb,geo=runtime_e8.prefill(model,tok,processor,image)
    assert native['image_sha256']==geo['image_sha256']
    assert geo['prompt_embedding_sha256']==native['geometry']['prompt_embedding_sha256']
    return emb,geo

def zero_probe(reader,engine,fr,watch):
    active=fr['eligible']
    plain=predict(engine,fr['before'])
    p1=parity(fr['before'],active,plain,fr)
    engine.selective_head=True
    with reader.capture(fr['before'],watch,'ZERO'):
        zero=predict(engine,fr['before'])
    selective=torch.equal(plain,zero)
    if not selective:
        engine.selective_head=False
        with reader.capture(fr['before'],watch,'ZERO'):
            zero=predict(engine,fr['before'])
    p2=parity(fr['before'],active,zero,fr)
    equal=torch.equal(plain,zero)
    assert equal
    return dict(archive_max_write_error=max(p1,p2),identical_logits=equal,attention=reader.rows,
                selective_generation_head_bitwise=selective,physical_nfe=2 if selective else 3),plain

def phase_a(model,tok,proc,image,panel,emit):
    i=panel['image_id'];case=panel['case']
    n=native_asset(i,panel['sha'])
    emb,geo=verify_embedding(model,tok,proc,image,n)
    eng=BEngine(model,emb)
    reader=Reader(model,emb,geo,tok,case,image)
    requests=defaultdict(list)
    for q in panel['queries']:
        for s in q['states']:
            assert sha(s['state'])==s['state_sha']
            requests[s['state_sha'],s['block']].append((q,s))
    old=dict(zip(case['target'],case['original_ids'],strict=True))
    for items in requests.values():
        rr=items[0][1];state=rr['state'];block=rr['block']
        watch=sorted({s['query'] for _,s in items})
        eligible=state_positions(state,block)
        with reader.capture(state,watch,detail=True):
            lp=predict(eng,state)
        proposed,_,_,_=plan(state,eligible,lp)
        for q,s in items:
            adjusted,_=suppress(lp,state,eligible,old,'F' if s['arm']=='F' else 'B',proposed)
            writes,_,_,_=plan(state,eligible,adjusted)
            assert writes==s['writes'],(i,s['arm'],s['step'])
            j=s['query'];ix=watch.index(j)
            emit(dict(kind='A_QUERY',image_id=i,arm=s['arm'],target=q['target'],reference=q['reference'],
                      query=j,step=s['step'],state_sha=s['state_sha'],token=s['token'],token_id=s['written_id'],
                      changed_in_F=q['changed'],verified_writes=writes,
                      measures=[r for r in reader.rows if r['query']==j],
                      visual_vectors={layer:v for (layer,p),v in reader.vectors.items() if p==j},
                      hidden={layer:v[ix] for layer,v in reader.hidden.items()}))
        emit(dict(kind='A_COST',image_id=i,physical_nfe=1,state_sha=rr['state_sha']))
        del lp
    # Same remasked state enters both EXP27 B and F. Vocabulary policy is applied after attention.
    fr=n['trace'][case['frame']-1]
    x=fr['before'].copy()
    for j in case['target']:x[j]=MASK
    watch=sorted({q['target'] for q in panel['queries']})
    with reader.capture(x,watch,detail=True):lp=predict(eng,x)
    emit(dict(kind='A_SHARED_STATE',image_id=i,state_sha=sha(x),attention=reader.rows,physical_nfe=1,
              native_before_sha=sha(fr['before']),label='B_AND_F_PRE_BRANCH_ATTENTION_IDENTICAL_INPUT',
              grid=reader.grid,visual_indices=reader.visual,geometry=geo))
    del lp

STOP=set('the a an to of is was were are and or with in on at it that this from as for by be which who its their he she they appears there can have may has'.split())
def history(reader,eng,tok,n,case,seed):
    t=case['frame']-1
    fr=n['trace'][t-1]
    state=fr['before']
    selected=[]
    for j,v in enumerate(state):
        if v in (MASK,EOT):continue
        w=tok.decode([v],skip_special_tokens=False)
        if j+1<len(state) and state[j+1]==MASK:
            continue
        following=tok.decode([state[j+1]],skip_special_tokens=False) if j+1<len(state) and state[j+1]!=EOT else ' '
        if (w.startswith(' ') and w.strip().isalpha() and w.strip().lower() not in STOP
                and following and not (following[0].isalnum() or following[0] in "'’-")):
            selected.append((j,w.strip()))
    watch=[i for i,_ in selected]
    if len(watch)>8:watch=[watch[(k*len(watch))//8] for k in range(8)]
    assert watch
    with reader.capture(state,watch,detail=True):lp=predict(eng,state)
    parity(state,fr['eligible'],lp,fr)
    vec=[p for p in reader.vectors.values() if p is not None]
    x=torch.tensor(vec,dtype=torch.float32).mean(0)
    assert len(x)==len(reader.visual)
    # Positive, finite boost for lesser covered keys. No visual key is hidden.
    cutoff=x.quantile(.95).clamp_min(1e-9)
    bias=(1-(x/cutoff).clamp(0.,1.)).tolist()
    shuffled=bias.copy();random.Random(seed+case['image_id']).shuffle(shuffled)
    return dict(kind='C_HISTORY',image_id=case['image_id'],step=t,content_queries=[[j,w] for j,w in selected if j in watch],
                visual_keys=reader.visual,coverage=x.tolist(),bias=bias,shuffled_bias=shuffled,
                physical_nfe=1,attention=reader.rows,history_definition='committed-word queries on the native snapshot immediately before the trigger')

def rollout(eng,tok,reader,n,case,arm,*,initial_lp,coverage=None,shared_states=None):
    frames=n['trace'];start=case['frame']-1
    block=case['block']*32
    x=frames[start]['before'].copy()
    init=x.copy()
    old=dict(zip(case['target'],case['original_ids'],strict=True))
    assert all(x[j]==MASK for j in old)
    index={(r['block_start'],tuple(r['before'])):r for r in frames}
    records=[];led=0;physical=0;extra=0
    torch.cuda.synchronize();now=time.perf_counter()
    for lo in range(block,256,32):
        used=sum(r['block_start']==lo for r in frames[:start])
        while used<32:
            eligible=state_positions(x,lo)
            if not eligible:break
            watch=[j for j in eligible if j in old]
            biasing=bool(watch) and arm in ('VISUAL','REFERENCE','COMBINED','CONTROL','COVERAGE','SHUFFLED') and led<2
            saved=index.get((lo,tuple(x)))
            banned=bool(arm=='SEQUENCE_BAN' and watch and saved and all(dict(saved['writes']).get(j,x[j])==v for j,v in old.items()))
            memo_key=(lo,tuple(x),'SEQUENCE_BAN' if arm=='SEQUENCE_BAN' else 'NATIVE')
            shared=shared_states.get(memo_key) if not biasing and shared_states is not None else None
            # Matching full input and active block guarantee the same unaltered native prediction.
            if saved is not None and not biasing and not banned:
                writes=saved['writes']
                assert [j for j,v in writes] and all(j in eligible for j,v in writes)
                records.append(dict(block=lo//32,source='NATIVE_EQUAL_STATE',writes=writes,fallback=saved['fallback'],
                    attention=None,planned_without_vocabulary_ban=writes,step=start+len(records)+1,archived_step=saved['forward']))
            elif shared:
                writes=shared['writes']
                assert all(j in eligible for j,_ in writes)
                records.append(dict(shared,source='SHARED_IDENTICAL_REAL_STATE',step=start+len(records)+1))
            else:
                if not records and not biasing:
                    lp=initial_lp
                    att=None
                    src='SHARED_VERIFIED_FORWARD'
                else:
                    mode=arm if biasing else 'NATIVE'
                    cov=coverage if biasing and arm in ('COVERAGE','SHUFFLED') else None
                    with reader.capture(x,watch,mode,coverage=cov):
                        lp=predict(eng,x)
                    physical+=1
                    att=reader.rows
                    src='FORWARD'
                planned,_,raw_top,_=plan(x,eligible,lp)
                edited,mods=suppress(lp,x,eligible,old,'F' if arm=='SEQUENCE_BAN' else 'B',planned)
                writes,fallback,top,prob=plan(x,eligible,edited)
                assert all(x[j]==MASK and j in eligible for j,_ in writes)
                if biasing:led+=1
                meta=candidate_metrics(lp,watch,[old[j] for j in watch]) if watch else []
                commit_map=dict(writes)
                for d in meta:
                    d['actual_write']=commit_map.get(d['position'])
                records.append(dict(block=lo//32,step=start+len(records)+1,source=src,
                    guided=biasing,attention=att,reference_and_target_at_start=list(case['reference']),
                    old_candidates=meta,writes=writes,fallback=fallback,sequence_edits=mods,
                    planned_without_vocabulary_ban=planned,virtual_target=[p if x[j]==MASK else x[j]
                        for j,p in zip(old,raw_top[list(old)].tolist(),strict=True)]))
                if not biasing and shared_states is not None:
                    shared_states[memo_key]=records[-1]
                del lp,edited
            for j,v in writes:x[j]=v
            used+=1
        stop=x.index(EOT) if EOT in x else 256
        if not any(token==MASK for token in x[:stop]) or state_positions(x,lo):break
    torch.cuda.synchronize()
    missing=x[:stop].count(MASK)
    assert all(y==MASK or z==y for y,z in zip(init,x))
    status='INCOMPLETE_MASK' if missing else 'EARLY_EOT' if stop<len(n['ids']) else 'COMPLETE'
    if arm=='NATIVE':assert x==n['raw_ids'] and start+len(records)==n['nfe']
    return dict(kind='BRANCH',image_id=case['image_id'],arm=arm,frame=case['frame'],status=status,
                logical_total_nfe=start+len(records),physical_generation_nfe=physical,native_nfe=n['nfe'],
                native_equal_state_nfe=sum(r['source']=='NATIVE_EQUAL_STATE' for r in records),peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                latency_s=time.perf_counter()-now,mask_count=missing,eot=stop,ids=x[:stop],text=decode(tok,x[:stop]),
                target_ids=[x[j] for j in old],target_text=decode(tok,[x[j] for j in old]),trace=records)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True);p.add_argument('--mode',choices=('a','smoke','panel'),required=True)
    p.add_argument('--part',type=int,default=0);p.add_argument('--split',type=int)
    a=p.parse_args();a.out.mkdir(exist_ok=False,parents=True)
    panel=load(HERE/'panel.json')
    assignment=HERE/'panel_assignment.json'
    split=a.split or (load(assignment)['split'] if assignment.exists() and a.mode=='panel' else 1)
    selected=panel['B'][2:][a.part::split] if a.mode=='panel' else panel['B'][:2]
    (a.out/'allocation.json').write_text(json.dumps(dict(mode=a.mode,part=a.part,split=split,
        images=[x['image_id'] for x in (selected if a.mode!='a' else panel['A'])],
        gpu=os.environ.get('CUDA_VISIBLE_DEVICES')))+'\n')
    native=load(ROOT/'run100/manifest.json')
    images={x['image_id']:x for x in load(ROOT/'EXP24/sample_manifest.json')['panel']}
    with (a.out/'admission.jsonl').open('x') as log,gzip.open(a.out/'results.jsonl.gz','wt',compresslevel=3) as fo,Admission(ROOT/'gpu_locks',log),torch.inference_mode():
        def emit(r):
            fo.write(json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n');fo.flush()
        tok,model,proc=setup(SimpleNamespace(images=ROOT/'EXP24/images',weight_receipt=ROOT/'profile/weight_verification.json'),ROOT/'run100',native)
        if a.mode=='a':
            for c in panel['A']:
                try:phase_a(model,tok,proc,images[c['image_id']],c,emit)
                except (AssertionError,ValueError):
                    emit(dict(kind='INVALID_A',image_id=c['image_id'],error=traceback.format_exc()))
        else:
            for case in selected:
                i=case['image_id'];t=case['frame']
                try:
                    n=checked(case,images)
                    image=images[i]
                    emb,geo=verify_embedding(model,tok,proc,image,n)
                    eng=BEngine(model,emb)
                    reader=Reader(model,emb,geo,tok,case,image)
                    fr=n['trace'][t-1]
                    zero,shared=zero_probe(reader,eng,fr,sorted(set(case['target'])&set(fr['eligible'])))
                    scope=sorted(set(case['target'])&set(fr['eligible']))
                    emit(dict(kind='ZERO_PARITY',image_id=i,frame=t,
                              pre_native_target=candidate_metrics(shared,scope,[fr['virtual'][j] for j in scope]),
                              native_write=fr['writes'],**zero))
                except (AssertionError,ValueError):
                    emit(dict(kind='INVALID_PARITY',image_id=i,error=traceback.format_exc()))
                    continue
                # B always runs before the optional C arms on this image.
                same_states={}
                for arm in ('NATIVE','SEQUENCE_BAN','VISUAL','REFERENCE','COMBINED','CONTROL'):
                    torch.cuda.reset_peak_memory_stats()
                    try:emit(rollout(eng,tok,reader,n,case,arm,initial_lp=shared,shared_states=same_states))
                    except (AssertionError,ValueError):
                        emit(dict(kind='INVALID_BRANCH',image_id=i,arm=arm,error=traceback.format_exc()))
                if i in panel['C']:
                    try:hist=history(reader,eng,tok,n,case,293001);emit(hist)
                    except (ValueError,AssertionError):
                        emit(dict(kind='INVALID_C_HISTORY',image_id=i,error=traceback.format_exc()));continue
                    for arm,key in (('COVERAGE','bias'),('SHUFFLED','shuffled_bias')):
                        torch.cuda.reset_peak_memory_stats()
                        try:emit(rollout(eng,tok,reader,n,case,arm,initial_lp=shared,coverage=hist[key],shared_states=same_states))
                        except (AssertionError,ValueError):
                            emit(dict(kind='INVALID_BRANCH',image_id=i,arm=arm,error=traceback.format_exc()))
                del shared,emb,eng,reader
    (a.out/'complete.json').write_text(json.dumps(dict(mode=a.mode,config='L256/B32/TH0.90/T0',complete=True))+'\n')
if __name__=='__main__':main()
