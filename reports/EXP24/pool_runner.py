"""Run the historically pinned sampler with compact, read-only observations."""
import argparse
from collections import Counter
import gzip
import json
import os
from pathlib import Path
import socket
import sys
from time import perf_counter
from types import SimpleNamespace

ROOT=Path.cwd()
STUDY=ROOT/'checkout/experiments/postcommit_remask_20261118/DVLM-Repetition'
sys.path.insert(0,str(STUDY))
from generate import Admission, Trace, patched_generator, run_path, parity, setup, runtime_e8, read, sha, torch
from records import MASK, EOT

H=ROOT/'EXP24'
SPECS={'C1':(256,256,None),'C2':(256,128,None),'C3':(256,64,None),
       'C4':(256,32,None),'C5':(256,None,.90),'C6':(32,None,.90)}
OLD={'C1':'full_top1','C2':'full_fixed_s128','C6':'block32_threshold_090'}

class Observer(Trace):
    def __init__(self,tau):
        super().__init__(tau,False)

    def after_forward(self,x,x0,logits,confidence,transfer,g,L,block_start,block_end,stop_position):
        super().after_forward(x,x0,logits,confidence,transfer,g,L,block_start,block_end,stop_position)
        r=self.frames[-1]
        mask=[j for j,t in enumerate(r['before']) if t==MASK]
        scores=logits[0,g:g+L][mask].float()
        lp=scores.log_softmax(-1)
        probs=lp.exp()
        entropy=-(lp*probs).nan_to_num(nan=0).sum(-1)
        predicted=x0[0,g:g+L]
        p=probs.gather(-1,predicted[mask,None]).flatten()
        r.update(virtual=[guess if old==MASK else old for old,guess in zip(r['before'],predicted.tolist(),strict=True)],
                 mask=mask,p=p.tolist(),entropy=entropy.tolist(),remaining_nominal=None)

def pack(path,value):
    tmp=path.with_suffix('.partial')
    with gzip.open(tmp,'wt',compresslevel=2) as f:
        json.dump(value,f,separators=(',',':'),ensure_ascii=False,allow_nan=False)
    tmp.replace(path)

def trajectory(r,task):
    n=r['nfe'];frames=r['trace']
    assert 0<n<=(task['S'] or 256)
    assert n==len(frames)
    budget=(task['S'] or 256)//(256//task['B'])
    seen=Counter()
    for f in frames:
        seen[f['block_start']]+=1
        f['remaining_nominal']=budget-seen[f['block_start']]
        assert f['remaining_nominal']>=0
        assert len(f['p'])==len(f['entropy'])==len(f['mask'])
    if MASK in r['ids']:
        return 'INCOMPLETE'
    return 'COMPLETE'

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',choices=SPECS,required=True)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--shard',type=int,default=0)
    parser.add_argument('--shards',type=int,default=1)
    a=parser.parse_args()
    b,s,tau=SPECS[a.config]
    c=a.config
    panel_file=H/'sample_manifest.json'
    seal=sha(panel_file)
    target=H/'paths'/c
    target.mkdir(parents=True,exist_ok=True)
    panel=read(panel_file)['panel']
    reuse=set(read(H/'reuse_ids.json').get(c,[]))
    tasks=[r for r in panel if r['image_id'] not in reuse]
    smoke=target/'smoke_receipt.json'
    if a.smoke:
        tasks=tasks[:5]
    else:
        saved=read(smoke)
        assert saved['pass'] and saved['panel_sha']==seal
        tasks=tasks[a.shard::a.shards]
        exact_ids={int(t) for t in os.environ['EXP24_POOL_IDS'].split(',')}
        assert exact_ids <= {r['image_id'] for r in tasks}
        tasks=[r for r in tasks if r['image_id'] in exact_ids]
    todo=[]
    for r in tasks:
        existing=target/f"{r['image_id']}.json.gz"
        if existing.exists():
            past=read(existing)
            assert past['panel_sha']==seal and past['config']==c
            if not a.smoke:
                continue
        todo.append(r)
    if not todo:
        return
    log=H/'logs'/f'{c}_{"smoke" if a.smoke else a.shard}_{os.getpid()}.jsonl'
    revisions=ROOT/'run100'
    model_manifest=read(revisions/'manifest.json')
    opt=SimpleNamespace(images=H/'images',weight_receipt=ROOT/'profile/weight_verification.json')
    with log.open('x') as logger,Admission(ROOT/'gpu_locks',logger),torch.inference_mode():
        tok,m,proc=setup(opt,revisions,model_manifest)
        ccount=[0]
        def count(_,args,kwargs):
            assert kwargs.get('past_key_values') is None and kwargs.get('attention_mask') is None
            ccount[0]+=1
        h=m.model.register_forward_pre_hook(count,with_kwargs=True)
        witness=H/'pool_witness.json.gz'
        witness_receipt=H/'pool_jobs'/f'parity_{socket.gethostname()}.json'
        if witness.exists() and not witness_receipt.exists():
            ref=read(witness)
            im=next(row for row in panel if row['image_id']==ref['image_id'])
            embeds,geo=runtime_e8.prefill(m,tok,proc,im)
            assert geo['prompt_embedding_sha256']==ref['geometry']['prompt_embedding_sha256']
            task=dict(L=256,B=32,S=None,tau=.90)
            same=run_path(m,tok,embeds,task,Trace(.90,False),ccount)
            parity(ref,same)
            witness_receipt.write_text(json.dumps(dict(image_id=ref['image_id'],nfe=same['nfe'],model=model_manifest['model_revision_sha256'])))
        approvals=[]
        for idx,image in enumerate(todo):
            t=perf_counter()
            torch.cuda.reset_peak_memory_stats()
            embeds,geo=runtime_e8.prefill(m,tok,proc,image)
            torch.cuda.synchronize()
            pre=perf_counter()-t
            task=dict(L=256,B=b,S=s,tau=tau)
            r=run_path(m,tok,embeds,task,Observer(tau),ccount)
            st=trajectory(r,task)
            extra=0
            if a.smoke and idx==0:
                check=run_path(m,tok,embeds,task,Trace(tau,False),ccount,native=tau is None)
                parity(check,r)
                extra=check['nfe']
            path=target/f"{image['image_id']}.json.gz"
            if not path.exists():
                pack(path,dict(r,config=c,status=st,panel_sha=seal,geometry=geo,image_id=image['image_id'],
                               image_sha256=image['image_sha256'],prefill_s=pre,smoke_extra_nfe=extra,
                               peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                               host=socket.gethostname(),torch_version=torch.__version__,prompt=image['prompt'],
                               device=os.environ['CUDA_VISIBLE_DEVICES'],model_revision_sha=model_manifest['model_revision_sha256']))
            event=dict(image_id=image['image_id'],status=st,nfe=r['nfe'],seconds=r['generation_seconds'],
                       bytes=path.stat().st_size,smoke_extra_nfe=extra)
            logger.write(json.dumps(event)+'\n')
            logger.flush()
            approvals.append(event)
        h.remove()
    if a.smoke:
        receipt=dict(config=c,panel_sha=seal,models_sha=model_manifest['model_revision_sha256'],
                     pass_=all(x['status']=='COMPLETE' for x in approvals),cases=approvals)
        receipt['pass']=receipt.pop('pass_')
        smoke.write_text(json.dumps(receipt,indent=2)+'\n')
        assert receipt['pass']
if __name__=='__main__':
    main()
