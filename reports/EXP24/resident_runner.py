"""Keep one admitted model resident while processing authorized EXP24 batches."""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import socket
import sys
from time import perf_counter, sleep
from types import SimpleNamespace

import pool_runner as p

def atom(path, text):
    pending=path.with_name(path.name+'.tmp')
    pending.write_text(text)
    pending.replace(path)

@contextmanager
def control(path):
    with path.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        yield

def main():
    tag,pid_path,initial=sys.argv[1:]
    pid_file=Path(pid_path)
    jobs=pid_file.parent
    mailbox=jobs/f'{tag}.next'
    guard=jobs/f'{tag}.control'
    card=os.environ['CUDA_VISIBLE_DEVICES']
    prefix=f'{os.getppid()} {card} '
    manifest=p.read(p.H/'sample_manifest.json')
    seal=p.sha(p.H/'sample_manifest.json')
    panel={r['image_id']:r for r in manifest['panel']}
    model_root=p.ROOT/'run100'
    native=p.read(model_root/'manifest.json')
    args=SimpleNamespace(images=p.H/'images',weight_receipt=p.ROOT/'profile/weight_verification.json')
    path=p.H/'logs'/f'resident_{tag}.jsonl'
    with path.open('x') as log,p.Admission(p.ROOT/'gpu_locks',log),p.torch.inference_mode():
        tok,model,processor=p.setup(args,model_root,native)
        count=[0]
        def on_forward(_module,_arguments,keywords):
            assert keywords.get('past_key_values') is None and keywords.get('attention_mask') is None
            count[0]+=1
        hook=model.model.register_forward_pre_hook(on_forward,with_kwargs=True)
        try:
            witness=p.H/'pool_witness.json.gz'
            receipt=jobs/f'parity_{socket.gethostname()}.json'
            if witness.exists() and not receipt.exists():
                reference=p.read(witness)
                embed,geo=p.runtime_e8.prefill(model,tok,processor,panel[reference['image_id']])
                assert geo['prompt_embedding_sha256']==reference['geometry']['prompt_embedding_sha256']
                check=p.run_path(model,tok,embed,dict(L=256,B=32,S=None,tau=.9),p.Trace(.9,False),count)
                p.parity(reference,check)
                atom(receipt,json.dumps(dict(image_id=reference['image_id'],nfe=check['nfe'],model=native['model_revision_sha256'])))
                del embed
            work=initial
            while True:
                if work=='STOP':
                    return
                config,raw_ids=work.split(':',1)
                smoke=config=='C7SMOKE'
                config='C7' if smoke else config
                assert config in ('C6','C7')
                tau=.90 if config=='C6' else .80
                target=p.H/'paths'/config
                target.mkdir(parents=True,exist_ok=True)
                smoke_file=target/'smoke_receipt.json'
                if not smoke:
                    approved=p.read(smoke_file)
                    assert approved['pass'] and approved['panel_sha']==seal
                approvals=[]
                for index,i in enumerate(map(int,raw_ids.split(','))):
                    image=panel[i]
                    output=target/f'{i}.json.gz'
                    if output.exists():
                        past=p.read(output)
                        assert past['panel_sha']==seal and past['config']==config
                        if not smoke:
                            continue
                        assert past['status']=='COMPLETE' and (index!=0 or past['smoke_extra_nfe']>0)
                        approvals.append(dict(image_id=i,status=past['status'],nfe=past['nfe'],
                                              seconds=past['generation_seconds'],bytes=output.stat().st_size,
                                              smoke_extra_nfe=past['smoke_extra_nfe']))
                        continue
                    start=perf_counter()
                    p.torch.cuda.reset_peak_memory_stats()
                    embeds,geo=p.runtime_e8.prefill(model,tok,processor,image)
                    p.torch.cuda.synchronize()
                    prefill=perf_counter()-start
                    task=dict(L=256,B=32,S=None,tau=tau)
                    run=p.run_path(model,tok,embeds,task,p.Observer(tau),count)
                    status=p.trajectory(run,task)
                    extra=0
                    if smoke and index==0:
                        check=p.run_path(model,tok,embeds,task,p.Trace(tau,False),count)
                        p.parity(run,check)
                        extra=check['nfe']
                    p.pack(output,dict(run,config=config,status=status,panel_sha=seal,geometry=geo,image_id=i,
                           image_sha256=image['image_sha256'],prefill_s=prefill,smoke_extra_nfe=extra,
                           peak_reserved_mib=p.torch.cuda.max_memory_reserved()/2**20,
                           host=socket.gethostname(),torch_version=p.torch.__version__,prompt=image['prompt'],
                           device=card,model_revision_sha=native['model_revision_sha256']))
                    del embeds
                    result=dict(config=config,image_id=i,status=status,nfe=run['nfe'],
                                seconds=run['generation_seconds'],bytes=output.stat().st_size,smoke_extra_nfe=extra)
                    log.write(json.dumps(result)+'\n')
                    log.flush()
                    approvals.append(result)
                    if status!='COMPLETE':
                        raise RuntimeError(f'Incomplete output {config}/{i}')
                if smoke:
                    assert len(approvals)==5
                    atom(smoke_file,json.dumps({'config':config,'panel_sha':seal,'models_sha':native['model_revision_sha256'],
                                               'pass':True,'cases':approvals}))
                with control(guard):
                    atom(pid_file,prefix+'-\n')
                while True:
                    with control(guard):
                        if mailbox.exists():
                            work=mailbox.read_text().strip()
                            atom(pid_file,prefix+work+'\n')
                            mailbox.unlink()
                            break
                    sleep(3)
        finally:
            hook.remove()

if __name__=='__main__':
    main()
