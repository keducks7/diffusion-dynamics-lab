import argparse,functools,json,os,runpy,sys,time,fcntl
from pathlib import Path
from common import NativeTrace,metrics,seed,sha,temporal,wait_gpu,write
P=Path('/root/lkd/dLLM-dVLM-Phenomena');R=P/'outputs/p2';C=Path('/root/lkd/cota-22938')

def condition(steps,method,limit,try_lock=False):
    locks=R/'locks';locks.mkdir(parents=True,exist_ok=True)
    with (locks/f'n{limit}_{method}_S{steps}.lock').open('a') as lock:
        print('ACQUIRE CONDITION LOCK',limit,method,steps,flush=True)
        try:fcntl.flock(lock,fcntl.LOCK_EX | (fcntl.LOCK_NB if try_lock else 0))
        except BlockingIOError:return 75
        return run_condition(steps,method,limit)

def run_condition(steps,method,limit):
    out=R/f'n{limit}'/f'{method}_S{steps}'
    if (out/'complete.json').exists():return
    assert os.environ.get('CUDA_VISIBLE_DEVICES') in {'0', '1', 'GPU-44853dfb-e267-2e10-7ee9-6975defd241a', 'GPU-a7b40a0b-f8ae-ba63-38ed-34e883b2aa1a', 'GPU-414d7da1-5e47-6fae-b8a9-46f93559a9fa', 'GPU-1bc078dd-2396-2204-c831-dfc0152bcc0a', '2', '3'}, 'Latest user policy permits idle GPU0/1/2/3'
    if out.exists():raise RuntimeError(f'Incomplete output retained; inspect before resume: {out}')
    out.mkdir(parents=True)
    import torch
    write(out/'execution.json',dict(cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),process_pid=os.getpid(),device_name=torch.cuda.get_device_name(0),started_unix=time.time(),timing_note='Concurrency and physical GPU must be considered; elapsed time is not a controlled cross-device speed benchmark.'))
    from llava.model import builder
    original_load=builder.load_pretrained_model
    def loader(*args,**kwargs):
        result=original_load(*args,**kwargs);tok,model=result[:2];native=model.generate
        inspect=__import__('inspect');source=Path(inspect.getsourcefile(inspect.unwrap(model.generate_with_embeds)))
        write(out/'source.json',dict(file=str(source),sha256=sha(source)))
        def observed(*a,**kw):
            state=NativeTrace('p2');counter=model.model.register_forward_pre_hook(lambda m,a:state.forward())
            seed();torch.cuda.synchronize();start=time.perf_counter();reference=native(*a,**kw);torch.cuda.synchronize();reference_seconds=time.perf_counter()-start;nfe_reference=state.nfe
            state.nfe=0;handles=[]
            for layer_id,layer in enumerate(model.model.layers):
                def projection(m,args,lid=layer_id):
                    import inspect,linecache
                    frame=inspect.currentframe().f_back;caller=None
                    while frame:
                        filename=frame.f_code.co_filename
                        if filename.endswith(('cache_hook_LLaDA_V.py','modeling_llada.py')):
                            caller=dict(file=filename,function=frame.f_code.co_name,line=frame.f_lineno,statement=linecache.getline(filename,frame.f_lineno).strip());break
                        frame=frame.f_back
                    state.projections.append(dict(forward=state.nfe,layer=lid,query_tokens=int(args[0].shape[-2]),caller=caller))
                handles.append(layer.self_attn.q_proj.register_forward_pre_hook(projection))
            from llava.hooks import cache_hook_LLaDA_V as hook
            refresh=hook.refresh_index
            def logged_refresh(*ra,**rk):
                idx=refresh(*ra,**rk);layer=rk.get('layer_id',ra[3] if len(ra)>3 else 0)
                state.refresh.append(dict(forward=state.nfe,layer=int(layer),positions=idx.detach().cpu().tolist()));return idx
            hook.refresh_index=logged_refresh
            seed();torch.cuda.synchronize();start=time.perf_counter()
            try:
                with state:result=native(*a,**kw)
                torch.cuda.synchronize();traced_seconds=time.perf_counter()-start
            finally:
                counter.remove();hook.refresh_index=refresh
                for h in handles:h.remove()
            ids=result[0].detach().cpu().tolist();equal=ids==reference[0].detach().cpu().tolist()
            if not equal:raise RuntimeError('Read-only observer changed native output IDs')
            if not state.rows:raise RuntimeError('Sampler commit trace empty; source compatibility failed')
            if state.nfe!=nfe_reference:raise RuntimeError('Observer changed forward budget')
            score=metrics(ids,tok,{tok.convert_tokens_to_ids('<|eot_id|>')},126336)
            row=dict(sample_index=len(list((out/'traces').glob('*.json'))) if (out/'traces').exists() else 0,method=method,steps=steps,ids_equal=True,nfe=state.nfe,nfe_reference=nfe_reference,reference_seconds=reference_seconds,traced_seconds=traced_seconds,metrics=score,temporal=temporal(score,state.rows,126336),trace=state.rows,refresh=state.refresh,projections=state.projections)
            write(out/'traces'/f'{row["sample_index"]:03d}.json',row)
            return result
        model.generate=observed;return result
    builder.load_pretrained_model=loader
    arm=['--mode','baseline']
    if method!='Vanilla':arm=['--mode','dllm_cache']
    if method=='CoTA':arm+=['--ctae_mode','gated','--ctae_sigma','5','--ctae_gamma','0.5','--ctev_mode','ctx','--ctev_lambda','0.75','--ctev_window','1']
    if method=='CoTA++':arm+=['--ctae_mode','reroute_q','--stitch_lo','24','--stitch_hi','31','--ctar_theta','1','--dar_r','4','--dar_mode','legacy','--ctev_mode','ctx','--ctev_lambda','0.25','--ctev_window','5']
    sys.argv=['paper_driver','--images',str(R/'images100.json'),'--length','128','--block','128','--steps',str(steps),'--limit',str(limit),'--out',str(out/'native'),*arm]
    try:runpy.run_path(str(C/'paper_driver.py'),run_name='__main__')
    finally:builder.load_pretrained_model=original_load
    traces=list((out/'traces').glob('*.json'));assert len(traces)==limit
    write(out/'complete.json',dict(n=limit,steps=steps,method=method))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--gpu',type=int,default=0);ap.add_argument('--condition',nargs=3);ap.add_argument('--formal-worker',action='store_true');ap.add_argument('--pool-worker',action='store_true');ap.add_argument('--try-condition',action='store_true');a=ap.parse_args()
    if a.condition:sys.exit(condition(int(a.condition[0]),a.condition[1],int(a.condition[2]),a.try_condition) or 0)
    if a.pool_worker:
        assert a.gpu in [0,1,2,3]
        assert json.loads((R/'gate20.json').read_text())['status']=='passed'
        import subprocess
        cells=[(s,m) for s in [32,64,128] for m in ['Vanilla','Cache','CoTA','CoTA++']]
        while True:
            pending=[(s,m) for s,m in cells if not (R/'n100'/f'{m}_S{s}'/'complete.json').exists()]
            if not pending:break
            worked=False
            for steps,method in pending:
                if (R/'n100'/f'{method}_S{steps}'/'complete.json').exists():continue
                wait_gpu(a.gpu)
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(a.gpu))
                with (R/f'pool_gpu{a.gpu}_100_{steps}_{method}.log').open('a') as log:
                    rc=subprocess.call([sys.executable,__file__,'--condition',str(steps),method,'100','--try-condition'],env=env,stdout=log,stderr=subprocess.STDOUT)
                if rc==75:continue
                if rc:raise RuntimeError(f'P2 pool condition failed {steps}/{method}; see condition log')
                print('COMPLETE OR REUSED',steps,method,'GPU',a.gpu,flush=True);worked=True
                subprocess.call([sys.executable,str(Path(__file__).with_name('report.py')),'p2'])
                break
            if not worked:time.sleep(15)
        with (R/'locks/finalize.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if not (R/'gate100.json').exists():write(R/'gate100.json',dict(status='passed',conditions=12,samples_per_condition=100,output_id_equivalence='all paired generations',orchestration='per-condition nonblocking flock pool'))
        return
    if a.formal_worker:
        assert a.gpu in [0,1,2,3], 'Latest user policy permits idle GPU0/1/2/3'
        assert json.loads((R/'gate20.json').read_text())['status']=='passed'
        import subprocess
        for steps in [64,128]:
            for method in ['Cache','CoTA','CoTA++']:
                if (R/'n100'/f'{method}_S{steps}'/'complete.json').exists():continue
                wait_gpu(a.gpu)
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(a.gpu))
                print('START AUX P2',100,steps,method,'GPU',a.gpu,flush=True)
                with (R/f'aux_gpu{a.gpu}_100_{steps}_{method}.log').open('a') as log:
                    rc=subprocess.call([sys.executable,__file__,'--condition',str(steps),method,'100'],env=env,stdout=log,stderr=subprocess.STDOUT)
                subprocess.call([sys.executable,str(Path(__file__).with_name('report.py')),'p2'])
                if rc:raise RuntimeError(f'P2 auxiliary condition failed {steps}/{method}')
        return
    R.mkdir(parents=True,exist_ok=True)
    spec=json.loads((C/'paper_images500.json').read_text());spec['files']=spec['files'][:100];spec['n']=100
    write(R/'images100.json',spec)
    write(R/'protocol.json',dict(L=128,B=128,Steps=[32,64,128],seed=0,selection='first100 of unfiltered author seed42 fixed pool',methods=['Vanilla','Cache','CoTA','CoTA++'],timing='untraced native replay; traced overhead separately reported',refresh_definition='adaptive refresh indices per layer; total q-projection tokens additionally recorded',compatibility='native top-k can commit4/2/1 tokens per step; no sampler adaptation',quality='no image quality judge configured; no semantic quality claims'))
    import subprocess
    for n in [20,100]:
        for steps in [32,64,128]:
            for method in ['Vanilla','Cache','CoTA','CoTA++']:
                out=R/f'n{n}'/f'{method}_S{steps}'
                if (out/'complete.json').exists():continue
                wait_gpu(a.gpu)
                print('START P2',n,steps,method,flush=True)
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(a.gpu))
                with (R/f'{n}_{steps}_{method}.log').open('a') as log:
                    rc=subprocess.call([sys.executable,__file__,'--condition',str(steps),method,str(n)],env=env,stdout=log,stderr=subprocess.STDOUT)
                subprocess.call([sys.executable,str(Path(__file__).with_name('report.py')),'p2'])
                if rc:raise RuntimeError(f'P2 failed: n{n}/{method}/S{steps}, see log')
        write(R/f'gate{n}.json',dict(status='passed',conditions=12,samples_per_condition=n,output_id_equivalence='all samples'))

if __name__=='__main__':main()
