"""Run the unchanged EXP24 C6 stack over one shard of the frozen question panel."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import time
from types import SimpleNamespace

ROOT = Path.cwd()
HERE = ROOT / 'EXP33'
sys.path.insert(0, str(ROOT/'EXP24'))
import pool_runner as c6

CONFIG = dict(L=256,B=32,S=None,tau=.90)
C6_OBSERVER_SHA = 'c3662cb62998860f12e89c8ffd56ff056bd2717145be1e6d5a8734a9cc3b998a'

def atomic_json(path, value):
    tmp = path.with_suffix('.partial.json')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    tmp.replace(path)

def frame_gate(r):
    frames = r['trace']
    assert frames[0]['before'] == [c6.MASK]*256
    over = 0
    for i, f in enumerate(frames):
        before, after = f['before'], f['after']
        if i:
            assert before==frames[i-1]['after']
        assert all(before[j]==c6.MASK or before[j]==f['virtual'][j] for j in range(256))
        assert f['mask']==[j for j in range(256) if before[j]==c6.MASK]
        assert f['selected']==[j for j,v in f['writes']] and f['planned']==after
        changes=dict(f['writes'])
        assert all(after[j]==changes.get(j,before[j]) for j in range(256))
        assert all(j in f['eligible'] and f['virtual'][j]==v for j,v in changes.items())
        assert changes
        if f['fallback']:
            assert len(changes)==1
        else:
            assert all(p>=CONFIG['tau'] for p in f['commit_probabilities'])
        over+=len(changes)>1
    assert frames[-1]['after']==r['raw_ids']
    final=frames[-1]['after']
    stop=final.index(c6.EOT) if c6.EOT in final else len(final)
    assert final[:stop]==r['ids']
    return over

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--tag',required=True)
    cli.add_argument('--offset',type=int,required=True)
    cli.add_argument('--stride',type=int,required=True)
    cli.add_argument('--keep-resident',action='store_true')
    a=cli.parse_args()
    panel_file=HERE/'frozen_panel.json'
    panel=c6.read(panel_file)
    seal=c6.sha(panel_file)
    assert len(panel['panel'])==60 and 0<=a.offset<a.stride
    assert c6.sha(Path(c6.__file__))==C6_OBSERVER_SHA
    assert c6.sha(ROOT/'profile/paper_model/tokenizer.json')==panel['tokenizer_sha256']
    source = ROOT/'run100'
    model_manifest=c6.read(source/'manifest.json')
    assert model_manifest['model_revision_sha256']==panel['model_revision_sha256']
    for i in {row['image']:row['image_sha256'] for row in panel['panel']}.items():
        assert c6.sha(HERE/'images'/i[0])==i[1]
    jobs,paths=HERE/'jobs',HERE/'paths'
    paths.mkdir(exist_ok=True)
    marker=jobs/f'{a.tag}.json'
    logger=jobs/f'{a.tag}.jsonl'
    args=SimpleNamespace(images=HERE/'images',weight_receipt=ROOT/'profile/weight_verification.json')
    uuid=os.environ['CUDA_VISIBLE_DEVICES']
    heartbeat=dict(host=socket.gethostname(),gpu_uuid=uuid,pid=os.getpid(),panel_sha256=seal,
                   assigned=[r['question_id'] for r in panel['panel'][a.offset::a.stride]],committed_this_attempt=0)
    atomic_json(marker,dict(heartbeat,status='WAITING_FOR_ADMISSION'))
    try:
        with logger.open('x') as log,c6.Admission(ROOT/'gpu_locks',log),c6.torch.inference_mode():
            tok,model,proc=c6.setup(args,source,model_manifest)
            count=[0]
            def verify_no_cache(module,args,kw):
                assert kw.get('past_key_values') is None and kw.get('attention_mask') is None
                assert not kw.get('use_cache',False)
                count[0]+=1
            hook=model.model.register_forward_pre_hook(verify_no_cache,with_kwargs=True)
            try:
                # First assigned fresh question is the structural smoke and remains the official path.
                for row in panel['panel'][a.offset::a.stride]:
                    i=row['question_id']
                    outfile=paths/f'{i:03d}.json.gz'
                    if outfile.exists():
                        old=c6.read(outfile)
                        assert old['panel_sha']==seal and old['question_id']==i and old['status']=='COMPLETE'
                        continue
                    atomic_json(marker,dict(heartbeat,status='GENERATING',question_id=i,started_at=time.time()))
                    start=time.perf_counter()
                    c6.torch.cuda.reset_peak_memory_stats()
                    embeds,geometry=c6.runtime_e8.prefill(model,tok,proc,row)
                    c6.torch.cuda.synchronize()
                    prefill=time.perf_counter()-start
                    result=c6.run_path(model,tok,embeds,CONFIG,c6.Observer(.90),count)
                    status=c6.trajectory(result,CONFIG)
                    parallel=frame_gate(result)
                    assert status=='COMPLETE'
                    c6.pack(outfile,dict(result,config='C6',S_nominal=256,**row,status=status,
                            panel_sha=seal,geometry=geometry,prefill_s=prefill,host=socket.gethostname(),
                            gpu_uuid=uuid,torch_version=c6.torch.__version__,
                            model_revision_sha=panel['model_revision_sha256'],
                            peak_reserved_mib=c6.torch.cuda.max_memory_reserved()/2**20,
                            extra_lm_forwards=0,parallel_forwards=parallel,judge='PENDING'))
                    log.write(json.dumps(dict(question_id=i,status=status,nfe=result['nfe'],
                              seconds=result['generation_seconds'],peak_reserved_mib=c6.torch.cuda.max_memory_reserved()/2**20,
                              parallel_forwards=parallel,sha256=c6.sha(outfile)))+'\n')
                    log.flush()
                    heartbeat['committed_this_attempt']+=1
                    del embeds,result
                atomic_json(marker,dict(heartbeat,status='COMPLETE_RESIDENT' if a.keep_resident else 'COMPLETE'))
                if a.keep_resident:
                    c6.torch.cuda.empty_cache()
                    while not (jobs/f'{a.tag}.release').exists():
                        time.sleep(5)
                    atomic_json(marker,dict(heartbeat,status='COMPLETE_RELEASED'))
            finally:
                hook.remove()
    except Exception as exc:
        previous=c6.read(marker)
        atomic_json(marker,dict(previous,status='FAILED',error=f'{type(exc).__name__}: {exc}'))
        raise

if __name__=='__main__':
    main()
