"""Independent QA of new visual facts before any reconstruction inference."""
import argparse
from types import SimpleNamespace
from time import perf_counter
from pathlib import Path
from engine import (ROOT,HOME,Admission,setup,read,append,save,sha,verify,
                    runtime_e8,qa_generate,torch)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--preflight',action='store_true')
    a=p.parse_args()
    cfg=read(HOME/'experiment_config.json')
    run=ROOT/'run100'
    selection=cfg['candidates']
    for c in selection:verify(c)
    if a.preflight:
        print(len(selection),'structure-verified QA candidates')
        raise SystemExit
    receipt=ROOT/'profile/weight_verification.json'
    assert sha(receipt)==cfg['weight_receipt_sha256']
    a.out.mkdir(exist_ok=False)
    options=SimpleNamespace(images=ROOT/'images',weight_receipt=receipt)
    with (a.out/'run_log.txt').open('x') as log,(a.out/'qa_results.jsonl').open('x') as out,Admission(ROOT/'gpu_locks',log):
        tok,m,proc=setup(options,run,read(run/'manifest.json'))
        for c in selection:
            torch.cuda.reset_peak_memory_stats()
            start=perf_counter()
            with torch.inference_mode():
                embedding,geo=runtime_e8.prefill(m,tok,proc,dict(c['image_row'],prompt=c['question']))
                torch.cuda.synchronize()
                prefill=perf_counter()-start
                start=perf_counter()
                ans=qa_generate(m,tok,embedding,dict(L=32,B=32,S=32))
            append(out,dict(image_id=c['image_id'],frame=c['frame'],question=c['question'],answer=ans['text'],
                            ids=ans['ids'],nfe=ans['nfe'],prefill_count=1,prefill_time=prefill,
                            vis_prefill_sha=geo['prompt_embedding_sha256'],gen_time=perf_counter()-start,
                            peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20))
            out.flush()
    save(a.out/'complete.json',dict(candidates=len(selection),config_sha256=sha(HOME/'experiment_config.json')))
