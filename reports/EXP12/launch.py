"""Run reviewed EXP12 arms and selected visual counterfactuals in separate attempts."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
from PIL import Image
from engine import (ROOT,HOME,Admission,setup,read,append,save,sha,verify,
                    runtime_e8,torch,run_state,js_log,NativeParityError)

def visual_embed(model,tok,proc,case,manifest,condition,folder):
    original=case['image_row'];geo=case['geometry']
    with torch.inference_mode():
        if condition=='Real':
            emb,obs=runtime_e8.prefill(model,tok,proc,original)
            if obs['prompt_embedding_sha256']!=geo['prompt_embedding_sha256']:
                raise ValueError(f"Native prefill differs: observed {obs['prompt_embedding_sha256']}")
        elif condition=='Mismatched':
            donor=next(x for x in manifest['panel'] if x['image_id']==case['donor'])
            with Image.open(ROOT/'images'/donor['image']) as im:
                assert list(im.size)==geo['size']
            emb,obs=runtime_e8.prefill(model,tok,proc,original,image_name=donor['image'],image_sha=donor['image_sha256'])
        else:
            with TemporaryDirectory(dir=folder) as td:
                output=Path(td)/'control.png'
                if condition=='Blank':
                    Image.new('RGB',tuple(geo['size'])).save(output)
                elif condition=='Target-region Occlusion':
                    with Image.open(ROOT/'images'/original['image']) as loaded:
                        im=loaded.convert('RGB')
                    box=case['occlusion_box'];assert all(type(i)==int for i in box)
                    assert 0<=box[0]<box[2]<=im.width and 0<=box[1]<box[3]<=im.height
                    im.paste((127,127,127),tuple(box));im.save(output)
                else:raise ValueError(condition)
                parent=runtime_e8.IMAGES
                runtime_e8.IMAGES=output.parent
                try:
                    emb,obs=runtime_e8.prefill(model,tok,proc,original,image_name=output.name,image_sha=sha(output))
                finally:runtime_e8.IMAGES=parent
        for k in ('size','processed_shapes','g0','vision_start','vision_end','raw_input_ids','full_prompt'):
            assert obs[k]==geo[k],(condition,k)
        torch.cuda.synchronize()
    return emb,obs

def write(stream,row):
    append(stream,row);stream.flush()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--selection',type=Path,required=True)
    p.add_argument('--stage',choices=['span','visual'],required=True)
    args=p.parse_args()
    cfg=read(HOME/'experiment_config.json')
    plan=read(args.selection)
    assert plan['config_sha256']==sha(HOME/'experiment_config.json')
    assert plan['qa_sha256']==sha(Path(plan['qa_file']))
    by_image={c['image_id']:c for c in cfg['candidates']}
    cases=[dict(by_image[x['image_id']],**{k:v for k,v in x.items() if k!='image_id'}) for x in plan['qualified']]
    assert cases and all(c['qa_correctness']=='CORRECT' for c in cases)
    for c in cases:verify(c)
    if args.stage=='visual':
        assert plan['span_results_sha256']==sha(Path(plan['span_results_file']))
    args.out.mkdir(exist_ok=False)
    run=ROOT/'run100'; manifest=read(run/'manifest.json')
    receipt=ROOT/'profile/weight_verification.json'
    assert cfg['weight_receipt_sha256']==sha(receipt)
    opt=SimpleNamespace(images=ROOT/'images',weight_receipt=receipt)
    with (args.out/'run_log.txt').open('x') as log, (args.out/'results.jsonl').open('x') as out, Admission(ROOT/'gpu_locks',log):
        tok,m,proc=setup(opt,run,manifest)
        first_native=True
        for c in cases:
            native=verify(c)
            start=perf_counter()
            try:
                emb,geo=visual_embed(m,tok,proc,c,manifest,'Real',args.out)
            except ValueError as e:
                write(out,dict(image_id=c['image_id'],stage=args.stage,status='BLOCKED_PREFILL_MISMATCH',
                               error=str(e),nfe=0,prefill_count=1));continue
            prefill_s=perf_counter()-start
            if args.stage=='span':
                try:
                    base,_=run_state(m,tok,emb,c,native,'A',reuse_suffix=not first_native)
                except NativeParityError as problem:
                    write(out,dict(image_id=c['image_id'],stage='span',arm='A',status='BLOCKED_NATIVE_PARITY',
                                   nfe=problem.nfe,prefill_count=1,error=str(problem)))
                    del emb
                    continue
                first_native=False
                write(out,dict(base,stage='span',prefill_count=1,prefill_s=prefill_s,
                               prefill_sha=geo['prompt_embedding_sha256'],native_parity=True))
                for arm in ('B','C','D','E'):
                    scope=c['positions']['B' if arm=='E' else arm]
                    suppress=c['reference_positions'] if arm=='E' else ()
                    row,_=run_state(m,tok,emb,c,native,arm,positions=scope,suppressed=suppress)
                    write(out,dict(row,stage='span',prefill_sha=geo['prompt_embedding_sha256']))
                if c.get('oracle'):
                    anchor=c['oracle']
                    row,_=run_state(m,tok,emb,c,native,'Oracle',positions=c['positions'][anchor['scope']],anchor=(anchor['positions'],anchor['ids']))
                    write(out,dict(row,stage='context',oracle_control_arm=anchor['scope'],prefill_sha=geo['prompt_embedding_sha256']))
            else:
                arm=c['visual_arm'];scope=c['positions'][arm];d0=None
                witness=tok.encode(c['full_witness'],add_special_tokens=False)
                lo,hi=min(scope),max(scope)+1
                assert len(witness)==len(native['ids']) and witness[:lo]==native['ids'][:lo] and witness[hi:]==native['ids'][hi:]
                hint=witness[lo:hi]
                query=scope
                for condition in ('Real','Blank','Mismatched','Target-region Occlusion'):
                    if condition=='Mismatched' and not c.get('donor') or condition=='Target-region Occlusion' and not c.get('occlusion_box'):
                        write(out,dict(image_id=c['image_id'],stage='visual',condition=condition,status='NOT_RUN_CONTROL_MISSING',nfe=0,prefill_count=0))
                        continue
                    if condition!='Real':
                        del emb
                        start=perf_counter()
                        emb,geo=visual_embed(m,tok,proc,c,manifest,condition,args.out)
                        prefill_s=perf_counter()-start
                    r,dist=run_state(m,tok,emb,c,native,arm,positions=scope,probe=(query,hint),reuse_suffix=False)
                    if d0 is None:d0=dist
                    if condition=='Real':assert r['raw_ids']==c['real_raw_ids']
                    r['probe']['js']=js_log(dist,d0).clamp_min(0).tolist()
                    write(out,dict(r,stage='visual',condition=condition,prefill_sha=geo['prompt_embedding_sha256'],
                                   prefill_count=1,prefill_s=prefill_s))
            del emb
    save(args.out/'complete.json',dict(cases=len(cases),selection_sha256=sha(args.selection),stage=args.stage))
