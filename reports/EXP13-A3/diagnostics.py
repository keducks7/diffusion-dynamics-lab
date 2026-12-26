"""Matched reference visibility and five-way visual probes on frozen A3 states."""
import argparse
from pathlib import Path
from types import SimpleNamespace
from PIL import Image
from diagnostic_worker import ROOT,Admission,BEngine,append,read,runtime_e8,save,setup,sha,torch,verify,run,target_inspection
from observe import js_log

def query(model,emb,state,positions,old):
    engine=BEngine(model,emb)
    top,p,logs,confidence=engine.predict(state,'a3_diagnostic')
    return target_inspection(logs,top,state,positions,old),logs[positions].detach().cpu()

def main():
    parse=argparse.ArgumentParser()
    parse.add_argument('--mode',choices=['context','visual'],required=True)
    parse.add_argument('--out',type=Path,required=True)
    args=parse.parse_args()
    exp=ROOT/'EXP13-A3'
    config=read(exp/'diagnostic_plan.json')
    cases={r['image_id']:r for r in read(exp/'frozen_panel.json')['cases']}
    manifest=read(ROOT/'run100/manifest.json')
    out=args.out
    out.mkdir(exist_ok=False)
    with (out/'admission.jsonl').open('x') as log,(out/'results.jsonl').open('x') as records,Admission(ROOT/'gpu_locks',log),torch.inference_mode():
        opt=SimpleNamespace(weight_receipt=ROOT/'profile/weight_verification.json',images=ROOT/'images')
        tok,m,proc=setup(opt,ROOT/'run100',manifest)
        drivers=config['visual'] if args.mode=='visual' else [config['context']]
        for spec in drivers:
            i=spec['image_id']; case=cases[i]
            native,image=verify(case,manifest)
            state=native['trace'][case['frame']-1]['before']
            real,geo=runtime_e8.prefill(m,tok,proc,image)
            assert geo['prompt_embedding_sha256']==native['geometry']['prompt_embedding_sha256']
            old=dict(zip(case['target_span'],case['target_token_ids'],strict=True))
            # Also probe the explicitly matched ordinary positions as a separate stratum.
            controls=list(case['matched'].values())
            old.update({j:native['trace'][case['frame']-1]['virtual'][j] for j in controls})
            targets=sorted(set(case['target_span'])&set(case['active_writable']))
            if args.mode=='context':
                for k,js in [('unaltered',[])]+[(k,spec[k]) for k in ('single_reference','all_references','single_control','all_control')]:
                    assert all(state[j]!=126336 for j in js)
                    row=run(m,tok,real,case,native,'D',4,context=js)
                    append(records,dict(row,condition=k,hidden_position_count=len(js),hidden_positions=js))
                    records.flush()
                continue
            target_size=geo['size']; regions=[spec['target'],spec['control']]
            assert all(x[2]-x[0]==regions[0][2]-regions[0][0] and x[3]-x[1]==regions[0][3]-regions[0][1] for x in regions)
            positions=targets+controls
            base=None
            for k in ('real','blank','mismatch','target','random'):
                if k=='real':emb,obs=real,geo
                else:
                    original=runtime_e8.IMAGES
                    name=f'{i}_{k}.png'
                    path=out/name
                    if k=='blank':
                        Image.new('RGB',tuple(target_size)).save(path)
                    elif k=='mismatch':
                        donor=original/spec['donor_path']
                        assert sha(donor)==spec['donor_sha']
                        with Image.open(donor) as im:
                            assert list(im.size)==target_size
                            im.convert('RGB').save(path)
                    else:
                        with Image.open(original/image['image']) as im:
                            changed=im.convert('RGB')
                        box=spec[k if k=='target' else 'control']
                        changed.paste((127,127,127),tuple(box))
                        changed.save(path)
                    runtime_e8.IMAGES=path.parent
                    try:emb,obs=runtime_e8.prefill(m,tok,proc,image,image_name=name,image_sha=sha(path))
                    finally:runtime_e8.IMAGES=original
                    for field in ('size','processed_shapes','g0','vision_start','vision_end','raw_input_ids','full_prompt'):
                        assert obs[field]==geo[field], (k,field)
                info,dist=query(m,emb,state,positions,old)
                if k=='real':base=dist
                for q,js,bv,dv in zip(info,js_log(dist,base).tolist(),base,dist,strict=True):
                    q.update(js=js,role='repeat' if q['position'] in targets else 'ordinary',
                             top5_delta_from_real=[float(dv[v]-bv[v]) for v in q['top5_ids']])
                    q['top5_delta_from_real']=[x if abs(x)!=float('inf') else None for x in q['top5_delta_from_real']]
                append(records,dict(image_id=i,condition=k,positions=positions,predictions=info,prefill_sha=obs['prompt_embedding_sha256'],nfe=1))
                records.flush()
                del emb
    save(out/'complete.json',dict(mode=args.mode,cases=len(drivers)))

if __name__=='__main__':main()
