"""Supplement only the missing raster-grid measurements on two frozen images."""
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from statistics import mean
import argparse,io,json,time
from gpu_worker import ROOT,HERE,load,checked,Attention,BEngine,MASK,torch,Admission,setup,runtime_e8,predict,parity
from spatial_grid import local_grid

def capture(model,tok,emb,geo,image,native,step,indices):
    fr=native['trace'][step-1]
    stream=io.StringIO()
    a=Attention(model,emb,geo,tok,image,stream,{step:{j:[] for j in indices}})
    a.forward=step-1
    a.begin(fr['before'],fr['block_start'],fr['block_end'])
    with a.installed():
        lp=predict(BEngine(model,emb),fr['before'])
    a.finish()
    error=parity(fr['before'],fr['eligible'],lp,fr)
    return a,local_grid(geo,a.visual),error

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    out=p.parse_args().out
    out.mkdir(exist_ok=False,parents=True)
    source=load(HERE/'panel26.json')['panel']
    panel={r['image_id']:r for r in load(ROOT/'EXP24/sample_manifest.json')['panel']}
    with (out/'admission.jsonl').open('x') as log,(out/'raw.jsonl').open('x') as f,Admission(ROOT/'gpu_locks',log),torch.inference_mode():
        def emit(r):f.write(json.dumps(r,separators=(',',':'))+'\n');f.flush()
        tok,model,processor=setup(SimpleNamespace(images=ROOT/'EXP24/images',weight_receipt=ROOT/'profile/weight_verification.json'),
                                  ROOT/'run100',load(ROOT/'run100/manifest.json'))
        for c in source:
            i=c['image_id']
            if not c.get('occlusion'):continue
            native=checked(c,panel)
            image=panel[i]
            emb,geo=runtime_e8.prefill(model,tok,processor,image)
            assert geo['prompt_embedding_sha256']==native['geometry']['prompt_embedding_sha256']
            coords={j:fr['forward'] for fr in native['trace'] for j,v in fr['writes']}
            r,t=c['reference'],c['target']
            related=[]
            for rr,tt in zip(r,t):
                if native['ids'][rr]!=native['ids'][tt] or native['trace'][c['frame']-1]['before'][tt]!=MASK:
                    continue
                if not tok.decode([native['ids'][rr]],skip_special_tokens=False).strip().isalpha():
                    continue
                related.append((rr,tt))
            # Up to three positions, chosen by centrality, from actual matching Token IDs.
            pairs=sorted(related,key=lambda p:abs(p[1]-(t[0]+t[-1])/2))[:3]
            todo=defaultdict(dict)
            for rr,tt in pairs:
                todo[coords[rr]][rr]='reference'
                todo[c['frame']][tt]='repeat'
                if c['frame']+1<=native['nfe'] and native['trace'][c['frame']]['before'][tt]==MASK:
                    todo[c['frame']+1][tt]='repeat_next'
            for step,queries in sorted(todo.items()):
                start=time.perf_counter()
                a,grid,err=capture(model,tok,emb,geo,image,native,step,sorted(queries))
                key_to_index={k:v for v,k in enumerate(a.visual)}
                local_index=[key_to_index[x[0]] for x in grid['positions']]
                emit(dict(image_id=i,step=step,phase='parity',nfe=1,error=err,time=time.perf_counter()-start,
                          local_shape=grid['local_shape']))
                for (layer,q),(weights,valid) in a.next.items():
                    ids=[j for j,k in enumerate(valid) if k]
                    if not ids:continue
                    local=weights[ids][:,local_index]
                    masses={}
                    for tag,roi in c['occlusion'].items():
                        ax,ay,bx,by=roi['box']
                        mask=[k for k,(_,x,y) in enumerate(grid['positions']) if ax<=x<bx and ay<=y<by]
                        masses[tag]=float(local[:,mask].sum(-1).mean())
                    emit(dict(image_id=i,step=step,phase='grid',query=q,role=queries[q],layer=layer,
                              original_id=native['ids'][q],token=tok.decode([native['ids'][q]],skip_special_tokens=False),
                              local_share=float(local.sum(-1).mean()),roi_mass=masses,
                              # Means of Head-normalized visual distributions, local raster only.
                              heat=local.mean(0).tolist(),local_shape=grid['local_shape']))
            del emb
    (out/'complete.json').write_text('{"status":"COMPLETE"}\n')
if __name__=='__main__':main()
