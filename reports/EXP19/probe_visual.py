"""Same-state EXP19 probe and gated image-only or unchanged-Anchor reconstruction."""
import argparse
import hashlib
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

ROOT=Path.cwd()
WORK=ROOT/'EXP19'
sys.path.insert(0,str(ROOT/'VEGR-v0'))
from run import Admission,BEngine,EOT,MASK,append,pick,prefill,read,save,setup,sha,sparse_decode,torch,verify
from engine import runtime_e8,js_log

ARMS=('real','target','control','occlusion')

def asset_case(row):
    c=row['case']
    if not Path(c['source_path']).is_file():
        c=dict(c,source_path=str(ROOT/'run100/groups/block32_threshold_090/measured'/Path(c['source_path']).name))
    return c

def checked_inputs(row):
    c=asset_case(row)
    native=verify(c)
    span=c['positions']['D']
    before=c['before'].copy()
    assert [native['ids'][j] for j in span]==row['old_ids']
    for j in c['remasked']['D']:
        before[j]=MASK
    assert all(before[j]==MASK and c['block_start']<=j<c['block_end'] for j in span)
    assert all(before[j]==c['before'][j] for j in range(256) if j not in span)
    for name in ARMS:
        entry=row['arms'][name]
        path=(ROOT/'images' if name=='real' else WORK/'images')/entry['filename']
        assert sha(path)==entry['sha256']
    return c,native,before

def image_prefill(m,tok,proc,c,row,arm):
    start=perf_counter()
    evidence=row['arms'][arm]
    if arm=='real':
        x,geo=prefill(m,tok,proc,c['image_row'])
        assert geo['prompt_embedding_sha256']==c['geometry']['prompt_embedding_sha256']
    else:
        old=runtime_e8.IMAGES
        runtime_e8.IMAGES=WORK/'images'
        try:
            x,geo=runtime_e8.prefill(m,tok,proc,c['image_row'],image_name=evidence['filename'],
                                      image_sha=evidence['sha256'])
        finally:
            runtime_e8.IMAGES=old
    for key in ('size','processed_shapes','g0','vision_start','vision_end','raw_input_ids','full_prompt'):
        assert geo[key]==c['geometry'][key],(c['image_id'],arm,key)
    assert geo['image_sha256']==evidence['sha256']
    torch.cuda.synchronize()
    return x,geo,perf_counter()-start

def metrics(tok,lp,old,oracle,j):
    p=lp.exp()
    ranked,ids=lp.topk(5)
    return dict(position=j,old_id=old,oracle_id=oracle,old_logp=float(lp[old]),oracle_logp=float(lp[oracle]),
                old_p=float(p[old]),oracle_p=float(p[oracle]),old_rank=int((lp>lp[old]).sum())+1,
                oracle_rank=int((lp>lp[oracle]).sum())+1,
                entropy_nats=float(-(lp.nan_to_num(neginf=0)*p).sum()),
                top5_ids=ids.tolist(),top5_p=ranked.exp().tolist(),
                top5_tokens=[tok.decode([t],skip_special_tokens=False) for t in ids.tolist()])

def native_check(m,x,c,native):
    start=perf_counter()
    before=c['before']
    ref=native['trace'][c['frame_index']]
    top,p,lp,conf=BEngine(m,x).predict(before,'parity')
    stop=before.index(EOT) if EOT in before else 256
    eligible=[j for j in range(c['block_start'],min(c['block_end'],stop)) if before[j]==MASK]
    writes,fallback=pick(top,conf,before,eligible)
    top_matches=all(int(top[j])==ref['virtual'][j] for j,t in enumerate(before) if t==MASK)
    del p,lp
    err=max((abs(float(conf[j])-v) for (j,t),v in zip(ref['writes'],ref['commit_probabilities'],strict=True)),default=0)
    torch.cuda.synchronize()
    return dict(parity=top_matches and writes==ref['writes'] and fallback==ref['fallback'] and err<=1e-5,
                top_ids_match=top_matches,commits_match=writes==ref['writes'],fallback_match=fallback==ref['fallback'],
                max_commit_p_delta=err,seconds=perf_counter()-start,physical_nfe=1)

def probe_image(m,tok,proc,row,c,native,before,emit):
    scope=c['positions']['D']
    dists={}
    elapsed={}
    groups={}
    torch.cuda.reset_peak_memory_stats()
    for arm in ARMS:
        x,geo,ps=image_prefill(m,tok,proc,c,row,arm)
        if arm=='real':
            check=native_check(m,x,c,native)
            emit(dict(image_id=c['image_id'],record='native_parity',prefill_sha=geo['prompt_embedding_sha256'],
                      prefill_s=ps,**check))
            if not check['parity']:
                return
        start=perf_counter()
        top,p,lp,conf=BEngine(m,x).predict(before,'probe')
        dist=lp[scope].clone()
        dists[arm]=dist
        observations=[metrics(tok,dist[k],ot,nt,j) for k,(j,ot,nt) in enumerate(zip(scope,row['old_ids'],row['oracle_ids'],strict=True))]
        virtual=[int(top[j]) for j in scope]
        eot=before.index(EOT) if EOT in before else 256
        eligible=[j for j in range(c['block_start'],min(c['block_end'],eot)) if before[j]==MASK]
        writes,fallback=pick(top,conf,before,eligible)
        del top,p,lp,conf,x
        torch.cuda.synchronize()
        elapsed[arm]=perf_counter()-start
        groups[arm]=dict(record='probe',image_id=c['image_id'],arm=arm,frame=c['frame'],
                         state_sha=hashlib.sha256(__import__('json').dumps(before,separators=(',',':')).encode()).hexdigest(),
                         input_g0=geo['g0'],vision_start=geo['vision_start'],vision_end=geo['vision_end'],
                         processed_shapes=geo['processed_shapes'],full_prompt=geo['full_prompt'],
                         image_sha=geo['image_sha256'],prefill_sha=geo['prompt_embedding_sha256'],
                         prefill_s=ps,probe_wall_s=elapsed[arm],physical_nfe=1,
                         target_virtual=tok.decode(virtual,skip_special_tokens=False),target_top1_ids=virtual,
                         observations=observations,planned_write=writes,fallback=fallback,
                         peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    for arm,group in groups.items():
        dv=dists[arm]
        to_real=js_log(dv,dists['real']).clamp_min(0).tolist()
        to_control=js_log(dv,dists['control']).clamp_min(0).tolist()
        for obs,r,n in zip(group['observations'],to_real,to_control,strict=True):
            obs.update(js_vs_real=r,js_vs_control=n)
        emit(group)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=('probe','continue'),default='probe')
    p.add_argument('--preflight',action='store_true')
    p.add_argument('--out',type=Path)
    p.add_argument('--gate',type=Path)
    a=p.parse_args()
    visual=WORK/'frozen_visual_panel.json'
    envelope=read(visual)
    assert envelope['protocol_sha']==sha(WORK/'protocol.json')
    if a.mode=='continue':
        gate=read(a.gate)
        assert gate['panel_sha']==sha(visual) and gate['protocol_sha']==envelope['protocol_sha'] and gate['passed']
        allowed=set(gate['qualified_image_ids'])
    else:
        allowed={r['image_id'] for r in envelope['rows']}
    inputs=[(row,*checked_inputs(row)) for row in envelope['rows'] if row['image_id'] in allowed]
    if a.preflight:
        print('PREFLIGHT',[(c['image_id'],len(row['core'])) for row,c,_,_ in inputs])
        return
    a.out.mkdir()
    directory=ROOT/'run100'
    opt=SimpleNamespace(images=ROOT/'images',weight_receipt=ROOT/'profile/weight_verification.json')
    with (a.out/'admission.jsonl').open('x') as log,(a.out/'results.jsonl').open('x') as f,Admission(ROOT/'gpu_locks',log),torch.inference_mode():
        tok,m,proc=setup(opt,directory,read(directory/'manifest.json'))
        def emit(x):
            append(f,x)
            f.flush()
        for row,c,n,before in inputs:
            if a.mode=='probe':
                probe_image(m,tok,proc,row,c,n,before,emit)
                continue
            for visual_arm in ('target','control','occlusion'):
                x,geo,ps=image_prefill(m,tok,proc,c,row,visual_arm)
                arms=[({'target':'B','control':'C','occlusion':'D'}[visual_arm],{})]
                if visual_arm=='target':
                    arms.append(('F',{int(j):v for j,v in row['hard'].items()}))
                for arm,hard in arms:
                    r=sparse_decode(c,row,m,tok,x,arm,hard,{}, {})
                    assert all(c['before'][j]==MASK or t==c['before'][j] or j in c['remasked']['D']
                               for j,t in enumerate(r['raw_ids']))
                    emit(dict(r,prefill_s_shared=ps,prefill_sha=geo['prompt_embedding_sha256'],
                              input_g0=geo['g0'],visual_arm=visual_arm,image_sha=geo['image_sha256'],
                              applied_anchor=bool(hard),native_nfe=c['frame']-1+c['archive_remaining_nfe']))
                del x
    save(a.out/'complete.json',dict(panel_sha=sha(visual),mode=a.mode,images=len(inputs)))

if __name__=='__main__':
    main()
