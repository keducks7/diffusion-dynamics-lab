"""Deterministic same-grid image interventions with immutable SHA receipts."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image,ImageFilter

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def edit(rgb,box,policy,occlusion=False):
    x0,y0,x1,y1=box
    dst=rgb.copy()
    crop=rgb[y0:y1,x0:x1]
    if occlusion:
        keep=np.ones(rgb.shape[:2],dtype=bool)
        keep[y0:y1,x0:x1]=False
        dst[y0:y1,x0:x1]=np.rint(rgb[keep].mean(0)).astype(np.uint8)
        return dst
    y=Image.fromarray(crop).convert('L')
    l=np.asarray(y,dtype=np.float32)
    blur=np.asarray(y.filter(ImageFilter.GaussianBlur(policy['gaussian_radius_px'])),dtype=np.float32)
    dh=policy['contrast_gain']*(l-l.mean())+policy['unsharp_gain']*(l-blur)
    ln,wd=l.shape
    dy=np.minimum(np.arange(1,ln+1),np.arange(ln,0,-1))
    dx=np.minimum(np.arange(1,wd+1),np.arange(wd,0,-1))
    feather=np.minimum(np.minimum(dy[:,None],dx[None,:])/policy['feather_inward_px'],1)
    dst[y0:y1,x0:x1]=np.rint(np.clip(crop+dh[:,:,None]*feather[:,:,None],0,255)).astype(np.uint8)
    return dst

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--panel',type=Path,required=True)
    p.add_argument('--regions',type=Path,required=True)
    p.add_argument('--protocol',type=Path,required=True)
    p.add_argument('--originals',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    policy=json.loads(a.protocol.read_text())
    rectangles=json.loads(a.regions.read_text())
    a.out.mkdir(parents=True,exist_ok=True)
    output=[]
    for r in json.loads(a.panel.read_text())['rows']:
        st=perf_counter()
        c=r['case']
        i=c['image_id']
        rect=rectangles[str(i)]
        path=a.originals/c['image_row']['image']
        assert sha(path)==c['image_sha']
        with Image.open(path) as f:
            rgb=np.asarray(f.convert('RGB'))
        h,w=rgb.shape[:2]
        assert [w,h]==c['geometry']['size']
        for x0,y0,x1,y1 in (rect['target'],rect['control']):
            assert 0<=x0<x1<=w and 0<=y0<y1<=h
        x0,y0,x1,y1=rect['target']
        a0,b0,a1,b1=rect['control']
        assert (x1-x0,y1-y0)==(a1-a0,b1-b0)
        assert min(x1,a1)<=max(x0,a0) or min(y1,b1)<=max(y0,b0)
        arms={'real':dict(filename=path.name,sha256=sha(path),changed_pixels=0)}
        for name,box in [('target',rect['target']),('control',rect['control']),('occlusion',rect['target'])]:
            arr=edit(rgb,box,policy['enhancement'],name=='occlusion')
            mask=np.any(arr!=rgb,axis=-1)
            l,t,rr,b=box
            pixels=int(mask.sum())
            assert pixels>0 and pixels==int(mask[t:b,l:rr].sum())
            filepath=a.out/f'{i}_{name}.png'
            assert not filepath.exists()
            Image.fromarray(arr).save(filepath)
            arms[name]=dict(filename=filepath.name,sha256=sha(filepath),changed_pixels=pixels,
                            mean_abs_rgb_delta_in_box=float(np.abs(arr[t:b,l:rr].astype(np.int16)-rgb[t:b,l:rr]).mean()))
        scope=c['positions']['D']
        core=[j for j in rect['probe_positions'] if r['old_ids'][j-scope[0]]!=r['oracle_ids'][j-scope[0]]]
        assert core and all(str(j) in r['hard'] for j in core)
        output.append(dict(image_id=i,case=c,old_ids=r['old_ids'],oracle_ids=r['oracle_ids'],hard=r['hard'],
                           oracle_fact=r['oracle_fact'],rect=rect,core=core,arms=arms,preparation_s=perf_counter()-st))
    with (a.out.parent/'frozen_visual_panel.json').open('x') as f:
        json.dump(dict(experiment='EXP19',protocol_sha=sha(a.protocol),input_panel_sha=sha(a.panel),rows=output),f,
                  ensure_ascii=False,indent=2)

if __name__=='__main__':
    main()
