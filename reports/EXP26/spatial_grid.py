"""Validate local Key layout against real newline IDs from spatial_unpad."""
import json,math
from pathlib import Path
H=Path(__file__).resolve().parent
def local_grid(geo,visual):
    ow,oh=geo['size']
    side=27
    candidates=[(w,h) for w in range(384,2305,384) for h in range(384,2305,384)]
    def rank(x):
        w,h=x
        scale=min(w/ow,h/oh)
        eq=min(int(ow*scale)*int(oh*scale),ow*oh)
        return (eq,eq-w*h)
    tw,th=max(candidates,key=rank)
    w,h=tw//384*side,th//384*side
    assert tw//384*(th//384)+1==geo['processed_shapes'][0][0]
    pad_x=pad_y=0
    if ow/oh>w/h:pad_y=(h-int(oh*w/ow))//2
    else:pad_x=(w-int(ow*h/oh))//2
    cw,ch=w-2*pad_x,h-2*pad_y
    factor=math.sqrt(cw*ch/(4*side**2))
    cols,rows=(int(cw//factor),int(ch//factor)) if factor>1.1 else (cw,ch)
    start=geo['vision_start']+side**2;end=geo['vision_end']
    newlines=[start+y*(cols+1)+cols for y in range(rows)]
    expected=[j for j in range(geo['vision_start'],end) if j not in set(newlines)]
    assert end==start+rows*(cols+1) and expected==visual
    # Pixel centers are raster coordinates. SigLIP receptive fields can span the image.
    scale=min(tw/ow,th/oh)
    iw,ih=min(math.ceil(ow*scale),tw),min(math.ceil(oh*scale),th)
    shift_x=(tw-iw)//2;shift_y=(th-ih)//2
    centers=[]
    for y in range(rows):
        for x in range(cols):
            px=((pad_x+(x+.5)*cw/cols)*tw/w-shift_x)*ow/iw
            py=((pad_y+(y+.5)*ch/rows)*th/h-shift_y)*oh/ih
            centers.append([start+y*(cols+1)+x,px,py])
    return dict(base_shape=[side,side],local_shape=[rows,cols],processed_resolution=[tw,th],positions=centers,newline_keys=newlines)

if __name__=='__main__':
    ps=json.loads((H/'evidence/panel26.json').read_text())
    with (H/'evidence/attempt1_26/raw.jsonl').open() as f:
        data=[json.loads(l) for l in f]
    out=[]
    for case in ps['panel']:
        i=case['image_id']
        geometry=next(r['geometry'] for r in data if r['image_id']==i and r.get('arm')=='real')
        keys=next(r['visual_keys'] for r in data if r['image_id']==i and r.get('phase')=='attention_parity')
        try:
            grid=local_grid(geometry,keys)
            out.append(dict(image_id=i,status='INDEX_LAYOUT_PARITY',**grid))
        except (AssertionError,KeyError,ValueError) as e:
            out.append(dict(image_id=i,status='UNVERIFIED',reason=repr(e)))
    (H/'spatial_grid_validation.json').write_text(json.dumps(out,separators=(',',':')))
    print([(r['image_id'],r['status'],r.get('local_shape')) for r in out])
