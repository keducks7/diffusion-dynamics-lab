from collections import Counter,defaultdict
import csv,json,math
from pathlib import Path
from statistics import mean
H=Path(__file__).resolve().parent
with (H/'evidence/attempt1_spatial/raw.jsonl').open() as f:data=[json.loads(l) for l in f]
grid={r['image_id']:r for r in json.loads((H/'spatial_grid_validation.json').read_text())}
groups=defaultdict(list)
full=data
for r in data:
    if r['phase']=='grid':groups[r['image_id'],r['role']].append(r)
rows=[]
fig=[]
for (i,role),items in sorted(groups.items()):
    size=grid[i]['local_shape']
    width=len(items[0]['heat'])
    assert all(len(x['heat'])==width and x['local_shape']==size for x in items)
    heat=[mean(z) for z in zip(*(r['heat'] for r in items))]
    row=dict(image_id=i,role=role,records=len(items),queries=len({(r['query'],r['step']) for r in items}),
       roi_mean=mean(r['roi_mass']['target'] for r in items),
       control_mean=mean(r['roi_mass']['control'] for r in items),local_mass=mean(r['local_share'] for r in items),
       tokens=' | '.join(sorted({r['token'].strip() for r in items})))
    rows.append(row)
    fig.append(dict(**row,heat=heat,coords=[r[1:] for r in grid[i]['positions']]))
with (H/'spatial_roi_summary.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
print('parity NFE',sum(r.get('nfe',0) for r in full),'grid query layers',sum(r['records'] for r in rows))
for r in rows: print(r)
doc='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>EXP26 · 视觉 Key 栅格</title>
<style>body{font:16px system-ui;max-width:80rem;margin:2rem auto}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(335px,1fr));gap:1rem}canvas{max-width:100%;display:block}</style>
<h1>EXP26 · 局部视觉 Key 栅格</h1><p>暖色表示平均归一化视觉注意力。每小图以各自 98% 分位数设定色阶，表格中的 ROI 比例保留绝对分母。颜色表示栅格 Key 的位置，不推断 SigLIP 感受野边界。</p>
<main id="grid"></main><script>
const rows = __PAYLOAD__;
for(const r of rows){
 const section=document.createElement('section'), img=new Image(), canvas=document.createElement('canvas');
 section.innerHTML='<h2>'+r.image_id+' · '+r.role+'</h2><p>目标区域 '+(100*r.roi_mean).toFixed(1)+'%，同面积非目标区 '+(100*r.control_mean).toFixed(1)+'%</p>';
 section.append(canvas);document.querySelector('main').append(section);
 img.onload=()=>{
  const w=420, s=w/img.width;
  canvas.width=w;canvas.height=img.height*s;
  const ctx=canvas.getContext('2d');ctx.drawImage(img,0,0,canvas.width,canvas.height);
  const v=r.heat.slice().sort((a,b)=>a-b), peak=v[Math.floor(v.length*.98)]||1;
  r.coords.forEach(([x,y],k)=>{
   const alpha=Math.min(.76,.72*(r.heat[k]/peak));
   ctx.fillStyle='rgba(255,83,25,'+alpha+')';
   ctx.fillRect(x*s-3,y*s-3,6,6);
  });
 };
 img.src='../EXP24/EXP-B-Frozen-COCO500/images/COCO_val2014_'+String(r.image_id).padStart(12,'0')+'.jpg';
}
</script></html>'''
(H/'spatial_heatmaps.html').write_text(doc.replace('__PAYLOAD__',json.dumps(fig,separators=(',',':'))))
