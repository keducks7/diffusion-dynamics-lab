"""Render Key-center overlays for the changed, aligned words."""
import gzip,json
from pathlib import Path
H=Path(__file__).resolve().parent
with gzip.open(H/'evidence/attempt1_a/results.jsonl.gz','rt') as f:d=[json.loads(l) for l in f]
pos={}
for q in d:
    if q['kind']=='A_SHARED_STATE' and q['grid']:
        ix={j:i for i,j in enumerate(q['visual_indices'])}
        pos[q['image_id']]=[(ix[k],x,y) for k,x,y in q['grid']['positions']]
rows=[]
for q in d:
    if q['kind']=='A_QUERY' and q['changed_in_F'] and q['image_id'] in pos:
        rows.append(dict(image=q['image_id'],arm=q['arm'],token=q['token'],step=q['step'],query=q['query'],
                   **{layer:[round(q['visual_vectors'][layer][k],9) for k,_,_ in pos[q['image_id']]]
                      for layer in ('8','16','24','31') if q['visual_vectors'][layer]}))
doc='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>EXP29-A 视觉 Key</title>
<style>body{font:16px system-ui;margin:2rem auto;max-width:78rem}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:1rem}canvas{max-width:100%}</style>
<h1>EXP29-A · 写入前的内容词所见视觉区域</h1><p>只展示局部 Key 栅格。每图用自身 98% 分位数定色阶，绝对总量及分布重合请查报告。</p>
<label>层 <select id="layer"><option>8</option><option>16</option><option>24</option><option selected>31</option></select></label><main></main>
<script>
const payload=__DATA__, data=payload.rows;
const select=document.querySelector('#layer'), grid=document.querySelector('main');
function draw(){
 grid.replaceChildren();
 for(const r of data){
  const part=document.createElement('section'),title=document.createElement('h3'),c=document.createElement('canvas');
  title.textContent=r.image+' · '+r.arm+' · '+r.token.trim()+' · F'+r.step;
  part.append(title,c);grid.append(part);
  const image=new Image();
  image.onload=()=>{
   const s=260/image.width;c.width=260;c.height=image.height*s;
   const g=c.getContext('2d');g.drawImage(image,0,0,c.width,c.height);
   const z=r[select.value]||[],v=z.slice().sort((a,b)=>a-b),m=v[Math.floor(v.length*.98)]||1;
   z.forEach((value,i)=>{const [x,y]=payload.positions[r.image][i];g.fillStyle='rgba(239,79,35,'+Math.min(.82,.68*value/m)+')';g.fillRect(x*s-2,y*s-2,4,4)})
  };
  image.src='../EXP24/EXP-B-Frozen-COCO500/images/COCO_val2014_'+String(r.image).padStart(12,'0')+'.jpg';
 }
}
select.addEventListener('change',draw);draw();
</script></html>'''
coords={i:[[round(x,3),round(y,3)] for _,x,y in points] for i,points in pos.items()}
(H/'a_heatmaps.html').write_text(doc.replace('__DATA__',json.dumps(dict(rows=rows,positions=coords),ensure_ascii=False,separators=(',',':'))))
