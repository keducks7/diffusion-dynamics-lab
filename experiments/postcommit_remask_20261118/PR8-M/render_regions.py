"""Overlay measured visual key cells on the original image."""
import html
from common import HERE,ROOT,jsonlines,readdata

blocks=[]
for case in jsonlines("PR8-M/pr8m_frozen_states.jsonl"):
    label=case["case"]
    p=HERE/"evidence/fixed_results"/f"{label}.json.gz"
    if not p.exists():continue
    r=readdata(p)
    width,height=r["geometry"]["size"]
    picture=f'../PR6/images/{case["image"]["image"]}'
    cells=[]
    colors={"D2":"#2563eb","D3":"#e11d48","D4":"#0d9488"}
    for arm,color in colors.items():
        for q in r["region_boxes"][arm]:
            x0,y0,x1,y1=q["pixel_box"]
            cells.append(f'<rect x="{x0}" y="{y0}" width="{x1-x0}" height="{y1-y0}" '
                         f'fill="{color}" fill-opacity=".45" stroke="{color}" stroke-width=".8"><title>{arm} · {q["index"]}</title></rect>')
    svg=(f'<svg viewBox="0 0 {width} {height}" role="img" xmlns="http://www.w3.org/2000/svg"><image href="{picture}" '
         f'width="{width}" height="{height}"/>'+''.join(cells)+'</svg>')
    info1=html.escape(case["covered"]["fact"]);info2=html.escape(case["uncovered"]["fact"])
    text=html.escape(case["current_visible_text"])
    blocks.append(f'<section><h2>{label} · F{case["forward"]}</h2>{svg}<p>蓝色已表达 · {info1}<br>红色未表达 · {info2}<br>蓝绿色普通匹配区域</p>'
                  f'<details><summary>真实已提交文本与 MASK</summary><p>{text}</p></details></section>')
(HERE/"pr8m_region_review.html").write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
    '<title>PR8-M 视觉 Token 区域校验</title><style>body{font:16px/1.6 system-ui;margin:2rem}svg{max-width:min(600px,100%)}</style>'
    '<h1>PR8-M 视觉 Token 区域校验</h1><p>格子显示原生 tile 编码最终进入 Prompt 的绝对索引，悬停查看。全局 base 图和行分隔符单列。编码后的视觉特征仍可能含邻域或全图信息。</p>'
    +''.join(blocks)+'</html>')
