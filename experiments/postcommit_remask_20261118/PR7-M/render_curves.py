"""Render local SVG data plots on the three preregistered axes."""
from collections import defaultdict
from html import escape

from common import HERE, rows

paths=defaultdict(list)
for r in rows("PR7-M/pr7m_information_saturation.csv"):
    if r["scope"] in ("Fixed4","Top1"):
        paths[r["path"]].append(r)

axes=(("forward","Forward"),("cumulative_actual_writes","累计实际写入"),("mask_fraction","剩余 MASK 比例"))
series=(
    ("facts_confirmed_by_sentence_upper_bound","正确事实可确认下界","#075985"),
    ("repeat_confirmed_by_time_lower_bound","重复事实提及可确认下界","#b45309"),
    ("visible_lexical_union_count","词面重复覆盖 Token","#6d28d9"),
    ("error_confirmed_by_time_lower_bound","错误事实提及","#b91c1c"),
    ("unverifiable_confirmed_by_time_lower_bound","未核实提及","#475569"),
)

def plot(records,x,label):
    domain=[float(r[x]) for r in records]
    xlo,xhi=min(domain),max(domain)
    labels=["<text x='42' y='18' font-size='12'>"+escape(label)+"</text>"]
    lines=[]
    for index,(key,name,color) in enumerate(series):
        pairs=[(float(r[x]),float(r[key])) for r in records if r.get(key) not in (None,"","MISSING")]
        if not pairs:
            continue
        ymax=max(1,max(b for _,b in pairs))
        # Individual scaling preserves trajectories while keeping Token and claim counts distinct.
        points=" ".join(f"{42+287*(a-xlo)/max(.0001,xhi-xlo):.2f},{160-127*b/ymax:.2f}" for a,b in pairs)
        lines.append(f"<polyline points='{points}' fill='none' stroke='{color}' stroke-width='2'><title>{escape(name)} 最大 {ymax:g}</title></polyline>")
        labels.append(f"<text x='42' y='{194+15*index}' font-size='11' fill='{color}'>{escape(name)}（峰值 {max(b for _,b in pairs):g}）</text>")
    return ("<svg viewBox='0 0 350 268' role='img' xmlns='http://www.w3.org/2000/svg'>"
            "<path d='M42 33V160H329' fill='none' stroke='#aaa'/>"+"".join(lines+labels)+
            f"<text x='42' y='176' font-size='11'>{xlo:.2f}</text><text x='302' y='176' font-size='11'>{xhi:.2f}</text></svg>")

html=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>PR7-M 信息曲线</title>',
      '<style>body{font:16px/1.55 system-ui;margin:2rem;max-width:76rem}section{border-top:1px solid #ddd}svg{width:min(32%,350px)}</style>',
      '<h1>PR7-M 信息与生成容量</h1><p>纵轴各曲线独立缩放，显示峰值。事实按经核验的句子上界或证据 Token 时间累计。'
      'Top1 历史长路径是有限命题见证，无法计为全量事实。缺失曲线保留缺失。</p>']
for path,recs in sorted(paths.items()):
    html.append(f"<section><h2>{escape(path)}</h2>"+ "".join(plot(recs,x,n) for x,n in axes)+"</section>")
html.append("</html>")
(HERE/"pr7m_information_curves.html").write_text("".join(html))
