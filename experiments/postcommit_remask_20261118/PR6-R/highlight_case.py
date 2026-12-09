"""Append the complete central five-arm comparison to the blinded review."""
import gzip,html,json
from pathlib import Path
from analyze import HERE,BASE,ARMS,Detector,event_pos

plan=json.loads((BASE/"run_plan.json").read_text())
path=HERE.parents[2]/"server22938_backup_20261107/payload/models/LLaDA-V/tokenizer.json"
det=Detector(path,plan["tokenizer_sha256"])
h=html.escape
cards=[]
for arm in ARMS:
    with gzip.open(BASE/"gpu_evidence/worker_results"/f"04_L256_S32_{arm}.json.gz","rt") as f:r=json.load(f)
    ids=r["ids"]
    text=det.tokenizer.decode(ids,skip_special_tokens=False)
    enc=det.tokenizer.encode(text,add_special_tokens=False)
    assert enc.ids==ids and text==r["text"]
    events,bad,_,_=det.run(tuple(ids))
    assert not bad
    marks={}
    for key in events:
        typ=key[0]
        if typ not in ("R1","R1_FUNCTION","R2","R3"):continue
        for i in event_pos(key):
            marks.setdefault(i,set()).add(typ)
    chunks=[]
    pos=0
    for i,(a,b) in enumerate(enc.offsets):
        if b<=pos:continue
        if a>pos:chunks.append(h(text[pos:a]))
        part=h(text[max(a,pos):b])
        if i in marks:
            cl="r1" if "R1" in marks[i] else "fn" if "R1_FUNCTION" in marks[i] else "r3" if "R3" in marks[i] else "r2"
            part=f'<span class="{cl}" title="Token {i} · {h(" + ".join(sorted(marks[i])))}">{part}</span>'
        chunks.append(part)
        pos=b
    chunks.append(h(text[pos:]))
    cards.append(f'<article><h3>{h(arm)}</h3><p>{"".join(chunks)}</p></article>')
p=HERE/"pr6r_quality_review.html"
src=p.read_text().split('<section id="migration">')[0]
append='<section id="migration"><h2>COCO 102478 · L256/S32 五臂全文</h2><img src="../PR6/images/COCO_val2014_000000102478.jpg" alt="棒球投球原图"><style>.r1{background:#ffd898}.fn{background:#e1cefa}.r2{background:#c9e7f4}.r3{background:#f7ccd7}</style><p>橙色为内容 R1，紫色为功能词 R1，蓝色为 R2，粉色为 R3。多类并存时显示优先颜色，鼠标悬停可查看全部类别及位置。它们是逐臂真实输出。</p>'
p.write_text(src.replace('</html>','')+append+''.join(cards)+'</section></html>')
