"""Summarize independent paths with frozen, within-image denominators."""
import json
from collections import Counter,defaultdict
from statistics import mean

from common import HERE,rows,readdata,write_csv,write_json

groups=defaultdict(list)
data=list(rows("PR8-M/pr8m_independent_capacity_results.csv"))
for r in data:
    groups[r["arm"]].append(r)
out=[]
for arm in ("A1","A2","A3","A4","A5","A6"):
    rows_arm=groups[arm]
    done=[r for r in rows_arm if r["status"]=="COMPLETE"]
    eligible=[r for r in done if r["semantic_status"]=="IMAGE_PAIRED_ASSISTANT"]
    summary=dict(arm=arm,L=rows_arm[0]["L"],S=rows_arm[0]["S"],planned=len(rows_arm),
                 completion=len(done),reviewed=len(eligible))
    for k in ("nfe","length","union","unparseable_token_fraction"):
        summary[k]=mean(float(r[k]) for r in done) if done else None
    for k in ("correct_unique","correct_mentions","repeated_correct_mentions","factual_density","semantic_repeat_ratio","errors","unverifiable"):
        values=[float(r[k]) for r in eligible if r[k] not in ("","MISSING")]
        summary[k]=mean(values) if values else None
        summary[k+"_n"]=len(values)
    for metric in ("R1","R1_FUNCTION","R2","R3"):
        u=sum(int(r[metric])>0 for r in done)
        v=sum(int(r[metric])>0 or r["word_roundtrip"]=="True" for r in done)
        summary[metric]=[u,v]
    out.append(summary)
write_json("independent_summary.json",out)
maps={(r["image_id"],r["arm"]):r for r in data}
pairs=[]
for image in sorted({r["image_id"] for r in data}):
    for a,b in (("A1","A2"),("A2","A3"),("A4","A5"),("A5","A6"),("A1","A4"),("A2","A5"),("A3","A6")):
        l,r=maps[image,a],maps[image,b]
        entry={"scope":"INDEPENDENT_CAPACITY","image_id":image,"a":a,"b":b}
        if all(z["status"]=="COMPLETE" and z["semantic_status"]=="IMAGE_PAIRED_ASSISTANT" for z in (l,r)):
            lf,rf=(set(json.loads(z["frozen_facts"])) for z in (l,r))
            entry.update(status="PAIRED_REVIEWED",frozen_new=sorted(rf-lf),frozen_lost=sorted(lf-rf))
            for key in ("factual_density","semantic_repeat_ratio","correct_unique","union"):
                lhs,rhs=(float(z[key]) if z[key] not in ("","MISSING") else None for z in (l,r))
                entry.update({key+"_a":lhs,key+"_b":rhs,key+"_delta":rhs-lhs if lhs is not None and rhs is not None else None})
        else:
            entry["status"]="MISSING_FULL_PAIR"
        pairs.append(entry)
write_csv("pr8m_fact_gain_loss.csv",pairs+[dict(scope="CONTINUATION",status="NOT_RUN_M3_GATE")])
lines=["| 配置 | L/B/S | 完成 | 事实审阅 | 实际 NFE | 事实/100 Token | 正确命题复述比 | 内容 R1 | 功能词 R1 | R2 | R3 |",
       "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
def show(v,percent=False):
    return ("—" if v is None else f"{v*100:.2f}%" if percent else f"{v:.2f}")
for s in out:
    lex=[f"{s[k][0]}/{s[k][1]}" if s[k][1] else "—" for k in ("R1","R1_FUNCTION","R2","R3")]
    lines.append("| "+" | ".join([s["arm"],f'{s["L"]}/{s["L"]}/{s["S"]}',f'{s["completion"]}/{s["planned"]}',
        str(s["reviewed"]),show(s["nfe"]),show(s["factual_density"]),show(s["semantic_repeat_ratio"],True)]+lex)+" |")
(HERE/"independent_table.md").write_text("\n".join(lines)+"\n")
