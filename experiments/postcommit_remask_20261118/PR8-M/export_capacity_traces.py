"""Flatten already verified native capacity traces for inspection."""
from collections import Counter
from common import HERE,readdata,write_csv
from pathlib import Path

evidence=HERE/"evidence"
dist=[];eots=[]
for p in sorted(evidence.glob("capacity_*/*.gz")):
    r=readdata(p)
    common=dict(image_id=r["image_id"],arm=r["arm"],L=r["L"],B=r["B"],S=r["S"])
    for frame in r["trace"]:
        assert all(frame["before"][j]==126336 and frame["after"][j]!=126336 for j in frame["actual_writes"])
        dist.append(dict(**common,forward=frame["forward"],selected_count=len(frame["selected"]),
                         natural_write_count=len(frame["actual_writes"]),positions=frame["actual_writes"]))
    f1=r["trace"][0]
    writes=[(f["forward"],j) for f in r["trace"] for j in f["actual_writes"] if f["after"][j]==126348]
    eots.append(dict(**common,nfe=r["nfe"],F1_argmax_eot_position=max(range(r["L"]),key=lambda j:f1["eot_p"][j]),
                     F1_eot_p=f1["eot_p"],F1_eot_rank=f1["eot_rank"],all_eot_writes=writes,
                     first_eot=r["first_eot"],length=len(r["ids"])))
write_csv("pr8m_independent_commitments.csv",dist)
write_csv("pr8m_independent_eot.csv",eots)
