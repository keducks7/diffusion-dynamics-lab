"""Audit actual trigger/Veto writes, comparing IDs rather than decoded strings."""
from common import ROOT,HERE,readdata,write_csv,write_json
from collections import Counter,defaultdict
import json
from statistics import mean

plan=readdata("PR9-M/pr9m_plan.json")
MASK,EOT=126336,126348
panel={c["case"]:c for c in plan["cases"]}
found={}
writes=[];late=[];by=defaultdict(Counter)
for p in sorted((HERE/"evidence/results").glob("*/*.json.gz")):
    r=readdata(p)
    name,arm=r["case"],r["arm"]
    c=panel[name]
    found[name,arm]=r
    assert r["trace"]
    assert r["trace"][0]["before"]==(c["before"] if arm.startswith("B") else [MASK]*c["L"])
    for f in r["trace"]:
        assert all(f["before"][j]==MASK and f["after"][j]==v for j,v in zip(f["positions"],f["ids"]))
        assert all(x==y or j in f["positions"] for j,(x,y) in enumerate(zip(f["before"],f["after"])))
    eot=[(f["forward"],j) for f in r["trace"] for j,z in zip(f["positions"],f["ids"]) if z==EOT]
    a=r["trace"][0]
    late.append(dict(case=name,arm=arm,trajectory_nfe=r["trajectory_nfe"],effective_length=r["effective_length"],
                    historical_eot=r["first_eot"] if arm.startswith("B") else None,
                    actually_written_eot=eot,preexisting_eot_index=a["before"].index(EOT) if EOT in a["before"] else None,
                    first_actual_eot=r["first_eot"],f1_eot_p=a.get("eot_probability_all_masked"),
                    predicted_eot_steps=[(f["forward"],f["EOT_argmax"]) for f in r["trace"] if f.get("EOT_argmax")]))
    for j in a.get("veto",[]):
        old=c["virtual"][j]
        hit=next(((f["forward"],f["ids"][f["positions"].index(j)]) for f in r["trace"] if j in f["positions"]),None)
        writes.append(dict(case=name,image_id=c["image"]["image_id"],arm=arm,offline_outcome=c["outcome_offline"],
                       pos=j,old_id=old,f0=a["forward"],later_write=hit,old_restored=hit[1]==old if hit else None,
                       delay=hit[0]-a["forward"] if hit else None))
        by[c["outcome_offline"],arm]["veto"]+=1
        by[c["outcome_offline"],arm]["restored"]+=bool(hit and hit[1]==old)
write_csv("pr9m_veto_writeback.csv",writes or [dict(status="PENDING")])
write_csv("pr9m_new_eot_timeline.csv",late or [dict(status="PENDING")])
cols=[]
for c in plan["cases"]:
    name=c["case"]
    for a,b in (("B5","B4"),("B3","B2"),("B1","B0"),("B5","S4"),("B4","S4")):
        one,two=found.get((name,a)),found.get((name,b))
        if one and two:
            cols.append(dict(case=name,contrast=a+" vs "+b,terminal_ids_equal=one["ids"]==two["ids"],nfe_equal=one["trajectory_nfe"]==two["trajectory_nfe"]))
write_json("outcome_audit.json",dict(
    veto_writeback=[dict(archive_outcome=k[0],arm=k[1],**v) for k,v in sorted(by.items())],pair_terminal_ids=cols,
    measured_paths=len(found)))
