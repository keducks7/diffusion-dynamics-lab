"""Fixed-stage write comparisons and historical-context witness preservation."""
from collections import defaultdict
import json
from statistics import mean
import os
from pathlib import Path

from analyze import HERE, MAIN, SOURCE, read, setup_paths, table
from quality import rows
from virtual import Detector, FUNCTION
from e1 import HINT


def word_class(term):
    return "function" if term in FUNCTION else "number" if term.isdigit() else HINT.get(term,"other")


def write_matches():
    frozen, paths, _ = setup_paths()
    default = SOURCE.parents[1] / "server22938_backup_20261107/payload/models/LLaDA-V/tokenizer.json"
    detector = Detector(Path(os.environ.get("PR2_TOKENIZER", default)), frozen["tokenizer_sha256"])
    history = defaultdict(dict)
    for r in rows(HERE/"pr2_historical_commitment_risk.csv"):
        history[r["path"]][int(r["position"])] = r
    result=[]
    for key,path in paths.items():
        events, invalid, units, _ = detector.run(tuple(path["ids"]))
        all_repeated = {i for k in events if k[0] in MAIN for i in k[2]+k[3]}
        if invalid:
            # Exact local repeats can remain positive, but this output cannot
            # reliably certify a global ordinary control.
            continue
        defs = {}
        for k,(a,b) in events.items():
            if k[0] not in MAIN:
                continue
            for token,coords in a+b:
                for where in coords:
                    defs[k[0],where] = (token,len(coords))
        normal={}
        for token,coords in sorted(units):
            if not set(coords) & all_repeated:
                for i in coords:
                    normal[i]=(word_class(token),len(coords))
        used=defaultdict(set)
        h=history[key]
        for (kind,where),(token,width) in sorted(defs.items()):
            query=h[where]
            available=[j for j, t in normal.items() if t == (word_class(token),width) and j not in used[kind]
                       and h[j]["forward"] == query["forward"] and abs(where-j)<=32]
            if not available:
                continue
            peer=min(available,key=lambda j:(abs(j-where),j))
            used[kind].add(peer)
            control=h[peer]
            p,q=float(query["p"]),float(control["p"])
            entropy=float(query["entropy"])-float(control["entropy"])
            result.append(dict(path=key,image_id=path["image_id"],L=path["L"],S=path["S"],policy=path["policy"],
                kind=kind,forward=int(query["forward"]),position=where,ordinary_position=peer,
                distance=abs(peer-where),word_class=word_class(token),word_tokens=width,
                repeated_write_probability=p,ordinary_write_probability=q,delta_probability=p-q,
                repeated_write_entropy=float(query["entropy"]),ordinary_write_entropy=float(control["entropy"]),
                delta_entropy=entropy,within_5pp_probability_balance=abs(p-q)<=.05))
    table("pr2_commitment_matched_controls.csv",result)
    groups=defaultdict(lambda:defaultdict(list))
    for row in result:
        for subset in ("SAME_STAGE","WITHIN_5PP") if row["within_5pp_probability_balance"] else ("SAME_STAGE",):
            groups[row["policy"],row["L"],row["S"],row["kind"],subset][row["image_id"]].append(row)
    table("pr2_commitment_matched_summary.csv",[dict(policy=p,L=l,S=s,kind=k,subset=subset,
      pairs=sum(map(len,a.values())),independent_images=len(a),
      delta_probability=mean(mean(r["delta_probability"] for r in rr) for rr in a.values()),
      delta_entropy=mean(mean(r["delta_entropy"] for r in rr) for rr in a.values()),
      distance_mean=mean(mean(r["distance"] for r in rr) for rr in a.values()))
      for (p,l,s,k,subset),a in sorted(groups.items(),key=str)])
    witness(paths, history)


def witness(paths, history):
    path = "10_L256_S64"
    historic = [r for r in rows(SOURCE/"PR1/pr1_actionable_remask_opportunities.csv")
                if r["path"]==path and r["kind"]=="R3" and r["first_structure"]=="34" and
                   r["formation"]=="38" and r["actual_legal_positions"]=="[156]" and
                   r["strict_prospective_B"]=="True"]
    assert historic
    first = historic[0]
    ids = paths[path]["trace"][33]["before"]
    old = history[path][156]
    assert ids[156] == int(old["token"]) and int(old["forward"]) < 34
    targets=[r for r in rows(HERE/"pr2_actionable_remask_opportunities.csv")
        if r["path"]==path and r["kind"]=="R3" and r["B_lead"]=="4" and r["first_B"]=="34"
        and r["remask_positions"]=="[156]"]
    # PR1's frozen exact target is kept independently of any other template pairs.
    match = [r for r in targets if all(json.loads(r[k])==json.loads(first[k]) for k in ("first","second"))]
    table("pr2_pr1_witness_75051.csv",[dict(image_id=75051,path=path,F=34,observed_formation=38,position=156,
        first=first["first"],second=first["second"],old_id=ids[156],commit_forward=old["forward"],p=old["p"],
        entropy=old["entropy"],age=34-int(old["forward"]),virtual_risk_when_written=old["historical_virtual_events"]!="[]",
        reproduced_with_complete_virtual=len(match),matched_current_opportunities=len(targets),
        original_PR1_write_gap=first["needed_extra_writes_under_native_capacity"], intervention="NOT_RUN")])


if __name__ == "__main__":
    write_matches()
