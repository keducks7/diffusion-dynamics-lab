"""Single-step offline replay of the selector, without model calls or suffix claims."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import sys

from audit import HERE,ROOT,Detector,csvrows,writecsv
from policy import choose,MASK,EOT

def main():
    p=json.loads((HERE/"run_plan.json").read_text())
    allowed={c["path"] for c in p["cells"]}
    tokenizer=ROOT.parents[1]/"server22938_backup_20261107/payload/models/LLaDA-V/tokenizer.json"
    detector=Detector(tokenizer,p["tokenizer_sha256"])
    confidence=defaultdict(dict)
    for r in csvrows(ROOT/"PR0/pr0_prediction_entropy.csv"):
        if r["path"] in allowed and r["before"]==str(MASK) and r["active_before_eot"]=="True":
            confidence[r["path"],int(r["forward"])][int(r["pos"])]=json.loads(r["top_probs"])[0]
    rows=[]
    for case in p["cells"]:
        path=case["path"]
        for f,frame in enumerate(case["trace"],1):
            real=frame["real"]
            virtual=frame["virtual"]
            native=frame["planned_positions"]
            ps=confidence[path,f]
            assert all(j in ps for j in native if real[j]==MASK)
            base=[ps.get(j) for j in range(case["L"])]
            ref={}
            for arm in p["arms"][1:]:
                before=list(real)
                result,detail=choose(detector,before,virtual,base,native,arm,ref[arm[3:]] if arm.startswith("B3") else None)
                assert before==real and len(result)==len(native)
                assert {i for i in result if virtual[i]==EOT}=={i for i in native if virtual[i]==EOT}
                assert all(before[i]==MASK for i in detail["replacement_positions"])
                ref[arm]=detail
                rows.append(dict(path=path,arm=arm,image_id=case["image"]["image_id"],L=case["L"],S=case["S"],forward=f,
                                 status="OFFLINE_SINGLE_STEP_NO_SUFFIX",**detail))
    writecsv("cpu_selector_audit.csv",rows)
    for arm in p["arms"][1:]:
        ss=[r for r in rows if r["arm"]==arm]
        print(arm,len(ss),sum(bool(r["deferred"]) for r in ss),sum(r["fallback_used"] for r in ss),
              sum(r["match_count_exact"] is False for r in ss),
              sum(r["native_planned_conflicts"]>r["conflicts_in_adjusted_plan"] for r in ss))
    assert any(r["arm"]=="B1" and r["native_planned_conflicts"]>r["conflicts_in_adjusted_plan"] and r["deferred"]>0 for r in rows)
    assert len(rows)==4*sum(c["NFE"] for c in p["cells"])

if __name__=="__main__":main()
