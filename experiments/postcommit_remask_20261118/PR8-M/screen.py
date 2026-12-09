import json,sys
from collections import Counter
from common import ROOT,HERE,jsonlines,rows,readdata
sys.path.insert(0,str(ROOT/"PR2"))
from virtual import Detector,EOT,MASK

plan=readdata("PR6/run_plan.json")
tok=Detector(ROOT.parents[1]/"server22938_backup_20261107/payload/models/LLaDA-V/tokenizer.json",plan["tokenizer_sha256"])
candidates=[r for r in rows("PR7-M/pr7m_virtual_candidate_outcomes.csv") if r["kind"] in ("PARTIAL_PHRASE","R2","R3") and r["outcome"] in ("A","C") and r["F0"].isdigit()]
for c in plan["cells"]:
    i=c["image"]["image_id"]
    if i not in (6723,75051,27438,102478):continue
    f0s={}
    for r in candidates:
        if r["path"]!=c["path"]:continue
        f0=int(r["F0"]); f=c["trace"][f0-1]; x=f["real"]
        left,right=json.loads(r["coordinates"])
        if len(c["trace"])-f0<2 or max(right)>=(x.index(EOT) if EOT in x else len(x)):continue
        for active,ref in ((right,left),(left,right)):
            pending=[j for j in active if x[j]==MASK]
            if not pending or not set(pending)&set(f["planned_positions"]):continue
            if len(f["planned_positions"])>=x.count(MASK)-len(pending):continue
            s=r["kind"],r["outcome"],len(pending)<len(active)
            if s in f0s:continue
            f0s[s]=True
            txt=tok.tokenizer.decode(x[:x.index(EOT)] if EOT in x else x,skip_special_tokens=False)
            print(c["path"],i,r["event_id"],f0,s,r["terms"],pending,ref,txt.replace("<|mdm_mask|>","_")[:600])
