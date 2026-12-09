"""Freeze pre-commit state and image-only region labels before seeing guidance."""
import json
import sys
from hashlib import sha256
from pathlib import Path

from common import ROOT,HERE,rows,readdata,write_json,write_csv
sys.path.insert(0,str(ROOT/"PR2"))
from virtual import MASK,EOT,Detector

plan=readdata("PR6/run_plan.json")
det=Detector(ROOT.parents[1]/"server22938_backup_20261107/payload/models/LLaDA-V/tokenizer.json",plan["tokenizer_sha256"])
locked={r["path"]:r for r in plan["cells"]}
ids={r["event_id"]:r for r in rows("PR7-M/pr7m_virtual_candidate_outcomes.csv")}
result=[]
coverage=[]
for r in readdata("PR8-M/state_regions.json"):
    c,e=locked[r["path"]],ids[r["event"]]
    assert e["path"]==c["path"]
    f0=int(e["F0"]); f=c["trace"][f0-1]; x=f["real"]; virt=f["virtual"]
    assert f0<c["NFE"]
    terms=json.loads(e["terms"]); left,right=json.loads(e["coordinates"])
    key=(e["kind"],tuple(terms),tuple(left),tuple(right))
    stop=x.index(EOT) if EOT in x else len(x)
    assert key in det.run(tuple(virt[:stop]))[0]
    assert key not in det.run(tuple(x[:stop]))[0]
    assert set(r["select"])=={j for j in right if x[j]==MASK} or set(r["select"])=={j for j in left if x[j]==MASK}
    planned=f["planned_positions"]
    veto=sorted(set(planned)&set(r["select"]))
    selected=right if set(r["select"]).issubset(right) else left
    reference=left if selected==right else right
    law=[j for j in range(stop) if x[j]==MASK and j not in veto]
    # A retry is never introduced to rescue a disqualified frozen state.
    r.update(image=c["image"],L=c["L"],S=c["S"],NFE=c["NFE"],forward=f0,prefill_sha=c["prefill_sha"],
       before=x, virtual=virt,plan=planned,native_after=f["actual_after"],veto=veto,
       native_ids=c["ids"], spans=[left,right],target=selected,reference=reference,
       state_type="B_PARTIAL" if len(r["select"])<len(selected) else "A_MASKED",
       target_kind=e["kind"],terms=terms,outcome_offline=e["outcome"],
       state_sha256=sha256(json.dumps(x,separators=(",",":")).encode()).hexdigest(),
       current_visible_text=det.tokenizer.decode(x[:stop],skip_special_tokens=False),
       continuation_quota_feasible=bool(veto) and len(law)>=len(planned),
       frozen_attention_layers=[8,16,24,31], alpha=1, subsequent_guidance_rounds=1,
       uncertain_policy="All other ambiguous, masked, pronoun-only, or incomplete facts are not treated as uncovered")
    result.append(r)
    for group in ("covered","uncovered"):
        coverage.append(dict(case=r["case"],image_id=c["image"]["image_id"],forward=f0,label=group.upper(),
                             annotator="assistant",future_used=False,**r[group]))
    print(r["case"],r["forward"],r["veto"],r["continuation_quota_feasible"])
with (HERE/"pr8m_frozen_states.jsonl").open("w") as output:
    for r in result:
        output.write(json.dumps(r,ensure_ascii=False)+"\n")
write_csv("pr8m_fact_coverage_at_trigger.csv",coverage)
write_json("pr8m_state_panel.json",dict(**{k:plan[k] for k in ("environment","source_lock","seed","tokenizer_sha256")},
          cases=result,source_rule="Frozen same-forward valid Virtual events with auditable covered and uncovered facts, including disappearance control. Archived final status only used to label group.",strict_t2m=False))
