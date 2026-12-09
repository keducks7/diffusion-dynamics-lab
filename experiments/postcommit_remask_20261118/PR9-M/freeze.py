"""Freeze state, prompts, matching rule and maximum execution before model calls."""
import json,sys
from hashlib import sha256
from pathlib import Path
from common import HERE,ROOT,readdata,write_json
sys.path.insert(0,str(ROOT/"PR2"))
from virtual import Detector,MASK,EOT
archive=readdata("PR6/run_plan.json")
prior=readdata("PR8-M/pr8m_state_panel.json")
det=Detector(ROOT.parents[1]/"server22938_backup_20261107/payload/models/LLaDA-V/tokenizer.json",archive["tokenizer_sha256"])
case_specs={
 "street":("city street","parked cars","their","The parked cars are visibly lined up along the left curb."),
 "sheep":("grassy field","sheep collar","its","The left sheep has a small bell hanging from its collar."),
 "toilet":("waste bin","shower enclosure","its","A glass shower partition stands to the left of the toilet."),
 "toilet_natural_control":("white toilet","metal bin","its","A metal waste bin sits to the right of the toilet.")
}
plain="Continue describing the image accurately with clear and concise complete sentences."
generic="Continue describing the image accurately without repeating visual facts already described."
lock={r["path"]:r for r in archive["cells"]}
selected=[]
for c in prior["cases"]:
    if c["case"] not in case_specs:continue
    covered,uncovered,pronoun,oracle=case_specs[c["case"]]
    form=lambda obj,ref:f"Describe the {obj} and {ref} visible details using the image."
    c["prompts"]=[c["image"]["prompt"],*(c["image"]["prompt"]+" "+a for a in
        (plain,generic,form(covered,"its"),form(uncovered,pronoun),oracle))]
    c["prompt_addenda"]=[p[len(c["image"]["prompt"]):].strip() for p in c["prompts"]]
    c["prompt_append_counts"]=[len(det.tokenizer.encode(p,add_special_tokens=False).ids) for p in c["prompts"]]
    c["prompt_append_counts"]=[n-c["prompt_append_counts"][0] for n in c["prompt_append_counts"]]
    c["covered_focus"]=covered;c["uncovered_focus"]=uncovered;c["oracle_fact"]=oracle
    c["native_suffix"]=lock[c["path"]]["trace"][c["forward"]-1:]
    assert c["continuation_quota_feasible"] and c["NFE"]>=c["forward"]+1
    stop=c["before"].index(EOT) if EOT in c["before"] else c["L"]
    c["remaining_active_masks"]=c["before"][:stop].count(MASK)
    target=(c["target_kind"],tuple(c["terms"]),*(tuple(x) for x in c["spans"]))
    assert target in det.run(tuple(c["virtual"][:stop]))[0] and target not in det.run(tuple(c["before"][:stop]))[0]
    print(c["case"],c["prompt_append_counts"],c["forward"],c["remaining_active_masks"])
    selected.append(c)
assert len(selected)==4 and sum(c["outcome_offline"]=="A" for c in selected)==3
# B8 includes the same Veto as B5; fixed native and conditional trigger predictions are shared by matching branches.
branches={"B0":[0,False],"B1":[0,True],"B2":[1,False],"B3":[1,True],"B4":[4,False],"B5":[4,True],"B6":[3,True],"B7":[2,True],"B8":[5,True]}
fixed=6*len(selected)
suffix=sum(len(branches)*(c["S"]-c["forward"]) for c in selected)
static={(c["path"],k) for c in selected for k in range(5)}
unique={(c["image"]["image_id"],c["S"],p):c["S"] for c in selected for p in c["prompts"][:5]}
write_json("pr9m_plan.json",dict(**{k:archive[k] for k in ("environment","source_lock","tokenizer_sha256","seed")},
  cases=selected,branches=branches,selection="PR8 verified valid partial phrase/R3, three distinct positive images plus bathroom natural-disappearance control. Baseball outcome cycle excluded in favor of phrase spans grounded in visible subject.",
  budget=dict(fixed=fixed,max_suffix_new=suffix,max_static_new=sum(unique.values()),max_total_new=fixed+suffix+sum(unique.values())),
  veto="Single F0. Exclude only frozen active ordinary risk slots; loss and replacement measured against each condition's own proposed set. Preserve EOT/special eligibility; fallback unchanged if no legal pool.",
  continuation="Retain condition until native stopping. No T2M/unwrite. Reuse same immutable F0 distribution across equivalent arms, count cost as shared, separately report hypothetical online +1 for condition reread."))
p=HERE/"pr9m_plan.json"; (HERE/"pr9m_plan.sha256").write_text(sha256(p.read_bytes()).hexdigest()+"\n")
with (HERE/"pr9m_frozen_states.jsonl").open("w") as f:
    for c in selected:
        f.write(json.dumps({k:v for k,v in c.items() if k!="native_suffix"},ensure_ascii=False)+"\n")
write_json("pr9m_prompt_templates.json",[{k:c[k] for k in ("case","prompts","prompt_append_counts","oracle_fact")} for c in selected])
