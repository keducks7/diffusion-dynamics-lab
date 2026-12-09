"""Seal PR4-B after the recorded independent-image gate passes."""
from prepare import HERE, PR3, load, write, digest


def main():
    gate=load(HERE/"gate.json")
    assert gate["status"]=="PASS" and gate["review_complete"] and len(gate["distinct_plausible_images"])>=2
    assert digest(HERE/"candidate_notes.tsv")==gate["review_path_sha256"]
    old=load(PR3/"plan.json")
    prep=load(HERE/"probe_plan.json")
    assert digest(PR3/"pr3_manifest.json")==prep["pr3_manifest_sha256"]
    by={}
    for c in old["B"]:
        tag=c["case_id"]
        branch=f"gpu_evidence/L{c['L']}/{tag}_arms.json.gz"
        assert digest(PR3/branch)==prep["pr3_branch_hashes"][branch]
        old_arms={a["arm"]:a for a in load(PR3/branch)["arms"] if a["status"]=="COMPLETE"}
        assert all(old_arms[k]["nfe"]==c["actual_nfe"] for k in ("B0","B1","B3"))
        ref={}
        for arm in ("B3","B4"):
            if arm not in old_arms:
                continue
            z=old_arms[arm]["trace"]
            ref[arm]=[{k:f[k] for k in ("forward","before","after","after_natural_commit","positions","ids","remasked",
                                         "veto","probabilities","target_predictions")} for f in z[:2]]
        by[tag]=dict(case=c,expected=ref,probe=load(HERE/"gpu_evidence/probe_results"/f"{tag}_B3.json"))
    p=dict(cases=by,gate=gate,gate_sha256=digest(HERE/"gate.json"),frozen_probe_sha256=digest(HERE/"probe_plan.json"),
           environment=old["environment"],source_lock=old["source_lock"],tokenizer_sha256=old["tokenizer_sha256"],seed=old["seed"],
           intervention="Only F+1 and only the old ID of the one remasked coordinate. C3/C5 ranks native probabilities, C4 reserves one of the existing slots. No normalization after exclusion.")
    write(HERE/"revision_plan.json",p)
    (HERE/"revision_plan.sha256").write_text(digest(HERE/"revision_plan.json")+"\n")
    print("States",len(by),"supported arms",sum(2+("B4" in x["expected"]) for x in by.values()))


if __name__=="__main__":
    main()
