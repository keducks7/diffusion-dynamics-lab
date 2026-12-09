"""Seal PR4-A's twelve first-reforecast reads from verified PR3 outputs."""
from collections import Counter
from hashlib import sha256
import csv
import gzip
import json
from pathlib import Path
import shutil

HERE=Path(__file__).resolve().parent
PR3=HERE.parent/"PR3"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load(path):
    with (gzip.open(path,"rt") if path.suffix==".gz" else path.open()) as stream:
        return json.load(stream)


def write(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n")


def main():
    manifest=load(PR3/"pr3_manifest.json")
    assert manifest["status"]=="COMPLETE" and manifest["PR3_D"]=="NOT_RUN"
    plan_file=PR3/"plan.json"
    assert digest(plan_file)==manifest["frozen_panel_sha256"]
    old=load(plan_file)
    with (PR3/"pr3_remasking_results.csv").open() as f:
        final={r["case_id"]:r for r in csv.DictReader(f) if r["arm"]=="B0"}
    candidates=[]
    source_hashes={}
    images=HERE/"images"
    images.mkdir(exist_ok=True)
    for case in old["B"]:
        case_id=case["case_id"]
        original_positive=case_id in ("B01","B04","B06")
        assert (final[case_id]["original_target_appears"]=="True")==original_positive
        source=f"gpu_evidence/L{case['L']}/{case_id}_arms.json.gz"
        source_hashes[source]=digest(PR3/source)
        assert source_hashes[source]==manifest["evidence_sha256"][source]
        original=load(PR3/source)
        for branch in original["arms"]:
            arm=branch["arm"]
            if arm not in ("B2","B3"):
                continue
            assert branch["status"]=="COMPLETE"
            trigger,first=branch["trace"][:2]
            assert first["forward"]==case["F"]+1
            assert first["before"]==trigger["after"] and trigger["before"]==case["state"]
            assert len(case["remask"])==1
            pos=case["remask"][0]
            assert first["before"][pos]==126336 and trigger["remasked"]==[[pos,case["state"][pos]]]
            archived=next(z for z in first["target_predictions"] if z["position"]==pos)
            assert archived["is_mask"] and len(archived["top5_ids"])==5
            candidates.append(dict(case_id=case_id,arm=arm,image=case["image"],image_id=case["image_id"],
                L=case["L"],S=case["S"],trigger_F=case["F"],forward=first["forward"],position=pos,
                target_kind=case["kind"],target_words=case["words"],left=case["left"],right=case["right"],
                original_positive=original_positive,state=first["before"],geometry=case["geometry"],
                first_state_sha256=sha256(json.dumps(first["before"],separators=(",",":")).encode()).hexdigest(),
                historical=case["history"][0],archived_top5=archived,
                archived_first_plan={k:first[k] for k in ("positions","ids","probabilities","natural_write_count")},
                pr3_final_id=branch["raw_ids"][pos],referenced_branch_sha256=source_hashes[source]))
        image=case["image"]
        src=PR3/"images"/image["image"]
        assert digest(src)==image["image_sha256"]
        shutil.copyfile(src,images/src.name)
    assert len(candidates)==12 and len({r["image_id"] for r in candidates})==5
    (HERE/"pr4_frozen_states.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n" for r in candidates))
    plan=dict(probes=candidates,environment=old["environment"],source_lock=old["source_lock"],
        tokenizer_sha256=old["tokenizer_sha256"],seed=old["seed"],facts=old["facts"],pr3_branch_hashes=source_hashes,
        pr3_manifest_sha256=digest(PR3/"pr3_manifest.json"),
        probe_purpose="Missing Top-10 and full contemporaneous Virtual Sequence in PR3 telemetry; only F+1 states.")
    write(HERE/"probe_plan.json",plan)
    (HERE/"probe_plan.sha256").write_text(digest(HERE/"probe_plan.json")+"\n")
    print(Counter(r["arm"] for r in candidates),len(list(images.glob("*.jpg"))))


if __name__=="__main__":
    main()
