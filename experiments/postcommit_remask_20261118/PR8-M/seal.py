"""Verify PR8-M outputs and write a single SHA-addressed experiment manifest."""
import json,re
from datetime import datetime,timedelta,timezone
from hashlib import sha256
from pathlib import Path

from common import HERE,ROOT,rows,readdata,jsonlines,write_json

REQUIRED = """pr8m_manifest.json pr8m_frozen_states.jsonl pr8m_guidance_attention.csv
pr8m_prediction_distribution.csv pr8m_candidate_quality.csv pr8m_virtual_sequence_comparison.jsonl
pr8m_fixed_state_analysis.md pr8m_revision_results.csv pr8m_commitment_trace.jsonl
pr8m_guided_candidate_persistence.csv pr8m_fact_gain_loss.csv pr8m_semantic_propositions.jsonl
pr8m_repetition_migration.csv pr8m_quality_review.html pr8m_independent_capacity_results.csv
pr8m_unified_semantic_metrics.csv pr8m_ablation_summary.csv pr8m_cost_report.csv
pr8m_related_work_overlap.md pr8m_research_gate.json pr8m_report.md""".split()


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify_hashlist(where):
    base=where.parent
    for line in where.read_text().splitlines():
        expected,name=line.split()
        actual=digest(base/name)
        assert actual==expected,(where,name)
    return len(where.read_text().splitlines())


def verify():
    for f in REQUIRED:
        if f!="pr8m_manifest.json":
            assert (HERE/f).stat().st_size>0,f
    for page in ("pr8m_report.md","pr8m_quality_review.html","pr8m_region_review.html","pr8m_fixed_state_analysis.md"):
        s=(HERE/page).read_text()
        for p in re.findall(r'\]\(([^)]+)\)|src="([^"]+)"|href="([^"]+)"',s):
            link=next(x for x in p if x)
            if not link.startswith("https://"):
                assert (HERE/link.split("#")[0]).exists(),(page,link)
    assert verify_hashlist(HERE/"evidence/fixed.sha256")==5
    n=verify_hashlist(HERE/"evidence/capacity.sha256")
    assert sum(r["status"]=="COMPLETE" for r in rows("PR8-M/pr8m_independent_capacity_results.csv"))==n
    assert len(list(jsonlines("PR8-M/pr8m_frozen_states.jsonl")))==5
    return n


def main():
    seen=verify()
    a=list(rows("PR8-M/pr8m_independent_capacity_results.csv"))
    count=sum(r["status"]=="COMPLETE" and r["semantic_status"]=="IMAGE_PAIRED_ASSISTANT" for r in a)
    gate=readdata("PR8-M/pr8m_research_gate.json")
    assert gate["Gate3"]=="NOT_RUN"
    back=readdata("PR8-M/evidence/backend_validation/validation.json")
    assert len(back)==5 and all(r["all_mask_top1_flips"]==0 and r["all_mask_max_abs_probability_error"]==0 for r in back)
    assert readdata("PR8-M/evidence/capacity_priority_-1/complete.json")["paths"]==16
    assert readdata("PR8-M/evidence/capacity_low_-1/complete.json")["paths"]==8
    assert seen==count==24
    plan=readdata("PR8-M/pr8m_independent_panel.json")
    for item in plan["images"]:
        assert digest(HERE/"images"/item["image"])==item["image_sha256"]
    files={}
    for path in sorted(HERE.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts and path.name!="pr8m_manifest.json":
            files[str(path.relative_to(HERE))]=digest(path)
    write_json("pr8m_manifest.json",dict(
        phase="FINISHED_MEASURED_SCOPE" if seen==count==24 else "PARTIAL_INDEPENDENT_CAPACITY",
        cst=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        region_panel_cases=5, region_independent_images=4, region_diagnostic_forwards=30,oracle_regions=True,
        new_method=False, PR9="NOT_RUN", strict_t2m=False, planned_independent_rows=24,
        completed_independent_rows=seen, reviewed_independent_rows=count,
        fixed_state_diagnostic_forward=30,zero_bias_equivalence_forward=10,
        independent_forward_saved=sum(int(r["nfe"]) for r in a if r["status"]=="COMPLETE"),
        historical_review_rows=12, seed=plan["seed"], model_source_lock=plan["source_lock"],
        tokenizer_sha256=plan["tokenizer_sha256"], formal_hosts=["server22938"],gpu=0,
        gates=gate, required_files=len(REQUIRED),files_sha256=files))
    print("sealed",seen,"completed,",count,"reviewed,",len(files),"files")


if __name__=="__main__":
    main()
