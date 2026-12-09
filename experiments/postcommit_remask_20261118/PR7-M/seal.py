"""Check all PR7-M deliverables and freeze the observed results."""
import hashlib
import json
import re
from datetime import datetime, timezone, timedelta
from pathlib import Path

from common import HERE,ROOT,rows,readdata,digest,write_csv,write_json

required = """pr7m_manifest.json pr7m_archive_coverage.csv pr7m_model_equivalence.json
pr7m_frozen_image_panel.json pr7m_visual_fact_annotations.jsonl
pr7m_prediction_dynamics.jsonl pr7m_virtual_candidate_outcomes.csv pr7m_prediction_persistence.csv
pr7m_matched_candidate_controls.csv pr7m_precommitment_timeline.csv pr7m_lockin_analysis.md
pr7m_fixed_granularity_results.csv pr7m_top1_capacity_results.csv pr7m_length_matched_comparison.csv
pr7m_commitment_distribution.csv pr7m_eot_analysis.csv pr7m_semantic_propositions.jsonl
pr7m_fact_coverage.csv pr7m_fact_gain_loss.csv pr7m_information_density.csv
pr7m_fact_formation_timeline.csv pr7m_information_saturation.csv pr7m_quality_review.html
pr7m_cross_mechanism_summary.csv pr7m_research_gate.json pr7m_cost_report.csv pr7m_report.md""".split()


def verify():
    for file in required:
        if file!="pr7m_manifest.json":
            assert (HERE/file).stat().st_size>0,file
    for report in ("pr7m_report.md","pr7m_lockin_analysis.md","pr7m_quality_review.html"):
        contents=(HERE/report).read_text()
        for link in re.findall(r'\]\(([^)]+)\)|src="([^"]+)"',contents):
            name=next(s for s in link if s)
            assert (HERE/name.split("#")[0]).exists(),name
    for line in (HERE/"gpu_evidence/results.sha256").read_text().splitlines():
        sha,name=line.split()
        assert digest("PR7-M/gpu_evidence/"+name)==sha
    assert readdata("PR7-M/gpu_evidence/dispatch.json")["status"]=="COMPLETE"
    top=list(rows("PR7-M/pr7m_top1_capacity_results.csv"))
    fix=list(rows("PR7-M/pr7m_fixed_granularity_results.csv"))
    assert len(fix)==24 and len(top)==12 and all(r["status"]=="COMPLETE" for r in fix+top)
    assert len({(r["image_id"],r["L"]) for r in top})==12
    assert all(json.loads(r["actual_write_distribution"])=={"1":int(r["actual_nfe"])} for r in top)
    contents=readdata("PR7-M/pr7m_model_equivalence.json")
    overlap=[r for r in contents["native_and_pr3_as_archived"] if r["condition"]=="E8_FIXED4_VS_PR6_B0"]
    assert len(overlap)==16 and sum(r["passed"] for r in overlap)==14
    assert readdata("PR7-M/pr7m_pr6r_closeout.json")["formal_paths"]==120


def main():
    verify()
    budget=[r for r in rows("PR7-M/pr7m_cost_report.csv") if not r["scope"].startswith("PR6_R_M0")]
    assert sum(int(r["new_forward"]) for r in budget)==256
    extra=[dict(path="PR6-R formal suffix",scope="PR6_R_M0_FORMAL",source="NEW_PR6R_FORMAL",new_forward=925,reused_forward=0),
           dict(path="PR6-R two archived validation cohorts",scope="PR6_R_M0_VALIDATION",source="NEW_PR6R_REGRESSION",new_forward=320,reused_forward=0)]
    write_csv("pr7m_cost_report.csv",budget+extra)
    sources = ["PR0/pr0_prediction_entropy.csv","PR2/pr2_virtual_repetition_events.csv",
          "PR2/pr2_virtual_sequence_timeline.jsonl","PR3/plan.json","PR3/gpu_evidence/final_outputs.sha256",
          "E8/e8_length_generation.jsonl","L0/l0_visual_fact_inventory.jsonl","L0/l0_semantic_capacity.csv",
          "ST0/st0_fact_completion_timeline.csv","ST0/st0_generation_results.csv",
          "PR6/run_plan.json","PR6-R/pr6r_manifest.json","PR6-R/expected_old_hashes.json",
          "PR6-R/gpu_evidence/results.sha256"]
    artifacts = {str(p.relative_to(HERE)):hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in HERE.rglob("*") if p.is_file() and p.name!="pr7m_manifest.json" and "__pycache__" not in p.parts}
    write_json("pr7m_manifest.json",dict(date_cst=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        state="COMPLETE_DEVELOPMENT_PANEL_WITH_HISTORICAL_MAPPING_LIMITS",pr6r_paths=120,pr6r_validation_paths=10,
        m1_paths=24,m1_reused_native_forward=1017,m2_paths_reused=24,m3_paths=12,m3_paths_new=4,
        st0_paths_verified=32,new_formal_forward_pr6r=925,new_diagnostic_forward_pr6r=320,new_forward_pr7m=256,
        pr7m_gpu_measurements=dict(host="server22938",gpu=0,minimum_free_mib=32000,
                                  stable_seconds=60,abort_own_below_mib=4096,cuda_admission="COMPLETE"),
        cpu_analysis_seconds=dict(dynamics=readdata("PR7-M/dynamics_summary.json")["elapsed_cpu_seconds"],
                                  capacity=readdata("PR7-M/capacity_summary.json")["elapsed_cpu_seconds"]),
        preregistered_intervention="no new method",independent_validation="NOT_RUN",
        diagnostics_known_missing=["Complete historical logits", "Top10", "Full semantic counts on archived Top1 L128/L256",
             "Core/detail split in archived L0", "Canonical matching of extra facts across all conditions"],
        costs_may_share_reused_paths=True,history_source_sha256={s:digest(s) for s in sources},
        deliverable_count=len(required),artifacts_sha256=artifacts))


if __name__=="__main__":
    main()
