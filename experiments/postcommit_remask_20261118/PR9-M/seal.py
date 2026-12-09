"""Seal actual PR9-M evidence, leaving prospective conditions explicitly unfinished."""
from ast import literal_eval
from datetime import datetime,timezone,timedelta
from hashlib import sha256
from pathlib import Path
import gzip,json,re,struct

from common import ROOT,HERE,readdata,rows,write_json

REQUIRED="""pr9m_manifest.json pr9m_frozen_states.jsonl pr9m_prompt_templates.json pr9m_prompt_geometry.json
pr9m_prediction_distribution.csv pr9m_prompt_echo_analysis.csv pr9m_fixed_state_report.md
pr9m_generation_results.csv pr9m_commitment_trace.jsonl pr9m_target_commitment.csv
pr9m_fact_gain_loss.csv pr9m_semantic_propositions.jsonl pr9m_repetition_migration.csv pr9m_quality_review.html
pr9m_factorial_ablation.csv pr9m_static_dynamic_comparison.csv pr9m_eot_boundary_audit.csv
pr9m_eot_capacity_analysis.md pr9m_related_work_overlap.md pr9m_cost_report.csv
pr9m_research_gate.json pr9m_report.md""".split()


def assert_hashlist(file):
    lines=file.read_text().splitlines()
    for l in lines:
        sha,name=l.split()
        assert sha256((file.parent/name).read_bytes()).hexdigest()==sha,name
    return len(lines)


def npy_files(plan):
    for c in plan["cases"]:
        p=HERE/"evidence/results"/c["case"]
        for i in range(6):
            file=p/f"D{i}_risk_logp.npy.gz"
            with gzip.open(file,"rb") as raw:
                assert raw.read(6)==b"\x93NUMPY"
                major,minor=raw.read(2)
                length=int.from_bytes(raw.read(2 if major==1 else 4),"little")
                header=literal_eval(raw.read(length).decode().strip())
                assert header["shape"]==(len(c["select"]),126349)
                assert header["descr"].endswith("f8")
                # Entire NumPy stream is consumed and gzip CRC verified.
                assert len(raw.read())==len(c["select"])*126349*8
    return 24


def main():
    for file in REQUIRED:
        if file!="pr9m_manifest.json":assert (HERE/file).stat().st_size>0,file
    for page in ("pr9m_report.md","pr9m_fixed_state_report.md","pr9m_eot_capacity_analysis.md","pr9m_quality_review.html"):
        for link in re.findall(r'\]\(([^)]+)\)|src="([^"]+)"',(HERE/page).read_text()):
            target=next(x for x in link if x)
            if not target.startswith("https://"):assert (HERE/target.split("#")[0]).exists(),(page,target)
    hist=readdata("PR9-M/pr9m_archive_audit.json")
    assert sha256((ROOT/"PR8-M/pr8m_report.md").read_bytes()).hexdigest()==hist["pr8_original_report_sha256"]
    totals=readdata("PR9-M/summary.json")
    old_plan=readdata("PR9-M/pr9m_plan.json")
    n=npy_files(old_plan)
    assert n==assert_hashlist(HERE/"evidence/risk_distributions.sha256")
    assert_hashlist(HERE/"evidence/result_list.sha256")
    assert totals["measured_forwards"]<=old_plan["budget"]["max_total_new"]
    status=readdata("PR9-M/evidence/dispatch.json")
    complete= (status["status"]=="COMPLETE" and totals["fixed_arms"]==24 and totals["completed_generation"]==56 and totals["reviewed_generation"]==56)
    files={str(p.relative_to(HERE)):sha256(p.read_bytes()).hexdigest() for p in sorted(HERE.rglob("*"))
           if p.is_file() and p.name!="pr9m_manifest.json" and "__pycache__" not in p.parts}
    write_json("pr9m_manifest.json",dict(date_cst=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        status="COMPLETE_FROZEN_PANEL" if complete else "PARTIAL_PANEL",authority="22938 card 0, shared stable policy unchanged",
        model_source_lock=old_plan["source_lock"],tokenizer_sha256=old_plan["tokenizer_sha256"],freeze_budget=old_plan["budget"],
        measurements=totals,temperature=0,cache=False,strict_t2m=False,observed_full_vocabulary_risk_files=24,
        research_gate=readdata("PR9-M/pr9m_research_gate.json"),files_sha256=files,PR10="NOT_RUN"))
    print("seal",totals,complete)


if __name__=="__main__":
    main()
