"""Validate historical inputs and seal the local PR6-R resource-wait snapshot."""
import csv
import datetime
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    original = HERE / "../PR6"
    old = json.loads((original / "pr6_manifest.json").read_text())
    runtime = json.loads((HERE / "dispatch_snapshot.json").read_text())
    with (HERE / "pr6r_completed_paths.csv").open() as results:
        paths = list(csv.DictReader(results))
    counts = Counter(r["status"] for r in paths)
    assert counts == {"COMPLETE": 100, "PENDING_GPU": 20}, counts
    inherited = json.loads((HERE / "expected_old_hashes.json").read_text())
    assert len(inherited) == 100
    for name, sha in inherited.items():
        assert digest(original / "gpu_evidence/worker_results" / name) == sha, name
    assert runtime["status"] == "WAITING_FOR_STABLE_FREE_MEMORY" and not runtime["worker_pid"]
    manifest_path = HERE / "pr6r_manifest.json"
    artifacts = sorted(x for x in HERE.iterdir() if x.is_file() and x != manifest_path)
    links = re.findall(r"\]\(([^)]+)\)", (HERE / "pr6_final_report.md").read_text())
    assert all(link == manifest_path.name or (HERE / link.split("#")[0]).exists() for link in links)
    with (HERE / "pr6r_paired_quality.csv").open() as quality:
        assert len(list(csv.DictReader(quality))) == 10
    manifest = {
        "state": "PARTIAL_RESOURCE_WAIT",
        "snapshot_time_cst": datetime.datetime.fromtimestamp(
            runtime["epoch"], datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec="seconds"),
        "host": "server22938",
        "working_directory": "/root/likeda/research_20261201/PR6-R",
        "authorized_gpu": 0,
        "observed_free_mib": runtime["card"]["free_mib"],
        "admission_min_free_mib": runtime["min_free_mib"],
        "stable_seconds": runtime["stable_seconds"],
        "stop_own_worker_below_mib": runtime["stop_own_below_mib"],
        "dispatcher_status": runtime["status"],
        "dispatcher_pid": runtime["pid"],
        "active_gpu_worker_pid": runtime["worker_pid"],
        "dispatch_wait_window_hours": 6,
        "frozen_plan_sha256": old["plan_sha256"],
        "tokenizer_sha256": old["tokenizer_sha256"],
        "historical_pr6_manifest_sha256": digest(original / "pr6_manifest.json"),
        "planned_formal_paths": len(paths),
        "formal_paths_verified": counts["COMPLETE"],
        "production_paths_waiting": counts["PENDING_GPU"],
        "formal_forward_archived": sum(int(r["nfe"]) for r in paths if r["status"] == "COMPLETE"),
        "new_gpu_forward_observed": 0,
        "exact_failure_gpu_replay": "PENDING_GPU",
        "regression_paths_required": 10,
        "regression_paths_completed": 0,
        "quality_reviewed_distinct_changed_outputs": 10,
        "quality_review_images": 4,
        "quality_review_role": "Image-paired assistant review under coded labels; no independent human review",
        "PR6_D": "NOT_RUN",
        "PR7": "NOT_RUN",
        "unchanged_frozen_protocol": {"temperature": 0, "full_window": True, "cache": False,
                                      "length_equals_block": True, "extra_steps_for_interventions": False},
        "evidence_of_old_100_files": "expected_old_hashes.json",
        "artifacts_sha256": {x.name: digest(x) for x in artifacts},
        "unverified": ["Exact CUDA failing frame", "Two matched-cohort GPU regression",
                       "20 missing formal paths and quality review of resulting distinct outputs",
                       "Generalization or causal effect of adaptive quota"],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(manifest["snapshot_time_cst"], runtime["status"], manifest["formal_forward_archived"], len(artifacts))


if __name__ == "__main__":
    main()
