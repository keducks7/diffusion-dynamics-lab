"""Seal actual PR6-R continuation while retaining its earlier partial report."""
import json
from pathlib import Path

from common import ROOT,HERE,readdata,rows,digest,write_json

src="PR6-R/gpu_evidence/"
controller=readdata(src+"dispatch.json")
result=readdata(src+"worker_results/complete.json")
frames=readdata(src+"worker_results/observer_failure_replay.json")
paths=list(rows("PR6-R/pr6r_completed_paths.csv"))
assert controller["status"]=="COMPLETE" and controller["exit_code"]==0
assert len(paths)==120 and all(r["status"]=="COMPLETE" and r["mask_count"]=="0" for r in paths)
assert result["verified_old_paths"]==100 and result["result_count"]==20
assert len(result["validation"])==10 and all(r["pass_exact"] for r in result["validation"].values())
exact=next(f for f in frames if f["forward"]==57)
assert exact["prefix_ids_bitwise_equal"] and exact["prefix_embeddings_bitwise_equal"]
assert exact["actual_new_write_relative"]==[54]
new=0
for line in (ROOT/src/"results.sha256").read_text().splitlines():
    sha,name=line.split()
    target=src+name
    assert digest(target)==sha
    r=readdata(target)
    b=readdata(target.split("_B")[0]+"_B0.json.gz")
    assert all(r[k]==b[k] for k in ("ids","text","nfe","first_eot"))
    new+=r["nfe"]
assert new==925
data=dict(status="COMPLETE",formal_paths=len(paths),formal_forward=sum(int(r["nfe"]) for r in paths),
          new_formal_forward=new,gpu_regression_forward=sum(v["forward"] for v in result["validation"].values()),
          exact_failure_replayed=True,matched_cohorts=2,regression_passed=10,changed_outputs_new=0,
          quality_review_new="REUSE_EXACT_WITHIN_IMAGE_NO_NEW_CHANGED_OUTPUTS",
          exact_frame={k:exact[k] for k in ("forward","generation_start","raw_topk_indices","raw_topk_scores",
                "native_planned_quota","legal_finite_generation_masks","prefix_placeholder_positions",
                "prefix_ids_bitwise_equal","prefix_embeddings_bitwise_equal","actual_new_write_relative","eot_before")},
          preserved_root_report="PR6-R/pr6_final_report.md",
          evidence_sha256={n:digest(src+n) for n in ("worker_results/complete.json","worker_results/observer_failure_replay.json",
               "worker_results/pr6r_observer_validation.json","dispatch.json","results.sha256")})
write_json("pr7m_pr6r_closeout.json",data)
