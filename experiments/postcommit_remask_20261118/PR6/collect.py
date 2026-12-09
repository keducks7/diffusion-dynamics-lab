"""Build stable delivery tables from complete, SHA-checked per-arm records."""
from collections import Counter
import csv,gzip,html,json
from pathlib import Path

from audit import HERE, ROOT, KINDS, MASK, EOT, sha, writecsv


def main():
    plan=json.loads((HERE/"run_plan.json").read_text())
    evidence=HERE/"gpu_evidence"
    output=evidence/"worker_results"
    available={}
    proof=evidence/"results.sha256"
    if proof.exists():
        for line in proof.read_text().splitlines():
            h,name=line.split(maxsplit=1)
            path=evidence/name
            assert sha(path)==h,name
            if name.endswith(".json.gz"):
                with gzip.open(path,"rt") as stream:
                    r=json.load(stream)
                available[r["path"],r["arm"]]=r
    with (ROOT/"PR2/pr2_fixed_threshold_comparison.csv").open() as f:
        old_review={row["path"]:row for row in csv.DictReader(f) if row["policy"]=="fixed"}
    image_sections=[]
    results=[]; cost=[]; match_rows=[]
    tracefile=HERE/"pr6_commitment_selection_trace.jsonl"
    h=html.escape
    with tracefile.open("w") as stream:
      for c in plan["cells"]:
        tag=c["path"]
        image=c["image"]
        arms=[]
        for arm in plan["arms"]:
            r=available.get((tag,arm))
            key=dict(path=tag,image_id=image["image_id"],L=c["L"],B=c["L"],S=c["S"],arm=arm)
            if r is None:
                results.append(dict(**key,status="PENDING_GPU",visual_quality="MISSING"))
                cost.append(dict(**key,status="PENDING_GPU",new_model_forwards="MISSING"))
                if arm.startswith("B3"):
                    match_rows.append(dict(**key,status="PENDING_GPU",matched_reference=arm[3:]))
                continue
            frames=r["trace"]
            assert len(frames)==r["nfe"]
            for i,f in enumerate(frames):
                assert len(f["original_planned_positions"])==len(f["planned_positions"])
                assert f["forward"]==i+1
                if i:assert f["real"]==frames[i-1]["after"]
                sr=f["adjusted_candidates"]
                stream.write(json.dumps(dict(record="GPU_NATIVE_TRAJECTORY",**key,**f),separators=(",",":"),ensure_ascii=False)+"\n")
                if arm.startswith("B3"):
                    match_rows.append(dict(**key,status=r["status"],matched_reference=arm[3:],forward=f["forward"],**sr,
                       confidence_rank_loss_gap=sr["confidence_rank_loss"]-sr["matched_reference_rank_loss"]))
            co=Counter()
            for f in frames:
                co.update(dict(deferred=f["adjusted_candidates"]["deferred"],fallbacks=int(f["adjusted_candidates"]["fallback_used"]),
                   reforecasts=len(f["reforecast_from_previous"]),changed_top1=sum(j["changed"] for j in f["reforecast_from_previous"]),
                   actual_writes=len(f["actual_writes"])))
            count={}
            for k in KINDS:
                n=r["events"].get(k,0)
                count[k+"_events"]=n
                count[k+"_present"]="MISSING" if not n and r["unaligned_ranges"] else bool(n)
                count[k+"_coverage_token_fraction"]=r["covered_token_fraction"].get(k,0.) if n or not r["unaligned_ranges"] else "MISSING"
            old=old_review.get(tag)
            reuse=old is not None and r["ids"]==c["ids"] and r["text"]==old["text"] and old["quality_status"] not in ("", "MISSING")
            quality=dict(visual_quality="REUSED_EXACT_PR2" if reuse else "PENDING_IMAGE_TEXT_REVIEW")
            if reuse:
                for col in ("independent_correct_facts","false_unique_facts","unverifiable_unique_facts","language_quality","semantic_redundancy","quality_evidence"):
                    quality[col]=old[col]
            results.append(dict(**key,status=r["status"],**quality,**count,**co,
                nfe=r["nfe"],effective_length=r["effective_length"],first_eot=r["first_eot"],parity=r["parity"],
                unaligned_ranges=r["unaligned_ranges"],actual_write_schedule=[len(f["actual_writes"]) for f in frames]))
            cost.append(dict(**key,status=r["status"],new_model_forwards=r["nfe"],model_and_observer_seconds=r["seconds"],
                selector_and_trace_seconds=r["selection_seconds"],peak_reserved_mib=r["peak_reserved_mib"]))
            arms.append(f'<details><summary>{h(arm)} · {h(r["status"])}</summary><p>{h(r["text"])}</p></details>')
        img="images/"+image["image"]
        assert (HERE/img).is_file()
        image_sections.append(f'<section><h2>{h(tag)} · COCO {image["image_id"]}</h2><img src="{h(img)}" alt="COCO 原图"><p>{h(image["prompt"])}</p>'+
                              (''.join(arms) if arms else '<p>本条件尚无已审计的 GPU 终态。</p>')+'</section>')
    writecsv("pr6_generation_results.csv",results)
    writecsv("pr6_matched_perturbation.csv",match_rows)
    writecsv("pr6_cost_report.csv",cost)
    (HERE/"pr6_quality_review.html").write_text(
       '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>PR6 固定图文审阅</title>'
       '<style>body{margin:2rem auto;max-width:66rem;padding:0 1rem;font:16px/1.6 system-ui}section{border-top:1px solid #bbb}img{max-width:min(26rem,100%);max-height:26rem}p{white-space:pre-wrap}</style>'
       '<h1>PR6 固定图文审阅</h1><p>原图与可验证的生成终态。同图、最终 Token IDs 与全文相同时可复用 PR2 审阅，其他改写保留待逐图检查。</p>'
       +''.join(image_sections)+'</html>')
    print("audited GPU arms",len(available),"of",len(results),"forwards",sum(r["nfe"] for r in available.values()))


if __name__=="__main__":
    main()
