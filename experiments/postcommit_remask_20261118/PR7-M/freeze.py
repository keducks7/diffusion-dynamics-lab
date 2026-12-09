import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
read = lambda name: json.loads((ROOT / name).read_text())
hashfile = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
old = read("PR6/run_plan.json")
top = read("PR3/plan.json")
assert all(top[k] == old[k] for k in ("environment", "source_lock", "tokenizer_sha256", "seed"))
images = {c["image"]["image_id"]: c["image"] for c in old["cells"]}
top_images = sorted({c["image"]["image_id"] for c in top["A"]})
facts = {int(v["image_id"]): v for v in map(json.loads, (ROOT / "L0/l0_visual_fact_inventory.jsonl").read_text().splitlines())}
for k in images:
    assert facts[k]["image_sha256"] == images[k]["image_sha256"]
    assert hashfile(ROOT / "PR6/images" / images[k]["image"]) == images[k]["image_sha256"]
inventory = []
for k in sorted(images):
    r = facts[k]
    inventory.append(dict(image_id=k, sha256=r["image_sha256"], frozen_reference=r["frozen_reference"],
        source="L0/l0_visual_fact_inventory.jsonl", annotator="assistant, original L0 image-only inventory",
        core_detail_status="MISSING_HISTORICAL_SPLIT", ambiguous="EXCLUDED_FROM_FROZEN_DENOMINATOR"))
(HERE / "pr7m_visual_fact_annotations.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in inventory))
panel = dict(fixed_granularity=list(images.values()), top1=[images[k] for k in top_images],
             top1_source="PR3-A1 frozen four images; L128 and L256 from PR3", additional_validation="NOT_RUN_NOT_FROZEN",
             no_expansion_without_gate=True, facts_sha256=hashfile(HERE / "pr7m_visual_fact_annotations.jsonl"))
(HERE / "pr7m_frozen_image_panel.json").write_text(json.dumps(panel, indent=2, ensure_ascii=False)+"\n")
run = {k: old[k] for k in ("environment","source_lock","tokenizer_sha256","seed")}
run.update(cases=[dict(image=images[k], prefill_sha=next(c["prefill_sha"] for c in old["cells"] if c["image"]["image_id"]==k)) for k in top_images],
           L=64, B=64, S=64, panel_sha256=hashfile(HERE / "pr7m_frozen_image_panel.json"))
(HERE / "run_plan.json").write_text(json.dumps(run, indent=2)+"\n")
(HERE / "run_plan.sha256").write_text(hashfile(HERE / "run_plan.json")+"\n")
