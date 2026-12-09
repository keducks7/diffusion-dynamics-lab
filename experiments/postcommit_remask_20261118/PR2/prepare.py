"""Freeze PR2 against the same eight verified PR0 images and F1 evidence."""
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


def main():
    plan = read(SOURCE / "PR0/plan.json")
    assert digest(SOURCE / "PR0/plan.json") == read(SOURCE / "PR0/seal.json")["plan_sha256"]
    cpu = read(SOURCE / "PR1/cpu_summary.json")
    assert digest(SOURCE / "PR1/states.json.gz") == cpu["archived_state_sha"]
    with gzip.open(SOURCE / "PR1/states.json.gz", "rt") as stream:
        native = json.load(stream)
    assert len(native) == 40
    hidden = read(SOURCE / "PR1/hidden_receipt.json")["f1_layer31_sha256"]
    selected_paths = {f"{im['panel_index']:02}_L{length}_S{length//4}"
                      for im in plan["panel"] for length in (128, 256)}
    paths = {p: [] for p in selected_paths}
    with (SOURCE / "PR0/pr0_prediction_entropy.csv").open() as stream:
        for r in csv.DictReader(stream):
            if r["forward"] == "1" and r["path"] in paths:
                paths[r["path"]].append(dict(pos=int(r["pos"]), entropy=float(r["entropy"]),
                    top_ids=json.loads(r["top_ids"]), top_probs=json.loads(r["top_probs"])))
    frozen = dict(tau=0.90, panel=plan["panel"], seed=plan["seed"], environment=plan["environment"],
        tokenizer_sha256=plan["tokenizer_sha256"], source_lock=plan["source_lock"], f1={"128": {}, "256": {}})
    f1_fields = ("g0", "processed_shapes", "raw_input_ids", "vision_start", "vision_end", "image_sha256", "full_prompt")
    for key in sorted(paths):
        p = native[key]
        f = p["trace"][0]
        assert len(paths[key]) == p["L"] and {a["pos"] for a in paths[key]} == set(range(p["L"]))
        frozen["f1"][str(p["L"])][str(p["image_id"])] = dict(path=key, L=p["L"], before=f["before"],
            prefill_sha=p["geometry"]["prompt_embedding_sha256"], geometry={k:p["geometry"][k] for k in f1_fields},
            native_candidates=f["native_candidates"], fixed_planned=f["positions"], prediction_rows=paths[key],
            probe_sha=None, layer31_sha256=hidden[key])
    # Preserve the only byte-level native witness at its original matched configuration.
    historical = read(SOURCE / "PR1/pr1_state_validation.json")["lens"]["witness"]
    p = native[historical["path"]]
    comparator = frozen["f1"][str(p["L"])][str(p["image_id"])]
    assert hidden[historical["path"]] == comparator["layer31_sha256"] and historical["forward"] == 1
    comparator["probe_sha"] = historical["expected_logit_sha256"]
    assert len(frozen["panel"]) == len(frozen["f1"]["128"]) == len(frozen["f1"]["256"]) == 8
    write(HERE / "threshold_plan.json", frozen)
    (HERE / "threshold_plan.sha256").write_text(digest(HERE / "threshold_plan.json") + "\n")
    images = HERE / "images"
    images.mkdir(exist_ok=True)
    for item in frozen["panel"]:
        source = SOURCE / "sources/images/images" / item["image"]
        assert digest(source) == item["image_sha256"]
        shutil.copyfile(source, images / source.name)
    rows = {r["image_id"]: r for r in map(json.loads, (SOURCE / "L0/l0_visual_fact_inventory.jsonl").read_text().splitlines())}
    assert all(rows[x["image_id"]]["image_sha256"] == x["image_sha256"] for x in plan["panel"])
    write(HERE / "frozen_visual_facts.json", [rows[row["image_id"]] for row in plan["panel"]])
    (HERE / "frozen_visual_facts.sha256").write_text(digest(HERE / "frozen_visual_facts.json") + "\n")


if __name__ == "__main__":
    main()
