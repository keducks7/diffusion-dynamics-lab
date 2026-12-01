"""Freeze the PR0 development panel from native E8 labels before instrumentation."""
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = BASE.parents[1]
E8 = BASE / "E8"
P2 = ROOT / "server22938_backup_20261107/payload/dLLM-dVLM-Phenomena/outputs/p2/n100"
SEED = 20261130
CONFIGS = [(128, 32), (128, 16), (128, 64), (256, 32), (256, 64)]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_frozen(name, data):
    p = HERE / name
    data = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if p.exists():
        assert p.read_text() == data, p
    else:
        p.write_text(data)


def compact_trace(row):
    return dict(ids=row["ids"], raw_ids=row["raw_ids"], nfe=row["nfe"], trace=[
        {k: frame[k] for k in ("before", "after", "positions", "proposed")} for frame in row["trace"]])


def main():
    ev = E8 / "e8_length_generation.jsonl"
    tax = E8 / "e8_length_repetition.csv"
    src = E8 / "panel.json"
    plan = json.loads(src.read_bytes())
    flags = defaultdict(dict)
    for r in csv.DictReader(tax.open()):
        if r["config"] in {"L128_S32", "L256_S32", "L256_S64"}:
            flags[int(r["panel_index"])][r["config"]] = [
                k for k, col in (("R1", "content_r1"), ("R2", "content_r2"), ("R3", "content_sentence_r3")) if r[col] == "True"
            ]
    assert len(flags) == 24 and all(len(x) == 3 for x in flags.values())
    strata = {"sentence": [], "local": [], "ordinary": []}
    for i, configs in flags.items():
        name = "ordinary" if not configs["L128_S32"] else "sentence" if any("R3" in f for f in configs.values()) else "local"
        strata[name].append(i)
    rng = random.Random(SEED)
    images = []
    for name, count, holdout in (("sentence", 3, 1), ("local", 3, 1), ("ordinary", 2, 1)):
        pool = sorted(strata[name])
        # Include otherwise sparse R2 on the local stratum without looking at PR0 data.
        if name == "local":
            r2 = [i for i in pool if any("R2" in f for f in flags[i].values())]
            chosen = rng.sample(r2, min(len(r2), 2))
            chosen += rng.sample([i for i in pool if i not in chosen], count-len(chosen))
        else:
            chosen = rng.sample(pool, count)
        for order, i in enumerate(chosen):
            item = plan["panel"][i]
            actual = BASE/"sources/images/images"/item["image"]
            assert sha(actual) == item["image_sha256"]
            images.append({k: item[k] for k in ("panel_index", "case", "image_id", "image", "image_sha256", "prompt",
                                             "conv_template", "expanded_prompt_tokens", "source_index")} | dict(
                stratum=name, split="test" if order < holdout else "development", native_labels=flags[i]))
    by_index = {r["panel_index"]: r for r in images}
    references = {}
    for line in ev.read_text().splitlines():
        r = json.loads(line)
        if r["panel_index"] in by_index and (r["L"], r["S"]) in [(128,32),(256,32),(256,64)]:
            references[f'{r["panel_index"]:02}_L{r["L"]}_S{r["S"]}'] = compact_trace(r)
    p2 = P2/"Vanilla_S64"
    for r in images:
        raw = json.loads((p2/"traces"/f'{r["source_index"]:03}.json').read_text())
        assert raw["ids_equal"] and raw["nfe"] == len(raw["trace"]) == raw["nfe_reference"]
        z = dict(ids=raw["metrics"]["ids"], raw_ids=raw["trace"][-1]["after"], nfe=raw["nfe"], trace=raw["trace"])
        references[f'{r["panel_index"]:02}_L128_S64'] = compact_trace(z)
    assert len(references) == 32
    write_frozen("references.json", references)
    out = dict(panel=images, configs=[dict(L=l,B=l,S=s) for l,s in CONFIGS], seed=0, selection_seed=SEED,
               environment=plan["environment"], source_lock=plan["source_lock"], tokenizer_sha256=plan["tokenizer_sha256"],
               layers=[8,16,24,31], low_visual_mass=1e-6, attention_topk=8, baseline_probe="first image L128/B128/S16",
               selection="Seeded strata from E8 native R1/R2/formal R3. First selected image per stratum held out from thresholds. Ordinary stratum is clean in L128/S32, not necessarily clean under other settings.",
               opportunities="Take all adjacent subword pairs, fixed lags 2/4/8/16 and up to two nearest same current Top-1 subword pairs within lag 16. At least one member must currently be MASK for online pair scoring.",
               split={"development": [r["image_id"] for r in images if r["split"]=="development"],
                      "test": [r["image_id"] for r in images if r["split"]=="test"]},
               source_sha256={"e8_panel":sha(src),"e8_generation":sha(ev),"e8_taxonomy":sha(tax),
                              "references":sha(HERE/"references.json")},
               archive_audit={"E8_native_paths_in_panel":24,"P2_S64_native_paths_in_panel":8,
                              "L128_S16_archive":"MISSING", "complete_vocab_entropy":"MISSING",
                              "all_mask_top5_and_temporal_js":"MISSING", "per_head_visual_stats":"MISSING",
                              "full_hidden_states":"MISSING", "isolated_E8_condition_probes_reusable_as_native":False})
    write_frozen("plan.json", out)
    write_frozen("seal.json", {"plan_sha256":sha(HERE/"plan.json")})
    print([(r["panel_index"],r["image_id"],r["stratum"],r["split"]) for r in images])

if __name__ == "__main__":
    main()
