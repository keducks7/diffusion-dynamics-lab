"""CPU-only integrity, paired accuracy/repetition and report generation."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import vendor_repeat_metrics as rm
from vendor_content_metrics import content_metrics


def analyze_condition(out, dataset):
    out, dataset = Path(out), Path(dataset)
    execution = json.loads((out/"execution.json").read_text())
    manifest = json.loads((dataset/"manifest.json").read_text())
    assert execution["dataset_manifest"] == manifest
    length = execution["condition"]["length"]
    paths = list((out/"samples").glob("*.json.gz"))
    rows = {}
    docs = {str(r["pid"]): r for r in (json.loads(l) for l in (dataset/"docs.jsonl").read_text().splitlines())}
    for path in paths:
        with gzip.open(path, "rt") as stream:
            row = json.load(stream)
        pid = row["pid"]
        assert pid not in rows and pid in manifest["ids"]
        assert path.stem.removesuffix(".json") == pid
        assert row["condition"] == execution["condition"]
        assert row["visibility"] == execution["visibility"]
        assert row["refresh_interval"] == execution["refresh_interval"]
        assert row["input_image_sha256"] == docs[pid]["image_sha256"]
        trace = row["trace"]
        assert len(row["full_ids"]) == length
        assert 0 < row["nfe"] <= length and row["nfe"] == len(trace)
        assert 126336 not in row["ids"] and row["extra_validation_nfe"] == 0
        assert row["ids"] == row["full_ids"][:len(row["ids"])]
        if row["eos_found"]:
            assert row["full_ids"][row["eos_position"]] == 126348
            assert row["eos_position"] == len(row["ids"])
        p = row["expanded_prompt_length"]
        seen = set()
        block_steps = {}
        for i, event in enumerate(trace):
            pos = event["position"]
            assert event["forward"] == i+1
            assert pos not in seen and event["block_start"] <= pos < event["block_end"]
            assert row["full_ids"][pos] == event["token"] != 126336
            seen.add(pos)
            bs = event["block_start"]
            step = block_steps.get(bs, 0)
            expected_refresh = execution["condition"]["cache"] and (step == 0 or (
                execution["refresh_interval"] > 0 and step % execution["refresh_interval"] == 0))
            assert event["prefix_refresh"] == expected_refresh
            assert event["kv_length"] == p+event["visible_end"]
            expected_offset = p+bs if execution["condition"]["cache"] and not expected_refresh else 0
            assert event["query_offset"] == expected_offset
            assert event["q_length"]+expected_offset == event["kv_length"]
            if row["visibility"] == "prefix_current":
                assert event["visible_end"] == event["block_end"]
            else:
                assert event["visible_end"] == length
            block_steps[bs] = step+1
        assert set(range(len(row["ids"]))) <= seen
        row["source_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        rows[pid] = row
    expected = manifest["ids"]
    ordered = [rows[pid] for pid in expected if pid in rows]
    result = dict(length=length, n=len(ordered), expected_n=manifest["n"], complete=len(ordered) == manifest["n"],
                  accuracy_pending=not (out/"official_accuracy.json").exists(),
                  actual_nfe=sum(r["nfe"] for r in ordered),
                  mean_tokens=sum(len(r["ids"]) for r in ordered)/len(ordered) if ordered else None,
                  eos_count=sum(r["eos_found"] for r in ordered),
                  length_limit_count=sum(r["reached_length_limit"] for r in ordered),
                  generation_seconds=sum(r["seconds"] for r in ordered),
                  shared_load_timing_only=True)
    for key, transform in (("raw_token", lambda ids: ids), ("paper_layout_filtered_token", rm.strip_layout)):
        series = [transform(r["ids"]) for r in ordered]
        runs = sorted(n for ids in series for n in rm.run_lengths(ids))
        result[key] = dict(ARR_pct=100*sum(rm.arr(ids) for ids in series)/len(series) if series else None,
            SRR_pct=100*sum(bool(rm.run_lengths(ids)) for ids in series)/len(series) if series else None,
            MRL=max(runs, default=0), ARL=sum(runs)/len(runs) if runs else 0,
            p95RL=rm._quantile(runs, .95))
    content = [content_metrics(r["text"]) for r in ordered]
    result["original_text"] = {kind: sum(r[kind] for r in content) for kind in ("R1", "R2", "R3")}
    categories = sorted({r.get("category", "uncategorized") for r in ordered})
    result["by_category"] = {}
    for category in categories:
        group = [r for r in ordered if r.get("category", "uncategorized") == category]
        flags = [content_metrics(r["text"]) for r in group]
        result["by_category"][category] = dict(n=len(group),
            unique_images=len({r.get("image_id", r["pid"]) for r in group}),
            content={k: sum(r[k] for r in flags) for k in ("R1", "R2", "R3")},
            raw_token_SRR_pct=100*sum(bool(rm.run_lengths(r["ids"])) for r in group)/len(group),
            paper_token_SRR_pct=100*sum(bool(rm.run_lengths(rm.strip_layout(r["ids"]))) for r in group)/len(group),
            eos_count=sum(r["eos_found"] for r in group))
    result["sources"] = {r["pid"]: r["source_sha256"] for r in ordered}
    temporary = out/"responses.jsonl.tmp"
    with temporary.open("w") as stream:
        for row in ordered:
            record = {k: v for k, v in row.items() if k != "trace"}
            record["evaluation_status"] = "pending"
            record["content_metrics"] = content_metrics(row["text"])
            record["token_metrics"] = rm.sample_metrics(row["ids"], 126348)
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False)+"\n")
    temporary.replace(out/"responses.jsonl")
    (out/"repetition_analysis.json").write_text(json.dumps(result, indent=2))
    return result


def report(root, dataset):
    root = Path(root)
    complete = {}
    lines = ["# 视觉推理与开放生成：分块与 Prefix Cache", "",
             "ScienceQA为L256，LLaVA-Bench为L512；seed0、temperature0、每步提交1个Token。正确性与AI评分延后；待评分不能按0%解释。", "",
             "|条件|n|后续正确性评分%|原始Token ARR% / SRR%|布局过滤Token ARR% / SRR%|原文R1 / R2 / R3条数|平均NFE|EOS条数|",
             "|---|---:|---:|---|---|---|---:|---:|"]
    for out in sorted(root.iterdir()):
        if not (out/"execution.json").exists():
            continue
        a = analyze_condition(out, dataset)
        accuracy = None
        if (out/"official_accuracy.json").exists():
            score = json.loads((out/"official_accuracy.json").read_text())
            if score["complete"]:
                assert score["n"] == a["n"] == a["expected_n"]
                assert score["sample_sha256"] == a["sources"]
                accuracy = score["accuracy_pct"]
        n = a["n"]
        if not n:
            continue
        raw, paper = a["raw_token"], a["paper_layout_filtered_token"]
        content = a["original_text"]
        lines.append(f"|{out.name}|{n}|{accuracy if accuracy is not None else '待评分'}|"
            f"{raw['ARR_pct']:.4f} / {raw['SRR_pct']:.1f}|{paper['ARR_pct']:.4f} / {paper['SRR_pct']:.1f}|"
            f"{content['R1']} / {content['R2']} / {content['R3']}|{a['actual_nfe']/n:.2f}|{a['eos_count']}|")
        if a["complete"]:
            complete[out.name] = a
    pairs = []
    # Join by actual problem ID; never by framework request execution order.
    for left, right in (("full_nocache", "block32_nocache"), ("full_prefix", "block32_prefix"),
                        ("full_nocache", "full_prefix"), ("block32_nocache", "block32_prefix")):
        if left not in complete or right not in complete:
            continue
        def load(name):
            rows = {}
            for f in (root/name/"samples").glob("*.json.gz"):
                with gzip.open(f, "rt") as stream:
                    r = json.load(stream)
                rows[r["pid"]] = r
            return rows
        a, b = load(left), load(right)
        ea = json.loads((root/left/"execution.json").read_text())
        eb = json.loads((root/right/"execution.json").read_text())
        for key in ("visibility", "refresh_interval", "model_path", "dataset_manifest", "files_sha256"):
            assert ea[key] == eb[key], (key, "Do not pool incompatible protocols")
        assert a.keys() == b.keys()
        for pid in a:
            assert (a[pid]["prompt_sha256"], a[pid]["input_image_sha256"]) == (b[pid]["prompt_sha256"], b[pid]["input_image_sha256"])
        pair = dict(before=left, after=right, n=len(a), content={})
        for k in ("R1", "R2", "R3"):
            flags = [(content_metrics(a[pid]["text"])[k], content_metrics(b[pid]["text"])[k]) for pid in a]
            pair["content"][k] = dict(before_positive=sum(x for x,y in flags),
                after_positive=sum(y for x,y in flags), positive_to_negative=sum(x and not y for x,y in flags),
                negative_to_positive=sum(not x and y for x,y in flags))
        leftscore, rightscore = root/left/"official_accuracy.json", root/right/"official_accuracy.json"
        if leftscore.exists() and rightscore.exists():
            sa, sb = json.loads(leftscore.read_text()), json.loads(rightscore.read_text())
            if sa["complete"] and sb["complete"]:
                flags = [(sa["rows"][pid]["correct"], sb["rows"][pid]["correct"]) for pid in a]
                pair["accuracy"] = dict(correct_to_wrong=sum(x and not y for x,y in flags),
                                         wrong_to_correct=sum(not x and y for x,y in flags))
        pairs.append(pair)
    (root/"paired_analysis.json").write_text(json.dumps(pairs, indent=2))
    lines += ["", "原始和布局过滤Token指标独立报告；R1/R2/R3沿用此前词、短语、精确句子定义。",
              "Prefix Cache仅保存当前块之前的KV；默认无未来块可见，块内双向注意力。分块对照同时改变可见上下文。",
              "实际NFE相同不代表FLOPs相同；共享GPU计时不作为严格吞吐排名。"]
    (root/"RESULTS.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--dataset", required=True)
    args = ap.parse_args()
    report(args.root, args.dataset)
