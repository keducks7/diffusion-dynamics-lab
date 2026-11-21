"""Integrity rejects corrupted commit traces; raw/layout metrics stay distinct."""
import gzip
import json
import tempfile
from pathlib import Path
from analyze import analyze_condition


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        dataset, out = root/"data", root/"run"
        dataset.mkdir()
        (out/"samples").mkdir(parents=True)
        manifest = dict(ids=["1"], n=1)
        (dataset/"manifest.json").write_text(json.dumps(manifest))
        (dataset/"docs.jsonl").write_text(json.dumps(dict(pid="1", image_sha256="image"))+"\n")
        condition = dict(name="block32_prefix", cache=True, block=32)
        execution = dict(condition=condition, dataset_manifest=manifest, visibility="prefix_current", refresh_interval=0)
        (out/"execution.json").write_text(json.dumps(execution))
        tokens = [11, 198, 11]
        trace = [dict(forward=i+1, block=0, block_start=0, block_end=32,
                      visible_end=32, prefix_refresh=i==0, q_length=35 if i==0 else 32,
                      kv_length=35, query_offset=0 if i==0 else 3, position=i, token=t)
                 for i, t in enumerate(tokens+[126348])]
        row = dict(pid="1", condition=condition, ids=tokens, full_ids=tokens+[126348]+[126336]*252,
            trace=trace, nfe=4, text=",\n,", eos_found=True, eos_position=3,
            reached_length_limit=False, expanded_prompt_length=3, seconds=1,
            extra_validation_nfe=0, input_image_sha256="image", visibility="prefix_current", refresh_interval=0)
        def write():
            with gzip.open(out/"samples/1.json.gz", "wt") as f:
                json.dump(row, f)
        write()
        result = analyze_condition(out, dataset)
        assert result["raw_token"]["ARR_pct"] == 0
        assert result["paper_layout_filtered_token"]["ARR_pct"] == 100
        assert result["accuracy_pending"] and not result["complete"]
        row["trace"][1]["position"] = 0
        write()
        try:
            analyze_condition(out, dataset)
        except AssertionError:
            pass
        else:
            raise AssertionError("Duplicate commits must be rejected")
    print("Offline checks passed: raw/filtered separation, EOS-prefix integrity, corrupt commits rejected")


if __name__ == "__main__":
    main()
