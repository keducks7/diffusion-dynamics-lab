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
        manifest = dict(ids=["1", "2"], n=2)
        (dataset/"manifest.json").write_text(json.dumps(manifest))
        (dataset/"docs.jsonl").write_text(json.dumps(dict(pid="1", image_sha256="image"))+"\n")
        condition = dict(name="block32_prefix", cache=True, block=32, length=256, steps=256)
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
        saved = json.loads((out/"responses.jsonl").read_text())
        assert saved["ids"] == tokens and saved["evaluation_status"] == "pending"
        row["trace"][1]["position"] = 0
        write()
        try:
            analyze_condition(out, dataset)
        except AssertionError:
            pass
        else:
            raise AssertionError("Duplicate commits must be rejected")
        # LLaVA-Bench can now legitimately exceed256 Forward. Its old limit
        # must not reject a valid512-token condition or truncate the JSONL.
        condition.update(length=512, steps=512)
        (out/"execution.json").write_text(json.dumps(execution))
        generated = [11]*300+[126348]
        trace = []
        for i, token in enumerate(generated):
            start, end = (i//32)*32, (i//32+1)*32
            refresh = i % 32 == 0
            trace.append(dict(forward=i+1, block=i//32, block_start=start, block_end=end,
                visible_end=end, prefix_refresh=refresh, q_length=3+end if refresh else 32,
                kv_length=3+end, query_offset=0 if refresh else 3+start, position=i, token=token))
        row.update(condition=condition, ids=generated[:-1], full_ids=generated+[126336]*211,
                   trace=trace, nfe=301, eos_position=300)
        write()
        result = analyze_condition(out, dataset)
        assert result["length"] == 512 and result["actual_nfe"] == 301
        saved = json.loads((out/"responses.jsonl").read_text())
        assert len(saved["full_ids"]) == 512 and len(saved["ids"]) == 300
        from conditions import resolve_condition
        protocol = json.loads(Path(__file__).with_name("protocol.json").read_text())
        for task, length in (("scienceqa", 256), ("llavabench", 512)):
            for name in ("full_nocache", "full_prefix", "block32_nocache", "block32_prefix"):
                resolved = resolve_condition(protocol, task, name)
                assert resolved["length"] == resolved["steps"] == length
                assert resolved["block"] == (length if name.startswith("full_") else 32)
    print("Offline checks passed: raw/filtered separation, EOS-prefix integrity, corrupt commits rejected")


if __name__ == "__main__":
    main()
