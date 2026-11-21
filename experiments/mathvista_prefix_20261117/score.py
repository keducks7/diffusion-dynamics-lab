"""Use the pinned official MathVista extractor/normalizer on saved responses."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--extraction-model", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    if (out/"official_accuracy.json").exists():
        raise FileExistsError("Keep prior official scores; do not overwrite")
    from analyze import analyze_condition
    integrity = analyze_condition(out, args.dataset)
    assert integrity["complete"], "Score a full condition, not a selected subset"
    from lmms_eval.tasks.mathvista import utils as official
    manifest = json.loads((Path(args.dataset)/"manifest.json").read_text())
    official_dir = Path(official.__file__).parent
    for name, expected in manifest["official_source_sha256"].items():
        assert hashlib.sha256((official_dir/name).read_bytes()).hexdigest() == expected
    # The official normalizer receives choices/type/precision, not a custom regex.
    # lmms-eval v0.3.3 configures its client from environment at import;
    # its constructor accepts quick_extract, not api_key/gpt_model.
    evaluator = official.MathVistaEvaluator()
    evaluator.gpt_model = args.extraction_model
    original_chat = evaluator.get_chat_response
    calls = []
    extraction_failures = []
    def checked_chat(*a, **kw):
        if not os.environ.get("OPENAI_API_KEY"):
            extraction_failures.append("missing_api_credential")
            raise RuntimeError("Official extraction needs an API credential; scoring remains pending")
        try:
            response = original_chat(*a, **kw)
        except Exception as exc:
            extraction_failures.append(repr(exc))
            raise
        if not isinstance(response, str) or not response.strip():
            extraction_failures.append("empty_service_response")
            raise RuntimeError("Official extraction service failed; do not count as an incorrect answer")
        calls.append(1)
        return response
    evaluator.get_chat_response = checked_chat
    progress = out/"official_score_progress.jsonl"
    rows = {}
    if progress.exists():
        for line in progress.read_text().splitlines():
            r = json.loads(line)
            assert r["pid"] not in rows
            assert r["sample_sha256"] == integrity["sources"][r["pid"]]
            assert r["extraction_model"] == args.extraction_model
            rows[r["pid"]] = r
    try:
        for pid in manifest["ids"]:
            if pid in rows:
                continue
            with gzip.open(out/"samples"/f"{pid}.json.gz", "rt") as stream:
                sample = json.load(stream)
            problem = sample["problem"]
            extraction = evaluator.extract_answer(sample["scoring_text"], problem, official.config["metadata"]["quick_extract"])
            # Upstream extract_answer catches Exception and returns an empty
            # string. Preserve service failures separately from wrong answers.
            if extraction_failures:
                raise RuntimeError("Official extraction unavailable: "+extraction_failures[-1])
            prediction = evaluator.normalize_extracted_answer(extraction, problem["choices"],
                problem["question_type"], problem["answer_type"], problem["precision"])
            correct = bool(evaluator.safe_equal(prediction, problem["answer"]))
            row = dict(pid=pid, extraction=extraction, prediction=prediction, correct=correct,
                       sample_sha256=integrity["sources"][pid], extraction_model=args.extraction_model)
            with progress.open("a") as stream:
                stream.write(json.dumps(row, ensure_ascii=False)+"\n")
                stream.flush()
            rows[pid] = row
    except BaseException as exc:
        (out/"accuracy_pending.json").write_text(json.dumps(dict(completed=len(rows), error=repr(exc)), indent=2))
        raise
    assert set(rows) == set(manifest["ids"])
    result = dict(n=1000, complete=True, correct=sum(r["correct"] for r in rows.values()),
        accuracy_pct=100*sum(r["correct"] for r in rows.values())/1000, rows=rows,
        sample_sha256=integrity["sources"], extraction_model=args.extraction_model,
        official_source_sha256=manifest["official_source_sha256"], new_api_calls=len(calls))
    (out/"official_accuracy.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
