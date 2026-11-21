"""Launch one independent full condition through lmms-eval, batch=1."""
import argparse
import hashlib
import json
import os
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace
from conditions import resolve_condition


def main():
    here = Path(__file__).resolve().parent
    protocol = json.loads((here/"protocol.json").read_text())
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=list(protocol["tasks"]), required=True)
    ap.add_argument("--condition", choices=[x["name"] for x in protocol["conditions"]], required=True)
    ap.add_argument("--train-root", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", required=True, help="Frozen directory from prepare_dataset.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--visibility", choices=["prefix_current", "full_suffix"], default="prefix_current")
    ap.add_argument("--refresh-interval", type=int, default=32)
    args = ap.parse_args()
    dataset = Path(args.dataset)
    manifest = json.loads((dataset/"manifest.json").read_text())
    assert manifest["task"] == args.task
    assert manifest["n"] == len(set(manifest["ids"])) == protocol["tasks"][args.task]["expected_samples"]
    assert hashlib.sha256((dataset/"docs.jsonl").read_bytes()).hexdigest() == manifest["docs_sha256"]
    docs = [json.loads(l) for l in (dataset/"docs.jsonl").read_text().splitlines()]
    assert [r["pid"] for r in docs] == manifest["ids"]
    for doc in docs:
        assert hashlib.sha256(Path(doc["image_path"]).read_bytes()).hexdigest() == doc["image_sha256"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, args.train_root)
    os.environ["VISUAL_PREFIX_OUT"] = str(out.resolve())
    os.environ["COTA_BACKEND"] = "none"
    condition = resolve_condition(protocol, args.task, args.condition)
    import yaml
    # lmms-eval imports !function modules beside the YAML task definition.
    import shutil
    taskdir = out/"task"
    taskdir.mkdir()
    shutil.copy2(here/"task_utils.py", taskdir/"prefix_task_utils.py")
    config = dict(task="visual_prefix_frozen", dataset_path="json",
        dataset_kwargs=dict(data_files={"frozen": str((dataset/"docs.jsonl").resolve())}),
        test_split="frozen", output_type="generate_until", doc_to_target="answer",
        generation_kwargs=dict(max_new_tokens=condition["length"], temperature=0, do_sample=False),
        metric_list=[dict(metric="generation_records", aggregation="FUNCTION_AGGREGATE", higher_is_better=True)])
    text = yaml.safe_dump(config, sort_keys=False).replace("FUNCTION_AGGREGATE", "!function prefix_task_utils.aggregate")
    text += "doc_to_visual: !function prefix_task_utils.doc_to_visual\ndoc_to_text: !function prefix_task_utils.doc_to_text\nprocess_results: !function prefix_task_utils.process_results\n"
    (taskdir/"visual_prefix.yaml").write_text(text)
    metadata = dict(protocol=protocol, condition=condition, dataset_manifest=manifest,
                    visibility=args.visibility, refresh_interval=args.refresh_interval,
                    files_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in here.glob("*.py")},
                    model_path=args.model, cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                    no_allocator_cap=True, extra_gpu_validation=0)
    (out/"execution.json").write_text(json.dumps(metadata, indent=2))
    try:
        from lmms_eval import evaluator
        from lmms_eval.tasks import TaskManager
        from framework_model import VisualPrefixModel
        model = VisualPrefixModel(args.model, out/"samples", condition,
                                     args.visibility, args.refresh_interval)
        results = evaluator.simple_evaluate(model=model, tasks=["visual_prefix_frozen"],
            task_manager=TaskManager(include_path=str(taskdir)), batch_size=1,
            num_fewshot=0, log_samples=True, bootstrap_iters=0, random_seed=0, numpy_random_seed=0, torch_random_seed=0,
            cli_args=SimpleNamespace(process_with_media=False))
        if results is None:
            raise RuntimeError("lmms-eval returned no result")
        (out/"framework_results.json").write_text(json.dumps(results, default=str, ensure_ascii=False))
        from analyze import analyze_condition
        analysis = analyze_condition(out, dataset)
        assert analysis["n"] == manifest["n"]
        (out/"generation_complete.json").write_text(json.dumps(dict(n=manifest["n"], evaluation_pending=True, task=args.task), indent=2))
    except BaseException:
        (out/"failed.json").write_text(json.dumps(dict(traceback=traceback.format_exc(), no_auto_retry=True), indent=2))
        raise


if __name__ == "__main__":
    main()
