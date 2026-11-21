"""CPU-only readiness check; never loads model weights or touches CUDA."""
import argparse
import importlib.util
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    args = ap.parse_args()
    missing = [name for name in ("lmms_eval", "datasets", "pandas", "openai", "torch", "PIL")
               if importlib.util.find_spec(name) is None]
    path = Path(args.dataset)
    result = dict(missing_packages=missing, dataset_manifest_exists=(path/"manifest.json").exists(),
                  gpu_model_calls=0, ready=False)
    if not missing:
        try:
            from lmms_eval import evaluator
            from lmms_eval.tasks import TaskManager
            from lmms_eval.tasks.mathvista import utils
            from framework_model import MathVistaPrefixModel
            assert not MathVistaPrefixModel.__abstractmethods__
            result["framework_imports"] = True
        except Exception as exc:
            result["framework_imports"] = False
            result["framework_error"] = repr(exc)
    result["ready"] = bool(not missing and result.get("framework_imports") and result["dataset_manifest_exists"])
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
