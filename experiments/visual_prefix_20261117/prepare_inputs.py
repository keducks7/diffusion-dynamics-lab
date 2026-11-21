"""Bounded CPU downloads and freezing; successful marker releases GPU queue."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

W = Path("/root/likeda/visual_prefix_20261117")
LLAVA_REV = "9773b6fd2be88d4ced480dcd9bfd4ce76e47f79b"
SCIENCE_REV = "69dd4d6b67373d38f96a5badd5d24d0eb5bcdc50"


def main():
    from huggingface_hub import snapshot_download, hf_hub_download
    from lmms_eval import evaluator
    from lmms_eval.tasks import TaskManager
    from lmms_eval.tasks.scienceqa import utils
    from framework_model import VisualPrefixModel
    assert not VisualPrefixModel.__abstractmethods__
    data = W/"data"
    data.mkdir(exist_ok=True)
    tasks = [("llavabench", LLAVA_REV), ("scienceqa", SCIENCE_REV)]
    for task, revision in tasks:
        out = data/task
        if (out/"manifest.json").exists():
            manifest = json.loads((out/"manifest.json").read_text())
            assert manifest["revision"] == revision
            continue
        assert not out.exists(), "Preserve incomplete freeze and inspect before a new attempt"
        import time
        while True:
            receipts = json.loads((W/"downloads.json").read_text()) if (W/"downloads.json").exists() else {}
            if task in receipts:
                receipt = receipts[task]
                assert receipt["revision"] == revision
                extra = ["--source-root" if task == "llavabench" else "--parquet", receipt["path"]]
                break
            start = json.loads((W/"download_v2_start.json").read_text())
            proc = Path(f"/proc/{start['pid']}/cmdline")
            if not proc.exists() or "download_inputs.py" not in proc.read_bytes().decode(errors="replace"):
                raise RuntimeError(f"Pinned input downloader stopped before completing {task}")
            time.sleep(5)
        subprocess.run([sys.executable, str(W/"prepare_dataset.py"), "--task", task,
                        "--revision", revision, "--out", str(out), *extra], check=True)
    manifests = {}
    for task, revision in tasks:
        p = data/task
        manifest = json.loads((p/"manifest.json").read_text())
        assert hashlib.sha256((p/"docs.jsonl").read_bytes()).hexdigest() == manifest["docs_sha256"]
        docs = [json.loads(line) for line in (p/"docs.jsonl").read_text().splitlines()]
        assert [d["pid"] for d in docs] == manifest["ids"]
        for doc in docs:
            assert hashlib.sha256(Path(doc["image_path"]).read_bytes()).hexdigest() == doc["image_sha256"]
        manifests[task] = manifest
    (W/"prepared.json").write_text(json.dumps(dict(framework_imports=True, data_verified=True,
        GPU_model_calls=0, tasks=manifests), indent=2))
    print("ALL_CPU_INPUTS_PREPARED", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        (W/"preparation_error.json").write_text(json.dumps(dict(error=repr(exc), traceback=traceback.format_exc()), indent=2))
        raise
