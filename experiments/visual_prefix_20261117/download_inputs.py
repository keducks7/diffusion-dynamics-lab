"""Download pinned public inputs while harness packages are installed."""
import json
from pathlib import Path
from huggingface_hub import snapshot_download, hf_hub_download

W = Path("/root/likeda/visual_prefix_20261117")
receipts = {}
for task, repo, revision in (
    ("llavabench", "liuhaotian/llava-bench-in-the-wild", "9773b6fd2be88d4ced480dcd9bfd4ce76e47f79b"),
    ("scienceqa", "lmms-lab/ScienceQA", "69dd4d6b67373d38f96a5badd5d24d0eb5bcdc50")):
    errors = []
    for endpoint in ("https://huggingface.co", "https://hf-mirror.com"):
        try:
            if task == "llavabench":
                path = snapshot_download(repo, repo_type="dataset", revision=revision, endpoint=endpoint,
                    max_workers=2, allow_patterns=["questions.jsonl", "answers_gpt4.jsonl", "context.jsonl", "images/*"])
            else:
                path = hf_hub_download(repo, repo_type="dataset", revision=revision, endpoint=endpoint,
                    filename="ScienceQA-FULL/test-00000-of-00001.parquet")
            receipts[task] = dict(repo=repo, revision=revision, path=str(path), endpoint=endpoint)
            (W/"downloads.json").write_text(json.dumps(receipts, indent=2))
            print("PINNED_DOWNLOAD_COMPLETE", task, flush=True)
            break
        except Exception as exc:
            errors.append(dict(endpoint=endpoint, error=repr(exc)))
            (W/f"{task}_download_attempts.json").write_text(json.dumps(errors, indent=2))
    else:
        raise RuntimeError(f"Bounded input download failed: {task}")
