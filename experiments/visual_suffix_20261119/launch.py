"""One project task per GPU, stable memory admission and inherited GPU lock."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def memory():
    text = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,memory.free",
                                    "--format=csv,noheader,nounits"], text=True)
    return {int(i): (uuid.strip(), int(free)) for i, uuid, free in (r.split(",") for r in text.splitlines())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--root", default="/root/likeda")
    ap.add_argument("--task", choices=["scienceqa", "llavabench"], required=True)
    ap.add_argument("--condition", required=True)
    ap.add_argument("--train-root", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root, out = Path(args.root), Path(args.out)
    for path in (out, Path(args.dataset), Path(args.model), Path(args.train_root)):
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError("All work must stay under the authorized server root")
    if out.exists():
        raise FileExistsError("Preserve prior attempts; no automatic retry")
    locks = root/"runtime_20261108/p4"
    locks.mkdir(parents=True, exist_ok=True)
    lock = (locks/f"gpu{args.gpu}.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    condition_lock = (locks/f"visual_prefix_{args.task}_{args.condition}.lock").open("a")
    fcntl.flock(condition_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    admission_dir = out.parent/"admissions"
    admission_dir.mkdir(parents=True, exist_ok=True)
    receipt = admission_dir/f"{args.condition}.json"
    if receipt.exists():
        raise FileExistsError("Prior claim exists; inspect it before any new attempt")
    samples = []
    stable = None
    deadline = time.monotonic()+180
    while time.monotonic() < deadline:
        uuid, free = memory()[args.gpu]
        now = time.monotonic()
        samples.append(dict(time=time.time(), free_MiB=free))
        stable = (stable if stable is not None else now) if free >= 32000 else None
        if stable is not None and now-stable >= 60:
            break
        time.sleep(2)
    else:
        print("No stable memory admission; no model or GPU task started")
        raise SystemExit(75)
    compute = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,process_name,gpu_uuid,used_memory",
                                       "--format=csv,noheader"], text=True)
    data = dict(gpu=args.gpu, uuid=uuid, samples=samples, compute_apps=compute,
                stable_seconds=time.monotonic()-stable, allocator_cap=None, shared_admission=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, TOKENIZERS_PARALLELISM="false")
    for name in ("HF_HOME", "HF_DATASETS_CACHE", "HUGGINGFACE_HUB_CACHE", "TMPDIR", "PYTHONPYCACHEPREFIX"):
        value = root/"visual_suffix_20261119/cache"/name.lower()
        value.mkdir(parents=True, exist_ok=True)
        env[name] = str(value)
    cmd = [sys.executable, str(root/"visual_prefix_20261117"/"run.py"), "--task", args.task, "--condition", args.condition,
           "--train-root", args.train_root, "--model", args.model, "--dataset", args.dataset, "--out", args.out, "--visibility", "full_suffix"]
    with (admission_dir/f"{args.condition}.log").open("x") as log:
        child = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                 pass_fds=(lock.fileno(), condition_lock.fileno()))
        data.update(pid=child.pid, command=cmd)
        receipt.write_text(json.dumps(data, indent=2))
        resource_abort = False
        while child.poll() is None:
            if memory()[args.gpu][1] < 4096:
                resource_abort = True
                child.terminate()
                break
            time.sleep(3)
        try:
            rc = child.wait(timeout=30)
        except subprocess.TimeoutExpired:
            child.kill()
            rc = child.wait()
        data.update(rc=rc, resource_abort="free_below4096" if resource_abort else None)
        receipt.write_text(json.dumps(data, indent=2))
        if resource_abort or rc:
            raise SystemExit(f"Preserved attempt, no automatic retry: {receipt}")


if __name__ == "__main__":
    main()
