"""Watch all A800 cards until a free-memory candidate is stable, then run."""
import fcntl
import argparse
import os
from pathlib import Path
import subprocess
import time

ROOT=Path(os.environ.get("VEGR_ROOT", Path.cwd())).resolve()
DIR=ROOT/"EXP36"
FLOOR=31_000
WINDOW=60


def memory():
    raw=subprocess.check_output(["nvidia-smi","--query-gpu=uuid,memory.free",
        "--format=csv,noheader,nounits"],text=True,timeout=10)
    return {a.strip():int(b.strip()) for a,b in (line.split(",") for line in raw.splitlines())}


def unlocked(uuid):
    with (ROOT/"gpu_locks"/f"{uuid}.lock").open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            fcntl.flock(lock,fcntl.LOCK_UN)
            return True
        except BlockingIOError:
            return False


def watch():
    stable={}
    while True:
        try:
            space=memory()
        except (OSError,ValueError,subprocess.SubprocessError):
            stable.clear()
        else:
            now=time.monotonic()
            good={g:m for g,m in space.items() if m>=FLOOR and unlocked(g)}
            stable={g:stable.get(g,now) for g in good}
            eligible=[g for g,since in stable.items() if now-since>=WINDOW]
            if eligible:
                chosen=max(eligible,key=lambda g:good[g])
                return chosen,good[chosen]
        time.sleep(5)


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--smoke-only",action="store_true")
    a=cli.parse_args()
    (ROOT/"gpu_locks").mkdir(exist_ok=True)
    folder="compat" if a.smoke_only else "run"
    out=DIR/folder
    marker="smoke_passed.json" if a.smoke_only else "finished.json"
    while not (out/marker).exists():
        gpu,free=watch()
        receipt=out/"admission.resource_abort.json"
        old=receipt.read_bytes() if receipt.exists() else None
        print(f"Stable resource candidate {gpu} {free} MiB",flush=True)
        env=os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"]=gpu
        command=["bash","EXP36/run_a800.sh","--out",f"EXP36/{folder}"]
        if a.smoke_only:
            command.append("--smoke-only")
        run_log=DIR/f"{folder}.log"
        with run_log.open("a") as log:
            code=subprocess.run(command,cwd=ROOT,
                                env=env,stdout=log,stderr=subprocess.STDOUT).returncode
        if code==0:
            continue
        current=receipt.read_bytes() if receipt.exists() else None
        if current is not None and current!=old and not (DIR/"resource-retry.json").exists():
            (DIR/"resource-retry.json").write_bytes(current)
            print("Resuming remaining cases after the resource guard.",flush=True)
            continue
        body=run_log.read_text(errors="replace")[-4000:]
        if "GPU admission wait expired" in body or ("BlockingIOError" in body and "flock" in body):
            print("No admitted worker. Rechecking all cards.",flush=True)
            continue
        print(f"WORKER_STOPPED ({code}); retained log and outputs.",flush=True)
        return code
    print("SMOKE_COMPAT_VERIFIED" if a.smoke_only else "EXP36_FINISHED",flush=True)
    return 0

if __name__=="__main__":
    raise SystemExit(main())
