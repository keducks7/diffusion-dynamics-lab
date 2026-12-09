"""Admit one PR4 worker with the existing project memory protections."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from contextlib import ExitStack

ROOT=Path(__file__).resolve().parent
GPU=0
MIN_FREE=32000
STABILITY=60
STOP_FREE=4096


def gpu():
    vals=subprocess.check_output(["nvidia-smi","-i",str(GPU),"--query-gpu=uuid,memory.free","--format=csv,noheader,nounits"],text=True,timeout=10)
    uuid,free=(x.strip() for x in vals.strip().split(","))
    compute=subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,pid,process_name,used_memory","--format=csv,noheader,nounits"],text=True,timeout=10)
    rows=[[x.strip() for x in ln.split(",")] for ln in compute.splitlines() if ln]
    return dict(gpu=GPU,uuid=uuid,free_mib=int(free),epoch=time.time(),compute=rows,card_compute=[r for r in rows if r[0]==uuid])


def save(name,data):
    target=ROOT/(name+".json")
    tmp=target.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n")
    tmp.replace(target)


def main():
    phase=sys.argv[1]
    assert phase in ("probe","revise")
    with ExitStack() as stack:
        locks=ROOT.parent/"gpu_locks"
        locks.mkdir(exist_ok=True)
        names=[ROOT/(phase+".lock"),locks/f"gpu{GPU}.lock"]
        shared=Path("/root/likeda/runtime_20261108/p4")
        if shared.is_dir():
            names.append(shared/f"gpu{GPU}.lock")
        descriptors=[]
        for p in names:
            f=stack.enter_context(p.open("a"))
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            descriptors.append(f.fileno())
        stable=None
        t0=time.monotonic()
        while time.monotonic()-t0<900:
            card=gpu()
            if not card["card_compute"] and card["free_mib"]>=MIN_FREE:
                stable=stable or time.monotonic()
                if time.monotonic()-stable>=STABILITY:
                    break
            else:
                stable=None
            save(phase+"_dispatch",dict(status="WAITING_FOR_ELIGIBLE_GPU",manager_pid=os.getpid(),card=card))
            time.sleep(5)
        else:
            save(phase+"_dispatch",dict(status="WAIT_WINDOW_EXPIRED",manager_pid=os.getpid(),card=card))
            return
        save(phase+"_admission",dict(card=card,minimum_mib=MIN_FREE,stable_seconds=STABILITY,allocator_cap=None))
        cmd=[str(ROOT.parent/"profile/python_lladav.sh"),"-u",str(ROOT/(phase+".py"))]
        with (ROOT/(phase+"_worker.log")).open("x") as log:
            p=subprocess.Popen(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=card["uuid"]),stdout=log,stderr=subprocess.STDOUT,
                               pass_fds=tuple(descriptors))
            save(phase+"_dispatch",dict(status="RUNNING",manager_pid=os.getpid(),pid=p.pid,card=card))
            aborted=False
            misses=0
            while p.poll() is None:
                time.sleep(5)
                try:
                    current=gpu()
                    misses=0
                except (ValueError,subprocess.SubprocessError):
                    misses+=1
                    if misses<3:
                        continue
                    current=dict(free_mib=0)
                if current["free_mib"]<STOP_FREE and p.poll() is None:
                    aborted=True
                    save(phase+"_guard",current)
                    p.terminate()
                    try:
                        p.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        p.kill()
                    break
            rc=p.wait()
            save(phase+"_dispatch",dict(status="COMPLETE" if rc==0 else "FAILED",returncode=rc,
                 manager_pid=os.getpid(),pid=p.pid,resource_aborted=aborted,card=card))
            raise SystemExit(rc)


if __name__=="__main__":
    main()
