"""Host-local assignment controller; global task ownership lives on the Mac."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

R = Path("/root/likeda")
W = R/"visual_prefix_20261117"


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def cards():
    value = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.free",
                                     "--format=csv,noheader,nounits"], text=True)
    return {int(i): int(free) for i, free in (line.split(",") for line in value.splitlines())}


def main():
    lock = (W/"multigpu_manager.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    protocol = json.loads((W/"protocol.json").read_text())
    valid = {(t, c["name"]) for t in protocol["tasks"] for c in protocol["conditions"]}
    state = dict(pid=os.getpid(), running=[], finished=[], fatal=None, assignment={}, cards={})
    running = {}
    while True:
        assignment = json.loads((W/"assignment.json").read_text())
        owned = [(r["task"], r["condition"]) for r in assignment["tasks"]]
        assert len(set(owned)) == len(owned) and set(owned) <= valid
        free = cards()
        assert set(assignment["gpus"]) <= set(free)
        for key, record in list(running.items()):
            rc = record["process"].poll()
            if rc is None:
                continue
            record["log"].close()
            out = W/"results"/key[0]/key[1]
            marker = out/"generation_complete.json"
            if rc or (out.exists() and not marker.exists()):
                state["fatal"] = dict(task=key[0], condition=key[1], rc=rc,
                                      reason="preserve_failed_or_partial_attempt")
            del running[key]
        complete = set()
        for key in owned:
            out = W/"results"/key[0]/key[1]
            marker = out/"generation_complete.json"
            if marker.exists():
                data = json.loads(marker.read_text())
                assert data["task"] == key[0] and data["n"] == protocol["tasks"][key[0]]["expected_samples"]
                complete.add(key)
            elif out.exists() and key not in running:
                state["fatal"] = dict(task=key[0], condition=key[1], reason="unowned_partial_preserved")
        # A hold can be issued by the hourly cross-host controller after any
        # other-host failure. It never interrupts already running conditions.
        held = (W/"cross_host_hold.json").exists()
        if not state["fatal"] and not held:
            busy = {r["gpu"] for r in running.values()}
            pending = [key for key in owned if key not in complete and key not in running]
            for gpu in assignment["gpus"]:
                if gpu in busy or free[gpu] < 32000 or not pending:
                    continue
                key = pending.pop(0)
                out = W/"results"/key[0]/key[1]
                assert not out.exists()
                cmd = [sys.executable, str(W/"launch.py"), "--gpu", str(gpu), "--task", key[0],
                    "--condition", key[1], "--train-root", str(R/"reproduce512_20261111/train"),
                    "--model", str(R/"runtime_20261108/lladav_runview/paper_model"),
                    "--dataset", str(W/"data"/key[0]), "--out", str(out)]
                logs = W/"multigpu_logs"
                logs.mkdir(exist_ok=True)
                log = (logs/f"{key[0]}_{key[1]}.log").open("a")
                process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
                running[key] = dict(process=process, log=log, gpu=gpu, command=cmd)
        state.update(time=time.time(), assignment=assignment, cards=free,
            running=[dict(task=k[0], condition=k[1], gpu=r["gpu"], launcher_pid=r["process"].pid)
                     for k, r in running.items()],
            finished=[dict(task=k[0], condition=k[1]) for k in sorted(complete)],
            stage="blocked_preserved_failure" if state["fatal"] else
                  "cross_host_hold" if held else "running_or_waiting_stable_memory")
        save(W/"multigpu_state.json", state)
        if state["fatal"] and not running:
            return
        # Remain CPU-alive after finishing owned tasks so a later assignment
        # transaction can move an unstarted condition here without restarting.
        time.sleep(5)


if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        save(W/"multigpu_controller_error.json", dict(error=repr(exc), traceback=traceback.format_exc()))
        raise
