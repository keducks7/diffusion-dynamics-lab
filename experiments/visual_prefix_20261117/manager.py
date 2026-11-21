"""Sequential single-GPU queue, only22372 GPU2; existing attempts preserved."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

R = Path("/root/likeda")
W = R/"visual_prefix_20261117"


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def main():
    singleton = (W/"manager.lock").open("a")
    fcntl.flock(singleton, fcntl.LOCK_EX | fcntl.LOCK_NB)
    protocol = json.loads((W/"protocol.json").read_text())
    tasks = [(task, c["name"]) for task in ("llavabench", "scienceqa") for c in protocol["conditions"]]
    state = dict(pid=os.getpid(), gpu=2, running=None, finished=[], fatal=None, stage="waiting_cpu_inputs")
    save(W/"queue.json", [dict(task=t, condition=c) for t,c in tasks])
    if (W/"state.json").exists():
        previous = json.loads((W/"state.json").read_text())
        if previous.get("fatal"):
            raise RuntimeError("Preserve prior fatal; no automatic restart")
    while not (W/"environment_installed.json").exists() or not (W/"cpu_framework_check.json").exists():
        state.update(time=time.time(), stage="waiting_environment_and_fixed_inputs")
        save(W/"state.json", state)
        time.sleep(10)
    ready = json.loads((W/"cpu_framework_check.json").read_text())
    assert ready["passed"] and ready["GPU_calls"] == 0 and ready["API_calls"] == 0
    for task, condition in tasks:
        while not (W/"data"/task/"manifest.json").exists():
            state.update(time=time.time(), stage="waiting_fixed_inputs", waiting_task=task)
            save(W/"state.json", state)
            time.sleep(10)
        out = W/"results"/task/condition
        complete = out/"generation_complete.json"
        if out.exists():
            raise FileExistsError(f"Existing attempt requires inspection: {out}")
        cmd = [sys.executable, str(W/"launch.py"), "--gpu", "2", "--task", task,
            "--condition", condition, "--train-root", str(R/"reproduce512_20261111/train"),
            "--model", str(R/"runtime_20261108/lladav_runview/paper_model"),
            "--dataset", str(W/"data"/task), "--out", str(out)]
        while True:
            state.update(time=time.time(), stage="resource_admission_or_generating",
                         running=dict(task=task, condition=condition))
            logdir = W/"controller_logs"
            logdir.mkdir(exist_ok=True)
            with (logdir/f"{task}_{condition}.log").open("a") as log:
                child = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
                state["running"]["launcher_pid"] = child.pid
                save(W/"state.json", state)
                rc = child.wait()
            if rc:
                state.update(stage="blocked_preserved_failure", fatal=dict(task=task, condition=condition, rc=rc), running=None)
                save(W/"state.json", state)
                return
            if complete.exists():
                marker = json.loads(complete.read_text())
                assert marker["n"] == protocol["tasks"][task]["expected_samples"]
                assert marker["task"] == task and marker["evaluation_pending"]
                state["finished"].append(dict(task=task, condition=condition, n=marker["n"]))
                state["running"] = None
                save(W/"state.json", state)
                break
            # No model was started because stable admission did not occur.
            assert not out.exists()
            state.update(stage="waiting_stable_gpu2_memory", running=None)
            save(W/"state.json", state)
            time.sleep(10)
        subprocess.run([sys.executable, str(W/"analyze.py"), "--root", str(W/"results"/task),
                        "--dataset", str(W/"data"/task)], check=True)
    state.update(time=time.time(), stage="generation_and_repetition_complete", running=None)
    save(W/"state.json", state)
    save(W/"analysis_required.json", dict(conditions=8, responses=2240, correctness_deferred=True))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        import traceback
        save(W/"controller_error.json", dict(error=repr(exc), traceback=traceback.format_exc()))
        raise
