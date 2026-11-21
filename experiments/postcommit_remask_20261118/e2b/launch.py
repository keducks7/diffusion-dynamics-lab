"""Run E2-B on a dedicated idle GPU and stop our child on new contention."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from prepare import write

HERE = Path(__file__).resolve().parent
ROOT = Path('/root/likeda')
LOCKS = ROOT/'runtime_20261108/p4'
GPU = 2


def gpu_state():
    gpu = subprocess.check_output(['nvidia-smi','-i',str(GPU),
        '--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True).strip()
    uuid,free=(v.strip() for v in gpu.split(','))
    apps=subprocess.check_output(['nvidia-smi','-i',str(GPU),
        '--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True)
    procs={int(line.split(',')[0]):line for line in apps.splitlines() if line}
    return uuid,int(free),procs


def main():
    s=HERE/'launcher_state.json'
    gatelog=HERE/'gate0.log'
    info=dict(launcher_pid=os.getpid(),gpu=GPU,host=__import__('socket').gethostname(),stage='checking_pinned_weights')
    write(s,info)
    with (HERE/'weight_spec.json').open('rb') as inp, gatelog.open('xb') as log:
        result=subprocess.run(['/usr/bin/python3','-E',str(HERE/'verify_weights.py')],stdin=inp,stdout=log,stderr=subprocess.STDOUT)
    if result.returncode:
        write(s,dict(info,stage='failed_gate0_cpu',returncode=result.returncode))
        return
    (HERE/'weight_verification.json').write_bytes(gatelog.read_bytes())
    held=[]
    for fname in (f'gpu{GPU}.lock','e2b_sentence_position.lock'):
        lock=(LOCKS/fname).open('a')
        held.append(lock)
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            write(s,dict(info,stage='blocked_project_gpu_lock',lock=fname))
            return
    stable=time.monotonic()
    info.update(stage='checking_stable_unused_gpu')
    write(s,info)
    while True:
        uuid,free,apps=gpu_state()
        if apps or free<32000:
            write(s,dict(info,stage='blocked_gpu_unavailable',free_MiB=free,compute=apps))
            return
        if time.monotonic()-stable>=60:
            break
        time.sleep(2)
    log_path=HERE/'worker.log'
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid)
    for name in ('HF_HOME','HF_DATASETS_CACHE','HUGGINGFACE_HUB_CACHE','TMPDIR','PYTHONPYCACHEPREFIX','XDG_CACHE_HOME'):
        p=HERE/'cache'/name.lower()
        p.mkdir(parents=True,exist_ok=True)
        env[name]=str(p)
    argv=[sys.executable,'-u',str(HERE/'worker.py')]
    with log_path.open('xb') as log:
        child=subprocess.Popen(argv,env=env,stdout=log,stderr=subprocess.STDOUT,
                              pass_fds=tuple(f.fileno() for f in held))
        info.update(stage='running',child_pid=child.pid,uuid=uuid,free_MiB=free,
                    stable_seconds=time.monotonic()-stable,allocator_cap=None)
        write(s,info)
        stop=None
        while child.poll() is None:
            try:
                _,free,apps=gpu_state()
                foreign=set(apps)-{child.pid}
                if foreign or free<4096:
                    stop=dict(foreign_compute={p:apps[p] for p in foreign},free_MiB=free)
                    child.terminate()
                    break
            except (OSError,subprocess.SubprocessError,ValueError) as exc:
                stop=dict(resource_monitor_error=repr(exc))
                child.terminate()
                break
            time.sleep(3)
        try:
            rc=child.wait(timeout=30)
        except subprocess.TimeoutExpired:
            child.kill()
            rc=child.wait()
    complete=(HERE/'run/complete.json').is_file()
    write(s,dict(info,stage='complete' if rc==0 and complete else 'failed_preserved',
                 returncode=rc,stop=stop,complete_marker_present=complete))


if __name__=='__main__':
    main()
