"""Wait for stable free memory and run only the frozen E4-1/E4-2 panel."""
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

from audit_trajectory import write

HERE=Path(__file__).resolve().parent
ROOT=Path('/root/likeda')
LOCKS=ROOT/'runtime_20261108/p4'


def cards():
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free',
                                 '--format=csv,noheader,nounits'],text=True)
    compute=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory',
                                     '--format=csv,noheader,nounits'],text=True)
    apps={}
    for line in compute.splitlines():
        uuid,pid,used=(x.strip() for x in line.split(','))
        apps.setdefault(uuid,{})[pid]=used
    result={}
    for line in rows.splitlines():
        i,u,free=(x.strip() for x in line.split(','))
        result[int(i)]=dict(index=int(i),uuid=u,free_MiB=int(free),compute=apps.get(u,{}))
    return result


def main():
    with (HERE/'singleton.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        locked_main(lock)


def locked_main(lock):
    state=HERE/'launcher_state.json'
    receipt=dict(launcher_pid=os.getpid(),stage='checking_pinned_weights')
    write(state,receipt)
    with (HERE/'weight_spec.json').open('rb') as inp,(HERE/'gate0.log').open('xb') as log:
        proc=subprocess.run(['/usr/bin/python3','-E',str(HERE/'verify_weights.py')],
                            stdin=inp,stdout=log,stderr=subprocess.STDOUT)
    if proc.returncode:
        write(state,dict(receipt,stage='failed_gate0',returncode=proc.returncode))
        return
    (HERE/'weight_verification.json').write_bytes((HERE/'gate0.log').read_bytes())
    stable={}
    for_wait=True
    while for_wait:
        selected=None
        observed=cards()
        now=time.monotonic()
        for i,c in observed.items():
            if c['free_MiB']>=32000 and not c['compute']:
                stable.setdefault(i,now)
            else:
                stable.pop(i,None)
        ordered=sorted(observed,key=lambda i:(bool(observed[i]['compute']),-observed[i]['free_MiB'],i))
        for i in ordered:
            if i not in stable or now-stable[i]<60:
                continue
            gpu_lock=(LOCKS/f'gpu{i}.lock').open('a')
            try:
                fcntl.flock(gpu_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                gpu_lock.close()
                continue
            selected=observed[i]
            locked_device(lock,gpu_lock,selected,receipt,state,now-stable[i])
            gpu_lock.close()
            for_wait=False
            break
        if for_wait:
            write(state,dict(receipt,stage='waiting_stable_free_memory',cards=observed,time=time.time()))
            time.sleep(5)


def locked_device(singleton,lock,card,receipt,state,seconds):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=card['uuid'])
    with (HERE/'worker.log').open('xb') as log:
        child=subprocess.Popen([sys.executable,'-u',str(HERE/'worker.py')],env=env,
            stdout=log,stderr=subprocess.STDOUT,pass_fds=(singleton.fileno(),lock.fileno()))
        receipt.update(stage='running',card=card,child_pid=child.pid,stable_seconds=seconds,
                       allocator_cap=None)
        write(state,receipt)
        aborted=None
        while child.poll() is None:
            try:
                cur=cards()[card['index']]
                if cur['free_MiB']<4096:
                    aborted=cur
                    child.terminate()
                    break
            except (OSError,ValueError,KeyError,subprocess.SubprocessError) as exc:
                aborted=dict(monitor_error=repr(exc))
                child.terminate()
                break
            time.sleep(3)
        try:
            rc=child.wait(timeout=25)
        except subprocess.TimeoutExpired:
            child.kill()
            rc=child.wait()
    ok=rc==0 and (HERE/'run/complete.json').exists()
    write(state,dict(receipt,stage='complete' if ok else 'failed_preserved',returncode=rc,resource_abort=aborted))


if __name__=='__main__':
    main()
