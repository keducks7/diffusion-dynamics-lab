"""Schedule four full-suffix conditions without splitting a condition across GPUs."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT=Path('/root/likeda')
BASE=ROOT/'visual_prefix_20261117'
WORK=ROOT/'visual_suffix_20261119'
TASKS=[('llavabench','block32_nocache'),('llavabench','block32_prefix'),
       ('scienceqa','block32_nocache'),('scienceqa','block32_prefix')]


def save(path,data):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,indent=2))
    temp.replace(path)


def cards():
    text=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free',
                                  '--format=csv,noheader,nounits'],text=True)
    return {int(a):dict(uuid=b.strip(),free_MiB=int(c)) for a,b,c in
            (line.split(',') for line in text.splitlines())}


def main():
    lock=(WORK/'manager.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state=dict(pid=os.getpid(),running=[],fatal=None,finished=[])
    running={}
    while True:
        gpu=cards()
        for key,record in list(running.items()):
            rc=record['process'].poll()
            if rc is None:
                continue
            record['log'].close()
            out=WORK/'results'/key[0]/key[1]
            if rc==75 and not out.exists():
                pass
            elif rc!=0 or not (out/'generation_complete.json').exists():
                state['fatal']=dict(task=key[0],condition=key[1],returncode=rc,
                                     reason='preserve_failed_or_partial_attempt')
            del running[key]
        complete=set()
        for key in TASKS:
            out=WORK/'results'/key[0]/key[1]
            if (out/'generation_complete.json').is_file():
                marker=json.loads((out/'generation_complete.json').read_text())
                assert marker['task']==key[0] and marker['n']==(60 if key[0]=='llavabench' else 500)
                complete.add(key)
            elif out.exists() and key not in running and state['fatal'] is None:
                state['fatal']=dict(task=key[0],condition=key[1],reason='unowned_partial_preserved')
        if state['fatal'] is None:
            pending=[k for k in TASKS if k not in running and k not in complete]
            busy={r['gpu'] for r in running.values()}
            for i in [0,1,3,2]:
                if not pending:break
                if i in busy or gpu[i]['free_MiB']<32000:continue
                guard=(ROOT/'runtime_20261108/p4'/f'gpu{i}.lock').open('a')
                try:
                    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    guard.close()
                    continue
                fcntl.flock(guard,fcntl.LOCK_UN)
                guard.close()
                task,condition=pending.pop(0)
                out=WORK/'results'/task/condition
                assert not out.exists()
                log_path=WORK/'logs'/f'{task}_{condition}.log'
                log=log_path.open('a')
                argv=[sys.executable,'-u',str(WORK/'launch.py'),'--gpu',str(i),
                      '--task',task,'--condition',condition,
                      '--train-root',str(ROOT/'reproduce512_20261111/train'),
                      '--model',str(ROOT/'runtime_20261108/lladav_runview/paper_model'),
                      '--dataset',str(BASE/'data'/task),'--out',str(out)]
                child=subprocess.Popen(argv,stdout=log,stderr=subprocess.STDOUT)
                running[(task,condition)]=dict(process=child,log=log,gpu=i)
        state.update(time=time.time(),cards=gpu,finished=[list(x) for x in sorted(complete)],
            running=[dict(task=k[0],condition=k[1],gpu=v['gpu'],launcher_pid=v['process'].pid)
                     for k,v in running.items()])
        state['stage']='blocked_preserved_failure' if state['fatal'] else 'complete' if len(complete)==len(TASKS) else 'running_or_waiting'
        save(WORK/'state.json',state)
        if (state['fatal'] and not running) or state['stage']=='complete':
            return
        time.sleep(5)


if __name__=='__main__':
    try:
        main()
    except BaseException as exc:
        save(WORK/'controller_error.json',dict(error=repr(exc),traceback=traceback.format_exc()))
        raise
