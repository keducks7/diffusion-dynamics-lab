"""One-shot development acquisition queue on the existing authorized host."""
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT=Path.cwd()
W=ROOT/'EXP16'
phase=sys.argv[1]
if phase not in {'A','B','C'}:
    raise ValueError('Expected A, B or C')


def state(status, **data):
    path=W/f'{phase}_state.json'
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(dict(phase=phase,status=status,manager=os.getpid(),**data),indent=2)+'\n')
    temp.replace(path)


def cards():
    output=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free',
                                    '--format=csv,noheader,nounits'],text=True,timeout=15)
    return [(int(index),uuid,int(free)) for index,uuid,free in (line.split(', ') for line in output.splitlines())]


with (W/f'{phase}.manager.lock').open('a') as guard:
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    result=W/f'{phase}_attempt1'
    if result.exists():
        raise FileExistsError(result)
    if phase=='B' and not (W/'A_attempt1/complete.json').is_file():
        raise RuntimeError('B requires complete A and a frozen review')
    if phase=='B' and not (W/'b_conditions.json').is_file():
        raise RuntimeError('Missing frozen C evidence')
    if phase=='C':
        if not (W/'B_attempt1/complete.json').is_file():
            raise RuntimeError('C requires complete B')
        if not json.loads((W/'c_conditions.json').read_text())['cases']:
            state('NOT_RUN_NO_QUALIFIED_MODEL_REPLACEMENT')
            raise SystemExit
    eligible_since={}
    failures=0
    while True:
        try:
            observed=cards()
            failures=0
        except (OSError,ValueError,subprocess.SubprocessError) as exc:
            failures+=1
            eligible_since.clear()
            state('WAITING_RESOURCE_QUERY',failures=failures,error=str(exc))
            time.sleep(min(60,15*failures))
            continue
        now=time.monotonic()
        eligible_since={uuid:eligible_since.get(uuid,now) for _,uuid,free in observed if free>=32000}
        suitable=[entry for entry in observed if now-eligible_since.get(entry[1],now)>=60]
        if suitable:
            index,uuid,free=max(suitable,key=lambda x:(x[2],-x[0]))
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid)
            with (W/f'{phase}_attempt1.log').open('x') as f:
                cmd=[os.environ.get('VEGR_PYTHON',str(ROOT/'checkout/.envs/lladav/bin/python'))]
                if phase=='C':
                    cmd.extend([str(W/'bind.py'),'--out',str(result)])
                else:
                    cmd.extend([str(W/'run.py'),'--phase',phase,'--out',str(result)])
                with subprocess.Popen(cmd,env=env,stdout=f,stderr=subprocess.STDOUT) as child:
                    state('CHILD_WAITING_OR_RUNNING',gpu=index,uuid=uuid,free_mib=free,pid=child.pid)
                    rc=child.wait()
            complete=rc==0 and (result/'complete.json').is_file()
            state('COMPLETE' if complete else 'FAILED_PRESERVED',exit_code=rc,gpu=index,uuid=uuid)
            raise SystemExit(0 if complete else 1)
        state('WAITING_RESOURCE',cards=observed,stable_seconds={uuid:round(now-start) for uuid,start in eligible_since.items()})
        time.sleep(5)
