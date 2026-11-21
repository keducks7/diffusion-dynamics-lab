"""Finish this one experiment after the empty-device launcher admits it."""
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
TERMINAL_ERRORS={'launcher_disappeared','failed_preserved','failed_gate0'}


def run_file(name,*args):
    return subprocess.run([sys.executable,str(HERE/name),*args],cwd=HERE,check=True,
                          stdout=subprocess.PIPE,text=True,timeout=320).stdout


def wait_for_stage(phase):
    previous=None
    failure_count=0
    while True:
        try:
            state=json.loads(run_file('remote_run.py',phase).splitlines()[-1])
        except (subprocess.SubprocessError,ValueError,IndexError) as error:
            failure_count+=1
            if failure_count>=3:
                raise RuntimeError(f'{phase} collection exhausted three bounded operations') from error
            print(phase,repr(error),flush=True)
        else:
            failure_count=0
            status=state['stage']
            if status!=previous:
                print(phase,status,flush=True)
                previous=status
            if status in TERMINAL_ERRORS:
                raise RuntimeError(f'{phase} ended with {status}. Remote evidence preserved.')
            if status=='complete':
                return
        time.sleep(30)


def main():
    wait_for_stage('e41')
    print(run_file('analyze.py').strip(),flush=True)
    request=json.loads((HERE/'online_request.json').read_bytes())
    if request['eligible_to_run_K2']:
        deployment=HERE/'e42/deployment.json'
        if not deployment.exists():
            print(run_file('remote_run.py','e42','deploy').strip(),flush=True)
        wait_for_stage('e42')
        print(run_file('analyze.py').strip(),flush=True)
    print('E4 final reports and evidence verified',flush=True)


if __name__=='__main__':
    with (HERE/'follow.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
