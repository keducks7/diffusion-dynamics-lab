"""Reuse E4-0 preparation and sampling while replacing only experiment control."""
from pathlib import Path

HERE=Path(__file__).resolve().parent
p=HERE.parent/'E4-0/worker.py'
s=p.read_text()
s=s.replace('from judgment import assess','from judgment import assess\nfrom phase_runner import probes, online')
s=s.replace('p_old_masked=float(prob[old]),','p_old_masked=float(prob[old]),\n            log_p_old_masked=float(log_p[old]),')
start=s.index('    replay={}\n    prompts={}')
end=s.index("\n\nif __name__=='__main__':",start)
s=s[:start]+'''    prompts={case:prepare_state(state) for case,state in plan['states'].items()}
    stage_path=HERE/'online_request.json'
    if stage_path.exists():
        request=read(stage_path)
        assert request['candidate_sha256']==sha(HERE/'input.json')
        result=online(plan,reuse,prompts,continue_from,OUT,request)
    else:
        result=probes(plan,reuse,prompts,continue_from,OUT)
    result['wall_seconds']=time.perf_counter()-started
    write(OUT/'complete.json',result)
    print('E4 stage complete',flush=True)
''' +s[end:]
s=s.replace("for name in ('vision','branches','probes'):","for name in ('vision','branches','probes'):")
(HERE/'worker.py').write_text(s)
