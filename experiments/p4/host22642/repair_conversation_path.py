"""Preserve failed admission and create a path-only runtime overlay; no GPU use."""
import hashlib,json,shutil,time
from pathlib import Path
B=Path('/root/likeda/p2p3-22642')
OLD='/root/lkd/cota-22938/paper_model'
def mapped_conversation(text,target):
 assert text.count(OLD)==1,'Unexpected source path multiplicity'
 changed=text.replace(OLD,str(target));compile(changed,'conversation.py','exec');return changed
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 root=B/'p4/lladav_replay';failed=root/'Vanilla_S32_B128';view=B/'lladav_runview'
 assert json.loads((root/'state.json').read_text())['stage']=='failed_preserved'
 assert (failed/'failed.json').exists() and not (failed/'complete.json').exists()
 assert (failed/'attempt1/native/outputs.jsonl').stat().st_size==0
 assert not list((failed/'attempt1').glob('*.json.gz')),'Generated replay evidence requires separate diagnosis'
 archive=root/'failure_versions/conversation_path_20261105';archive.mkdir(parents=True,exist_ok=False)
 source=B/'lladav_runtime_source/runtime/train/llava';overlay=view/'runtime/train/llava'
 assert not overlay.exists()
 original=source/'conversation.py';changed=mapped_conversation(original.read_text(),view/'paper_model')
 shutil.copytree(source,overlay,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
 (overlay/'conversation.py').write_text(changed)
 changes=[]
 for name in ['replay_lladav.py','p4a_worker.py']:
  p=B/name;old=p.read_text();before="str(B/'lladav_runtime_source/runtime/train')";after="str(B/'lladav_runview/runtime/train')"
  assert old.count(before)==1
  new=old.replace(before,after);compile(new,str(p),'exec');shutil.copy2(p,archive/name);p.write_text(new)
  changes.append(dict(file=name,before_sha256=sha(archive/name),after_sha256=sha(p)))
 env=view/'runtime_environment.json';shutil.copy2(env,archive/env.name);data=json.loads(env.read_text())
 data['PYTHONPATH']=str(view/'runtime/train')+':'+data['PYTHONPATH'];env.write_text(json.dumps(data,indent=2))
 shutil.copy2(root/'state.json',archive/'state.json');shutil.move(str(failed),str(archive/failed.name))
 report=dict(time=time.time(),cause='Conversation tokenizer used unmapped old host path before any generate call',original_source_sha256=sha(original),overlay_sha256=sha(overlay/'conversation.py'),path_mapping={OLD:str(view/'paper_model')},runner_changes=changes,original_source_unchanged=True,formal_started=False,scope='Path-only repair; GPU IDs/NFE gates remain mandatory',failure_archive=str(archive))
 (view/'conversation_path_repair.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
