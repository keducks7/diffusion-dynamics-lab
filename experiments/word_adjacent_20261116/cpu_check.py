import sys,json,hashlib
from pathlib import Path
W=Path('/root/likeda/word_adjacent_20261116');sys.path.insert(0,str(W));sys.path.insert(0,'/root/likeda/study_20261108/dLLM-dVLM-Phenomena/experiments/p4')
from word_constraint import WordConstraint,lexical_r1,MASK
from analyze_editing import content_metrics
from transformers import AutoTokenizer
import torch
T=AutoTokenizer.from_pretrained('/root/likeda/Models/LLaDA-V',trust_remote_code=True,local_files_only=True);rule=WordConstraint(T)
for text in ['The The','The the','t-shirt t-shirt','stapler stapler','a a','x\nx','x,x','a cat','red fox red fox','Hello hello']:
 assert lexical_r1(text)==content_metrics(text)['R1'],text
 assert rule.invalid(T.encode(text,add_special_tokens=False))==content_metrics(text)['R1'],text
assert not rule.invalid([678,MASK,468])
assert rule.invalid([678,468])
cat=T.encode(' cat',add_special_tokens=False)[0];v=torch.full((126464,),-float('inf'));v[468]=10;v[cat]=9
assert rule.choose([678,MASK],1,468,v)==cat
assert len(rule.events)==1
p=Path('/root/likeda/study_20261108/dLLM-dVLM-Phenomena/outputs/cotapp500_L512_fresh_22372_20261111/direct_formal/formal500/Cache_AdjacentBan_gpu2_resume_20261113/attempt1/combined500.jsonl');rows=[json.loads(x) for x in p.read_text().splitlines()];assert len(rows)==500
for r in rows:assert rule.invalid(r['ids'])==r['content_metrics']['R1'],r['image']
result=dict(passed=True,text_boundary_cases=10,rejected_candidate_test=True,old500_classification_matches=True,old_positive=107,GPU_model_calls=0)
(W/'cpu_checks.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
