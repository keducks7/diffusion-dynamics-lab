"""Recompute word/phrase/sentence metrics on saved IDs with layout removed; CPU only."""
import json,sys,hashlib
from pathlib import Path
R=Path('/root/likeda');D=R/'reproduce512_20261111';P=R/'study_20261108/dLLM-dVLM-Phenomena';machine=sys.argv[1]
sys.path[:0]=[str(P/'eval'),str(P/'experiments/p4')]
import repeat_metrics as RM
from analyze_editing import content_metrics
from transformers import AutoTokenizer
T=AutoTokenizer.from_pretrained('/root/likeda/Models/LLaDA-V',trust_remote_code=True,local_files_only=True,use_fast=True)
names=json.loads((D/'images500.json').read_text())['files']; results=[]
for length in ([64,128] if machine=='22647' else [512]):
 if length==512: tasks=D/'direct_formal_user_20261111/user_gpu2_order_20261113/tasks.json'
 else:
  day='14' if length==64 else '13';tasks=D/f'L{length}_direct_formal_202611{day}_22647/tasks.json'
 for t in json.loads(tasks.read_text()):
  if t.get('phase')!='formal500' or t['arm'] not in ('Cache','Cache_AdjacentBan'):continue
  marker=json.loads((Path(t['out'])/'complete.json').read_text());path=Path(marker['output']);rows=[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
  assert len(rows)==500 and len(set(names))==500 and [r['image'] for r in rows]==names
  sums={'R1':0,'R2':0,'R3':0}; baseline={'R1':0,'R2':0,'R3':0}; changed={'R1':{'positive_to_negative':0,'negative_to_positive':0},'R2':{'positive_to_negative':0,'negative_to_positive':0},'R3':{'positive_to_negative':0,'negative_to_positive':0}}
  for r in rows:
   raw=RM.trim_at_eot(r['ids'],126348); raw_text=T.decode(raw,skip_special_tokens=True);original=content_metrics(raw_text);recorded=content_metrics(r['text']);after=content_metrics(T.decode(RM.strip_layout(raw),skip_special_tokens=True))
   for k in sums:
    assert original[k]==recorded[k],(length,t['arm'],r['image'],k)
    baseline[k]+=int(original[k]);sums[k]+=int(after[k]);changed[k]['positive_to_negative']+=int(original[k] and not after[k]);changed[k]['negative_to_positive']+=int(not original[k] and after[k])
  results.append(dict(length=length,arm=t['arm'],n=500,raw_text_counts=baseline,layout_filtered_text_counts=sums,changed=changed,source_output=str(path),source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),raw_redecoded_matches_saved_flags=True))
assert len(results)==2*(2 if machine=='22647' else 1)
print(json.dumps(dict(machine=machine,definition='Trim first EOS; remove fixed LAYOUT_IDS; decode skip_special_tokens; compute content_metrics on decoded text; punctuation/newlines boundaries if still present.',results=results),ensure_ascii=False,indent=2))
