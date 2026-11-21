import json,sys,re,collections
from pathlib import Path
R=Path('/root/likeda'); P=R/'study_20261108/dLLM-dVLM-Phenomena';sys.path[:0]=[str(P/'eval'),str(P/'experiments/p4')]
import repeat_metrics as RM
from analyze_editing import content_metrics
from transformers import AutoTokenizer
T=AutoTokenizer.from_pretrained('/root/likeda/Models/LLaDA-V',trust_remote_code=True,local_files_only=True,use_fast=True)
p=P/'outputs/cotapp500_L512_fresh_22372_20261111/direct_formal/formal500/Cache_AdjacentBan_gpu2_resume_20261113/attempt1/combined500.jsonl'
rows=[json.loads(l) for l in p.read_text().splitlines()]; fixed=['COCO_val2014_000000544519.jpg','COCO_val2014_000000001779.jpg']; selected=[next(x for x in rows if x['image']==n) for n in fixed]
def phrase(t):
 word=r"[^\W_]+(?:['’\-][^\W_]+)*"; units=[];curr=[];prev=0
 for m in re.finditer(word,t.casefold(),re.UNICODE):
  gap=t[prev:m.start()]
  if curr and any(not c.isspace() or c in '\n\r' for c in gap):units.append(curr);curr=[]
  curr.append(m.group());prev=m.end()
 if curr:units.append(curr)
 for ws in units:
  for k in range(2,min(16,len(ws)//2)+1):
   for i in range(len(ws)-2*k+1):
    a=ws[i:i+k]
    if len(set(a))>1 and a==ws[i+k:i+2*k]:return ' '.join(a+a)
for r in rows:
 if r['image'] in fixed:continue
 if r['content_metrics']['R2']:
  ph=phrase(r['text']);
  if ph and len(ph)<140 and all(len(w)>1 for w in ph.split()):selected.append(r);break
out=[]
for r in selected:
 ids=RM.trim_at_eot(r['ids'],126348); filtered=RM.strip_layout(ids); before=T.decode(ids,skip_special_tokens=True);after=T.decode(filtered,skip_special_tokens=True)
 mb=content_metrics(before);ma=content_metrics(after);stored=r['content_metrics']; assert all(mb[k]==stored[k] for k in ('R1','R2','R3')),(r['image'],mb,stored)
 def frag(t):
  m=re.search(r'\b([^\W_]+)\s+\1\b',t,re.I|re.UNICODE)
  return m.group() if m and '\n' not in m.group() else None
 group=lambda a:max((sum(1 for _ in g) for _,g in __import__('itertools').groupby(a)),default=0)
 out.append(dict(image=r['image'],raw_ids_adjacent_repeat=bool(RM.run_lengths(ids)),filtered_ids_adjacent_repeat=bool(RM.run_lengths(filtered)),raw_longest_run=group(ids),filtered_longest_run=group(filtered),original_R={k:mb[k] for k in ('R1','R2','R3')},hypothetical_filtered_R={k:ma[k] for k in ('R1','R2','R3')},original_r1_example=frag(before),filtered_r1_example=frag(after),original_phrase=phrase(before),filtered_phrase=phrase(after),original_text_excerpt=before[:800],filtered_text_excerpt=after[:800],filtered_content_is_sensitivity_only=True))
print(json.dumps(out,ensure_ascii=False,indent=2))
