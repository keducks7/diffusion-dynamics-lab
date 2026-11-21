"""Classify observed lexical R1 against saved original IDs; no model inference."""
import json,sys,re,collections,bisect,hashlib
from pathlib import Path
R=Path('/root/likeda');P=R/'study_20261108/dLLM-dVLM-Phenomena';D=R/'reproduce512_20261111';machine=sys.argv[1]
sys.path[:0]=[str(P/'eval'),str(P/'experiments/p4')]
import repeat_metrics as RM
from analyze_editing import content_metrics
from transformers import AutoTokenizer
T=AutoTokenizer.from_pretrained('/root/likeda/Models/LLaDA-V',trust_remote_code=True,local_files_only=True,use_fast=True)
word=r"[^\W_]+(?:['’\-][^\W_]+)*";out=[]
for L in ([64,128] if machine=='22647' else [512]):
 if L==512:tf=D/'direct_formal_user_20261111/user_gpu2_order_20261113/tasks.json'
 else:
  day='14' if L==64 else '13';tf=D/f'L{L}_direct_formal_202611{day}_22647/tasks.json'
 t=next(t for t in json.loads(tf.read_text()) if t.get('phase')=='formal500' and t['arm']=='Cache_AdjacentBan');m=json.loads((Path(t['out'])/'complete.json').read_text());source=Path(m['output']);rows=[json.loads(l) for l in source.read_text().splitlines() if l.strip()];names=json.loads((D/'images500.json').read_text())['files'];assert len(rows)==500 and [r['image'] for r in rows]==names
 samples=[];event_counts=collections.Counter();sample_counts=collections.Counter(); examples={};unmapped=0;differing_text=0
 for r in rows:
  ids=RM.trim_at_eot(r['ids'],126348); assert not RM.run_lengths(ids);text=T.decode(ids,skip_special_tokens=True);saved=r['text'];flags=content_metrics(saved);assert flags['R1']==content_metrics(text)['R1'];
  if not flags['R1']:continue
  if text!=saved:differing_text+=1
  ws=list(re.finditer(word,text,re.UNICODE));matches=[]
  for prev,curr in zip(ws,ws[1:]):
   gap=text[prev.end():curr.start()]
   if curr.group().casefold()==prev.group().casefold() and all(c.isspace() and c not in '\n\r' for c in gap): matches.append((prev,curr))
  assert matches,(L,r['image'])
  prefixes=[T.decode(ids[:i],skip_special_tokens=True) for i in range(len(ids)+1)];ends=[len(z) for z in prefixes];seqkinds=set();events=[]
  for prev,curr in matches:
   ranges=[]
   for m0 in (prev,curr):
    inds=[i for i in range(len(ids)) if ends[i]<m0.end() and ends[i+1]>m0.start()]
    if not inds or any(not text.startswith(prefixes[i]) or not text.startswith(prefixes[i+1]) for i in inds):ranges=[];break
    ranges.append(inds)
   if not ranges:kind='unmapped';unmapped+=1
   elif set(ranges[0])&set(ranges[1]):kind='shared_token_contains_two_words'
   elif len(ranges[0])==len(ranges[1])==1:kind='one_id_each_different'
   else:kind='multi_token_one_or_both_words'
   event_counts[kind]+=1;seqkinds.add(kind);ev=dict(repeated=text[prev.start():curr.end()],kind=kind,word_token_ids=[[ids[i] for i in rr] for rr in ranges],word_token_pieces=[[T.decode([ids[i]],skip_special_tokens=True) for i in rr] for rr in ranges]);events.append(ev)
   if kind not in examples: examples[kind]=dict(image=r['image'],**ev)
  sample_counts.update(seqkinds);samples.append(dict(image=r['image'],events=events))
 assert len(samples)==sum(bool(content_metrics(r['text'])['R1']) for r in rows)
 out.append(dict(length=L,n=500,r1_positive_samples=len(samples),samples_by_kind_nonexclusive=dict(sample_counts),events_by_kind=dict(event_counts),unmapped_events=unmapped,raw_decoded_text_diff_samples=differing_text,examples=examples,samples=samples,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest()))
print(json.dumps(dict(machine=machine,method='EOS prefix, no layout filtering; lexical R1 uses same code and whitespace boundary; each original ID mapped by exact decoded-prefix check; sample categories overlap',results=out),ensure_ascii=False,indent=2))
