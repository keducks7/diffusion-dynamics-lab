"""Strict lexical R1 constraint for single-position masked decoding."""
import re,time,math
MASK=126336;EOS=126348
WORD=re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*",re.UNICODE)
def lexical_r1(text):
 previous=None;end=0
 for m in WORD.finditer(text.casefold()):
  gap=text[end:m.start()]
  if previous==m.group() and all(c.isspace() and c not in '\n\r' for c in gap):return True
  previous=m.group();end=m.end()
 return False
class WordConstraint:
 def __init__(self,tokenizer):self.tok=tokenizer;self.events=[]
 def invalid(self,ids):
  ids=ids[:ids.index(EOS)] if EOS in ids else ids
  # An unfinished mask is a hard boundary, never join across unfinished spans.
  chunk=[]
  for t in ids+[MASK]:
   if t==MASK:
    if chunk and lexical_r1(self.tok.decode(chunk,skip_special_tokens=True)):return True
    chunk=[]
   else:chunk.append(t)
  return False
 def choose(self,ids,pos,proposal,logits):
  import torch
  start=time.monotonic();trial=list(ids);trial[pos]=proposal;rejected=[]
  if proposal!=MASK and not self.invalid(trial):return proposal
  # Keep native-selected position; try the next highest raw-logit token.
  ranked=torch.argsort(logits.detach(),descending=True).cpu().tolist()
  banned={MASK,126081,126080,126346,126347}
  for token in ranked:
   if not math.isfinite(float(logits[token])):break
   if token in banned:continue
   trial[pos]=token
   if not self.invalid(trial):
    self.events.append(dict(position=pos,proposal=proposal,accepted=token,rejected=rejected,seconds=time.monotonic()-start));return token
   rejected.append(token)
  raise RuntimeError('No finite lexical-safe candidate; preserve attempt')
 def audit(self,ids):
  effective=ids[:ids.index(EOS)] if EOS in ids else ids
  assert MASK not in effective and not lexical_r1(self.tok.decode(effective,skip_special_tokens=True))
