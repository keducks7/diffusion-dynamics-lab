"""Minimal diagnostic T2M. No native sampler or weight changes."""
import math,random,copy,types,hashlib
from contextlib import contextmanager
MASK=126336
EOS=126348
BANNED=(126081,126080,126346,126347,MASK,EOS)
ARMS=('No Repair','Extra Denoising','Random Remask','Low-confidence Remask','Repetition-aware Remask')
def body_end(ids):return ids.index(EOS) if EOS in ids else len(ids)
def repetition_targets(score):
 ids=score['ids'];positions={i for i in range(1,len(ids)) if ids[i]==ids[i-1]}
 for span in score['R2_spans']:
  positions.update(range(span['start']+span['period'],span['end']))
 # R3 character-to-token alignment is supplied by the existing P2 metric.
 r3=score.get('R3_positions',[]);positions.update(r3[len(r3)//2:])
 return sorted(positions)
def selection(arm,ids,confidence,score,cap=8,seed=0):
 eligible=list(range(body_end(ids)));k=min(cap,len(eligible));rank=sorted(eligible,key=lambda p:(confidence[p],p))
 if arm in ARMS[:2]:return []
 if arm=='Random Remask':return sorted(random.Random(seed).sample(eligible,k))
 if arm=='Low-confidence Remask':return sorted(rank[:k])
 assert arm=='Repetition-aware Remask'
 target=set(repetition_targets(score));priority=[p for p in rank if p in target]
 # Fixed k for fair exposure, including nonrepeat images. Fallback is explicit.
 return sorted((priority+[p for p in rank if p not in target])[:k])
def commits_left(n,steps):
 assert n>=0 and steps>0
 return math.ceil(n/steps)
def repeat_positions(score):
 positions=set(score['R1_positions'])|set(score.get('R3_positions',[]))
 for span in score['R2_spans']:positions.update(range(span['start'],span['end']))
 return positions

def repeat_coverage(score):
 covered=set(score['R1_positions'])
 for span in score['R2_spans']:covered.update(range(span['start'],span['end']))
 return len(covered)/len(score['ids']) if score['ids'] else None

def pair_effect(before,after,key):
 return dict(off_positive=int(bool(before[key])),off_negative=int(not before[key]),repaired=int(bool(before[key]) and not after[key]),added=int(not before[key] and bool(after[key])))

def state_digest(value):
 import torch
 if torch.is_tensor(value):
  t=value.detach().contiguous().view(torch.uint8).cpu();return ('tensor',str(value.dtype),tuple(value.shape),hashlib.sha256(t.numpy().tobytes()).hexdigest())
 if isinstance(value,dict):return tuple((str(k),state_digest(v)) for k,v in value.items())
 if isinstance(value,(list,tuple)):return tuple(state_digest(v) for v in value)
 return repr(value)

@contextmanager
def full_forward_isolation(model):
 """Temporarily use class-native blocks, bypassing every cached feature read/write."""
 import torch,numpy as np
 from llava.cache import dLLMCache
 cache=dLLMCache();original_cache=cache.__dict__;cache_before=state_digest(original_cache)
 forwards=[];hooks=[];rng=(random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all())
 before_hooks={name:(tuple(m._forward_hooks),tuple(m._forward_pre_hooks)) for name,m in model.named_modules()}
 try:
  for layer in model.model.layers:
   for module in [layer,layer.self_attn.rotary_emb]:
    own=module.__dict__.get('forward');forwards.append((module,own));module.forward=types.MethodType(type(module).forward,module)
  # A fresh empty cache is quarantined and must never be consulted by this branch.
  cache.__dict__=copy.deepcopy(original_cache)
  def forbidden(*args,**kwargs):raise AssertionError('Repair full Forward attempted cached feature access')
  for name in ['get_cache','set_cache','update_step']:
   old=cache.__dict__.get(name);hooks.append((name,old));setattr(cache,name,forbidden)
  yield
 finally:
  cache.__dict__=original_cache
  for module,own in reversed(forwards):
   if own is None:module.__dict__.pop('forward',None)
   else:module.forward=own
  random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2]);torch.cuda.set_rng_state_all(rng[3])
  assert cache_before==state_digest(cache.__dict__),'Original KV/cache changed'
  assert before_hooks=={name:(tuple(m._forward_hooks),tuple(m._forward_pre_hooks)) for name,m in model.named_modules()},'Hook registry changed'
  for module,own in forwards:assert module.__dict__.get('forward') is own
  assert torch.equal(torch.get_rng_state(),rng[2]) and all(torch.equal(a,b) for a,b in zip(torch.cuda.get_rng_state_all(),rng[3]))

def evaluator(model,prompt,raw_ids):
 import torch
 original=prompt.detach().clone();original_ids=list(raw_ids);calls={'n':0}
 def forward(ids):
  calls['n']+=1
  with torch.inference_mode():
   tokens=torch.tensor([ids],device=prompt.device,dtype=torch.long)
   embeds=torch.cat([prompt,model.model.embed_tokens(tokens)],dim=1)
  with torch.inference_mode(),torch.cuda.amp.autocast(enabled=True):
   hidden=model.model(inputs_embeds=embeds,use_cache=False,return_dict=True)[0]
   # Independent row-wise head on generation rows; no prompt logits allocation.
   logits=model.lm_head(hidden[:,prompt.shape[1]:]).float()[0]
  assert torch.equal(prompt,original) and raw_ids==original_ids
  return logits
 return forward,calls

def run_branch(model,prompt,raw_ids,arm,budget,positions,tok,original_nfe,selection_seed=0):
 import torch
 from common import metrics
 from analyze_editing import content_metrics
 assert budget in [4,8] and arm in ARMS and len(raw_ids)==128
 end=body_end(raw_ids)
 if positions is not None:assert all(0<=p<end for p in positions) and len(positions)<=8
 before=metrics(raw_ids,tok,{EOS},MASK);ids=list(raw_ids);log=[];full_scope=[]
 with full_forward_isolation(model):
  forward,calls=evaluator(model,prompt,raw_ids)
  probe=forward(ids);old_prob=torch.softmax(probe.double(),dim=-1).gather(1,torch.tensor(raw_ids,device=probe.device).unsqueeze(1)).squeeze(1)
  all_old_before=old_prob.detach().cpu().tolist()
  if positions is None:positions=selection(arm,raw_ids,all_old_before,before,seed=selection_seed)
  probability_before={str(p):float(old_prob[p]) for p in positions};del probe,old_prob
  for p in positions:ids[p]=MASK
  initial_mask_ids=list(ids)
  for step in range(budget-2):
   logits=forward(ids);masked=[p for p in positions if ids[p]==MASK]
   if masked:
    logits=logits.clone()  # Make the inference result writable outside inference_mode.
    logits[masked]=logits[masked].index_fill(1,torch.tensor(BANNED,device=logits.device),-float('inf'))
    probs=torch.softmax(logits.double(),dim=-1);proposed=logits.argmax(-1)
    rank=sorted(masked,key=lambda p:(-float(probs[p,proposed[p]]),p));chosen=rank[:commits_left(len(masked),budget-2-step)]
    edits=[]
    for p in chosen:
     value=int(proposed[p]);assert value not in BANNED
     edits.append(dict(position=p,old=MASK,new=value,old_token_probability=float(probs[p,raw_ids[p]]),new_token_probability=float(probs[p,value])))
     ids[p]=value
   else:edits=[]
   log.append(dict(forward=calls['n'],ids=list(ids),commits=edits,remaining_masks=sum(ids[p]==MASK for p in positions)))
   del logits
  audit=forward(ids);probs=torch.softmax(audit.double(),dim=-1)
  probability_after={str(p):dict(old=float(probs[p,raw_ids[p]]),new=float(probs[p,ids[p]])) for p in positions}
  all_old_after=probs.gather(1,torch.tensor(raw_ids,device=probs.device).unsqueeze(1)).squeeze(1).detach().cpu().tolist()
  if not positions:assert all_old_before==all_old_after,'Unmasked full Forward was not deterministic'
  del audit,probs
  assert calls['n']==budget and all(ids[p]!=MASK for p in range(end))
  assert ids[end:]==raw_ids[end:] and body_end(ids)==end,'EOS or post-EOS changed'
  assert all(ids[p]==raw_ids[p] for p in range(128) if p not in positions)
 after=metrics(ids,tok,{EOS},MASK)
 before['repeat_coverage_R1_R2']=repeat_coverage(before);after['repeat_coverage_R1_R2']=repeat_coverage(after)
 content_before=content_metrics(before['text']);content_after=content_metrics(after['text'])
 touched=set(positions)&repeat_positions(before);recurrence=bool(repeat_positions(after)&set(positions))
 return dict(arm=arm,extra_nfe=budget,original_nfe=original_nfe,total_nfe=original_nfe+budget,full_forward_nfe=budget,positions=positions,selected_count=len(positions),raw_ids_before=raw_ids,initial_remasked_ids=initial_mask_ids,raw_ids_after=ids,metrics_before=before,metrics_after=after,content_before=content_before,content_after=content_after,trace=log,probability_before=probability_before,probability_after=probability_after,all_old_token_probabilities_before=all_old_before,all_old_token_probabilities_after=all_old_after,original_duplicate_positions_touched=sorted(touched),reconstructed_then_repeated=recurrence if touched else None,unchanged_selected_tokens=sum(ids[p]==raw_ids[p] for p in positions),eos_frozen=True,cache_bypassed=True,state_restoration_passed=True,selection_probe_recomputed_in_branch=True,compute_note='1 common unmasked probe + budget-2 native mask-only reconstruction forwards + 1 terminal audit. No Repair is charged identity Forward control; Extra Denoising has no editable mask on filled native state. Vision preparation counted separately. No native T2T.')
