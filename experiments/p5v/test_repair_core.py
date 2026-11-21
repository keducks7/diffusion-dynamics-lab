import unittest
from repair_core import *
class Check(unittest.TestCase):
 def test_fixed_count_eos_and_rng_isolation(self):
  ids=[1,1,2,3,EOS,9];score=dict(ids=ids[:4],R2_spans=[],R3_positions=[])
  random.seed(22);state=random.getstate()
  for a in ARMS[2:]:
   p=selection(a,ids,[.8,.7,.1,.2,0,0],score,cap=2,seed=7);self.assertEqual(len(p),2);self.assertTrue(all(x<4 for x in p))
  self.assertEqual(random.getstate(),state)
 def test_repeat_priority_and_no_repeat_fallback(self):
  ids=[8,8,4,5,6];score=dict(ids=ids,R2_spans=[],R3_positions=[])
  self.assertIn(1,selection(ARMS[4],ids,[.01,.9,.02,.03,.04],score,cap=2))
  self.assertEqual(selection(ARMS[3],ids,[.01,.9,.02,.03,.04],score,cap=2),[0,2])
 def test_phrase_later_copy_and_R3_scope(self):
  s=dict(ids=[1,2,1,2],R2_spans=[dict(start=0,end=4,period=2)],R3_positions=[]);self.assertEqual(repetition_targets(s),[2,3])
 def test_schedule_fills_and_exact_budget(self):
  for b in [4,8]:
   for n in range(9):
    left=n
    for i in range(b-2):left-=commits_left(left,b-2-i)
    self.assertEqual(left,0)
 def test_repair_and_addition_denominators(self):
  self.assertEqual(pair_effect({'R1':True},{'R1':False},'R1')['repaired'],1)
  self.assertEqual(pair_effect({'R1':False},{'R1':True},'R1')['off_negative'],1)

class StateRestoreCheck(unittest.TestCase):
 def test_exception_restores_native_methods_KV_and_RNG(self):
  import sys,types
  from unittest.mock import patch
  try:import torch
  except ImportError:self.skipTest('CPU Torch state restoration test runs on host snapshot environment')
  class Rotary(torch.nn.Module):
   def forward(self,x):return x
  class Layer(torch.nn.Module):
   def __init__(self):super().__init__();self.self_attn=torch.nn.Module();self.self_attn.rotary_emb=Rotary()
   def forward(self,x):return x+1
  class Cache:
   pass
  cache=Cache();cache.tensor=torch.tensor([1.,2.]);cache.counter=7
  module=types.ModuleType('llava.cache');module.dLLMCache=lambda:cache
  model=torch.nn.Module();model.model=torch.nn.Module();model.model.layers=torch.nn.ModuleList([Layer()])
  layer=model.model.layers[0];original=lambda x:x+9;layer.forward=original;rng=torch.get_rng_state().clone()
  with patch.dict(sys.modules,{'llava.cache':module}),patch.object(torch.cuda,'get_rng_state_all',return_value=[]),patch.object(torch.cuda,'set_rng_state_all'):
   with self.assertRaisesRegex(RuntimeError,'injected'):
    with full_forward_isolation(model):
     self.assertIsNot(layer.forward,original);cache.tensor.zero_();cache.counter=99;torch.rand(4);raise RuntimeError('injected')
  self.assertIs(layer.forward,original);self.assertTrue(torch.equal(cache.tensor,torch.tensor([1.,2.])));self.assertEqual(cache.counter,7);self.assertTrue(torch.equal(rng,torch.get_rng_state()))

class RecurrenceScopeCheck(unittest.TestCase):
 def test_recurrence_denominator_uses_both_copies_not_only_policy_targets(self):
  score=dict(ids=[4,4],R1_positions=[0,1],R2_spans=[],R3_positions=[])
  self.assertEqual(repetition_targets(score),[1]);self.assertEqual(repeat_positions(score),{0,1});self.assertEqual(repeat_coverage(score),1.0)
