import unittest
from replay_lladav import flags,replay_equal
class Check(unittest.TestCase):
 def test_original_method_flags_are_preserved(self):
  self.assertEqual(flags('Vanilla'),['--mode','baseline']);self.assertEqual(flags('Cache'),['--mode','dllm_cache'])
  self.assertEqual(flags('CoTA++'),['--mode','dllm_cache','--ctae_mode','reroute_q','--stitch_lo','24','--stitch_hi','31','--ctar_theta','1','--dar_r','4','--dar_mode','legacy','--ctev_mode','ctx','--ctev_lambda','0.25','--ctev_window','5'])
 def test_replay_rejects_changed_ids_cost_or_missing_trace(self):
  r=dict(ids=[3,4],nfe=32)
  self.assertTrue(replay_equal(r,[3,4],32,32,True))
  for ids,a,b,trace in [([3,5],32,32,True),([3,4],31,32,True),([3,4],32,31,True),([3,4],32,32,False)]:self.assertFalse(replay_equal(r,ids,a,b,trace))

class PathMappingCheck(unittest.TestCase):
 def test_mapping_changes_only_old_literal_and_rejects_unexpected_source(self):
  from repair_conversation_path import mapped_conversation,OLD
  source='value = '+repr(OLD)+'\nother = 42\n'
  self.assertEqual(mapped_conversation(source,'/task/model'),'value = '+repr('/task/model')+'\nother = 42\n')
  for invalid in ['other=42',source+source]:
   with self.assertRaises(AssertionError):mapped_conversation(invalid,'/task/model')
