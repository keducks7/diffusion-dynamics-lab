import unittest,json
from lladav_observer import block_context,KVTimeline,tensor_meta,mask_summary
class Check(unittest.TestCase):
 def test_block_indices_are_relative_to_original_prompt(self):
  d=block_context(617,128,32,2,745)
  self.assertEqual(d['active_absolute'],[681,713]);self.assertEqual(d['active_generated'],[64,96]);self.assertEqual(d['completed_generated'],[0,64]);self.assertEqual(d['sequence_length'],745)
 def test_cache_clock_does_not_reset_at_block_boundary(self):
  t=KVTimeline();t.update(0,'gen',128,1,full=True);t.update(0,'gen',128,9,positions=[0,40])
  ages=t.ages(0,'gen',10);self.assertEqual(ages[0],1);self.assertEqual(ages[40],1);self.assertEqual(ages[1],9)
  self.assertEqual(len(ages),128)
 def test_unknown_write_does_not_invent_freshness(self):
  t=KVTimeline();t.update(1,'gen',4,3);self.assertEqual(t.ages(1,'gen',5),[None]*4)
  t.update(1,'gen',4,6,positions=[2]);self.assertEqual(t.ages(1,'gen',7),[None,None,1,None])
  t.update(1,'gen',4,8);self.assertEqual(t.ages(1,'gen',9),[None]*4)

 def test_inference_tensor_metadata_does_not_require_version_counter(self):
  class T:
   shape=(1,4,8);dtype='fake'
   def data_ptr(self):return 123
   @property
   def _version(self):raise RuntimeError('Inference tensors do not track version counter')
  x=tensor_meta(T());self.assertIsNone(x['version']);self.assertEqual(x['shape'],[1,4,8])
 def test_blocked_attention_mask_is_strict_json_serializable(self):
  class M:
   shape=(1,1,4,4);dtype='float32'
   def numel(self):return 16
   def min(self):return float('-inf')
   def max(self):return 0.
  x=mask_summary(M());self.assertEqual(x['min'],'-inf');json.dumps(x,allow_nan=False)
