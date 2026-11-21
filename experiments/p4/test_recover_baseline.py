import unittest
from recover_baseline import join_rows,stable_idle_ready
class Check(unittest.TestCase):
 def test_preserves_prefix_and_global_order(self):
  images=[str(i) for i in range(500)];old=[dict(image=i,ids=[1],idx=k) for k,i in enumerate(images[:34])];tail=[dict(image=i,ids=[2],idx=k) for k,i in enumerate(images[34:])]
  rows=join_rows(old,tail,images);self.assertEqual(rows[:34],old);self.assertEqual(rows[-1]['idx'],499)
 def test_rejects_duplicate_or_wrong_offset(self):
  images=[str(i) for i in range(500)]
  with self.assertRaises(AssertionError):join_rows([dict(image=i) for i in images[:34]],[dict(image=i) for i in images[33:499]],images)
 def test_stable_idle_requires_full_interval_and_resets_on_busy(self):
  state={}
  self.assertFalse(stable_idle_ready(state,1,0,False))
  self.assertFalse(stable_idle_ready(state,1,59,False))
  self.assertTrue(stable_idle_ready(state,1,60,False))
  self.assertFalse(stable_idle_ready(state,1,61,True))
  self.assertFalse(stable_idle_ready(state,1,62,False))
  self.assertFalse(stable_idle_ready(state,1,121,False))
  self.assertTrue(stable_idle_ready(state,1,122,False))
  self.assertFalse(stable_idle_ready(state,2,122,False))
if __name__=='__main__':unittest.main()
