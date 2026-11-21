import unittest,tempfile,json
from pathlib import Path
from p4a_worker import c_gate,phase_needed,CELLS,label,commit_positions
class Check(unittest.TestCase):
 def test_C_gate_requires_complete_audited_fixed_protocol(self):
  d=dict(conditions=12,samples_per_condition=164,native_ID_NFE_audit=True,fixed_ID_audit=True,raw_and_content_metrics=True)
  self.assertTrue(c_gate(d));self.assertFalse(c_gate(dict(d,conditions=11)));self.assertFalse(c_gate(dict(d,native_ID_NFE_audit=False)))
 def test_no_formal_phase_before_all_six_audited_pilots(self):
  with tempfile.TemporaryDirectory() as t:
   root=Path(t)
   def marker(m,s,valid):
    folder=root/'validation3'/label(m,s);folder.mkdir(parents=True,exist_ok=True)
    d=dict(n=3,method=m,steps_total=s,length=128,block_length=32,seed=0,all_native_observer_ids_nfe_equal=valid,commit_scope_and_full_input_extent_audited=True,cross_block_observed=True,formal_counted=False)
    (folder/'complete.json').write_text(json.dumps(d));native=folder/'attempt1/native/outputs.jsonl';native.parent.mkdir(parents=True,exist_ok=True);native.write_text(''.join(json.dumps(dict(image=str(i),ids=[7]))+'\n' for i in range(3)))
   for m,s in CELLS:marker(m,s,True)
   self.assertEqual(phase_needed(root),'n100')
   m,s=CELLS[-1];marker(m,s,False);self.assertEqual(phase_needed(root),'validation3')
 def test_commits_exclude_unchanged_previously_filled_positions(self):
  self.assertEqual(commit_positions(dict(positions=[0,1,2],before=[7,126336,126336],after=[7,8,126336])),[1])
