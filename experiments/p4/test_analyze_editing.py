import unittest
from analyze_editing import content_metrics,pair_flags,post_budget_pairs,off_budget_pairs
class Checks(unittest.TestCase):
 def test_layout_is_not_content_repeat(self):
  for text in ['\n\n    ', '...!!!', 'x\nx', 'x, x', 'x - x', 'x__x']:
   self.assertFalse(content_metrics(text)['R1'])
 def test_words_numbers_and_phrase(self):
  self.assertTrue(content_metrics('yes yes')['R1'])
  self.assertTrue(content_metrics('42 42')['R1'])
  self.assertTrue(content_metrics('red fox red fox')['R2'])
  self.assertEqual(content_metrics('red fox red fox')['repeat_coverage_R1_R2'],1)
 def test_sentence_has_minimum_content(self):
  self.assertFalse(content_metrics('Hi. Hi.')['R3'])
  self.assertTrue(content_metrics('We all went home. We all went home.')['R3'])
 def test_repair_and_new_have_separate_denominators(self):
  p=pair_flags([{'R1':True},{'R1':True},{'R1':False}], [{'R1':False},{'R1':True},{'R1':True}],'R1')
  self.assertEqual((p['repaired'],p['added'],p['repair_rate'],p['new_rate']),(1,1,.5,1))
  self.assertIsNone(pair_flags([],[],'R1')['repair_rate'])
 def test_post_pair_aligns_ids_and_records_extra_cost(self):
  flags={'R1':False,'R2':False,'R3':False}
  a={str(i):dict(raw_ids=[i],nfe=10,raw=flags,content=flags) for i in range(164)}
  b={str(i):dict(raw_ids=[i],nfe=11 if i<5 else 10,raw=flags,content=flags) for i in reversed(range(164))}
  d=post_budget_pairs({'on_t0.95_p4':a,'on_t0.95_p8':b})[0]
  self.assertEqual((d['same_ids'],d['nfe_delta_total'],d['nfe_increased']),(164,5,5))
  self.assertEqual(d['effects']['raw']['R1']['added'],0)
  self.assertEqual(post_budget_pairs({'on_t0.95_p4':a,'on_t0.95_p8':{'0':b['0']}}),[])

 def test_off_auxiliary_outputs_and_nfe_are_separate_checks(self):
  a={str(i):dict(raw_ids=[i],nfe=10) for i in range(164)}
  b={str(i):dict(raw_ids=[i],nfe=15) for i in reversed(range(164))}
  d=off_budget_pairs({'off_t0.95_p0':a,'off_t0.95':b})[0]
  self.assertEqual((d['same_ids'],d['nfe_delta_total'],d['nfe_increased']),(164,820,164))
  b['3']['raw_ids']=[99];d=off_budget_pairs({'off_t0.95_p0':a,'off_t0.95':b})[0]
  self.assertEqual(d['different_output_ids'],['3']);b.pop('4')
  self.assertEqual(off_budget_pairs({'off_t0.95_p0':a,'off_t0.95':b}),[])

if __name__=='__main__':unittest.main()
