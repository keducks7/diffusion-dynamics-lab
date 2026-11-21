import unittest
from content_spans import *
class CharTokenizer:
 def decode(self,ids,**kw):return ''.join(chr(i) for i in ids)
 def __call__(self,text,**kw):return dict(input_ids=list(map(ord,text)),offset_mapping=[(i,i+1) for i in range(len(text))])
class Check(unittest.TestCase):
 def test_masks_and_punctuation_are_hard_boundaries(self):
  t=CharTokenizer();self.assertFalse(detect(list(map(ord,'cat'))+[MASK]+list(map(ord,'cat')),t)['flags']['R1']);self.assertFalse(lexical_spans('cat, cat'))
 def test_casefold_length_change_retains_original_offsets(self):
  d=detect(list(map(ord,'ß SS')),CharTokenizer());self.assertTrue(d['flags']['R1']);self.assertEqual(d['spans'][0]['first_positions'],[0]);self.assertEqual(d['spans'][0]['later_positions'],[2,3])
 def test_phrase_and_sentence_mapping(self):
  for text,kind in [('one two one two','R2'),('one two three four. One two three four.','R3')]:
   d=detect(list(map(ord,text)),CharTokenizer());self.assertTrue(d['flags'][kind]);self.assertTrue(all(s['mapped'] for s in d['spans']))
 def test_EOS_cannot_expose_future_repetition(self):
  self.assertFalse(detect(list(map(ord,'one'))+[EOS]+list(map(ord,' one')),CharTokenizer())['flags']['R1'])
 def test_unmapped_tokenization_is_not_fabricated(self):
  class Bad(CharTokenizer):
   def __call__(self,text,**kw):return dict(input_ids=[9],offset_mapping=[(0,len(text))])
  d=detect(list(map(ord,'a a')),Bad());self.assertEqual(d['unmapped_spans'],1);self.assertEqual(d['spans'][0]['positions'],[])
 def test_failure_causes_are_separate(self):
  s=dict(positions=[2,3]);self.assertEqual(failure_category(s,[5],[],True),'outside_editable_range');self.assertEqual(failure_category(s,[2],[],True),'inside_not_triggered');self.assertEqual(failure_category(s,[2],[2],True),'edited_still_repeated');self.assertEqual(failure_category(s,[2],[2],False),'repaired_by_logged_T2T')

class CrossMaskSentenceCheck(unittest.TestCase):
 def test_separate_filled_sentences_repeat_but_words_never_join_across_mask(self):
  ids=list(map(ord,'one two three four'))+[MASK]+list(map(ord,'one two three four'))
  d=detect(ids,CharTokenizer());self.assertTrue(d['flags']['R3']);self.assertFalse(d['flags']['R2'])

class NativePolicyCheck(unittest.TestCase):
 def test_native_scope_and_strict_threshold(self):
  from counterfactual import updates
  ids=[8]*32;pred=[9]*32;confidence=[.5]*32
  after,change=updates(ids,4,pred,confidence,.7,.5,'Native T2T',0,1);self.assertEqual(after,ids)
  confidence=[.9]*32;after,change=updates(ids,4,pred,confidence,.7,.5,'Native T2T',0,1)
  self.assertEqual(after[:4],ids[:4]);self.assertEqual(after[4:],[9]*28)
 def test_forced_position_never_bypasses_native_confidence_gate(self):
  from counterfactual import updates
  ids=[8]*32;pred=[9]*32;confidence=[.4]*32
  self.assertEqual(updates(ids,4,pred,confidence,.7,.5,'Force first position',0,2)[0],ids)
  confidence[4]=.9;after,change=updates(ids,4,pred,confidence,.7,.5,'Force first position',0,2);self.assertEqual(change['edit_positions'],[0])
 def test_native_mask_fill_and_no_edit_are_separate(self):
  from counterfactual import updates
  ids=[8]*32;ids[7]=MASK;pred=[9]*32;confidence=[.9]*32
  after,change=updates(ids,4,pred,confidence,.7,.5,'No Edit',0,2);self.assertEqual(after[7],9);self.assertEqual(change['edit_positions'],[]);self.assertEqual(after[6],8)
