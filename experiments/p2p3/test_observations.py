import unittest
from common import metrics,spans,temporal,trim
class Tokenizer:
    def decode(self,ids,skip_special_tokens=True):return ''.join(chr(i) for i in ids if i>=0)
class Observations(unittest.TestCase):
    def test_eos_tail_not_body(self):
        m=metrics([65,66,-2,67,67],Tokenizer(),{-2},-1)
        self.assertFalse(m['R1']);self.assertEqual(m['effective_length'],2);self.assertTrue(m['termination']['eos'])
    def test_mask_hole_never_collapses_adjacent(self):
        a,p=spans([1,-1,1],-1);self.assertFalse(a);self.assertFalse(p)
        self.assertFalse(metrics([-1,-1],Tokenizer(),(),-1)['R1'])
    def test_adjacent_phrase_is_distinct_from_identical_run(self):
        a,p=spans([1,2,1,2],-1);self.assertFalse(a);self.assertTrue(p)
        a,p=spans([1,1,1,1],-1);self.assertTrue(a);self.assertFalse(p)
    def test_long_span_sentence_cycle(self):
        m=metrics(list(map(ord,'One. Two. One.')),Tokenizer(),(),-1)
        self.assertTrue(m['R3']);self.assertFalse(m['R1']);self.assertTrue(m['R3_positions'])
    def test_same_and_different_commit_step(self):
        score={'ids':[4,4,5,5]}
        rows=[dict(forward=1,positions=[0,1,2],after=[4,4,5,-1]),dict(forward=2,positions=[3],after=[4,4,5,5])]
        t=temporal(score,rows,-1)
        self.assertTrue(t['adjacent_commit_pairs'][0]['same_step']);self.assertFalse(t['adjacent_commit_pairs'][1]['same_step']);self.assertEqual(t['first_repeat']['forward'],1)
    def test_unfinished_mask_prefix_no_sentence_fabrication(self):
        m=metrics([*map(ord,'A.'),-1,*map(ord,' A.')],Tokenizer(),(),-1)
        self.assertFalse(m['R3'])
    def test_first_repeat_excludes_post_eos_buffer(self):
        t=temporal({'ids':[4]},[dict(forward=1,positions=[0,2,3],after=[4,-2,7,7])],-1)
        self.assertIsNone(t['first_repeat']);self.assertEqual(t['adjacent_commit_pairs'],[])
if __name__=='__main__':unittest.main()
