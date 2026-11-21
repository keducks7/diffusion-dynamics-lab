import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
from experiments.our_study.report_budget100 import zero_upper,summarize,paired
from experiments.our_study.run_budget100 import classify

class Budget100Tests(TestCase):
    def test_gpu1_binding_preserves_protocol_and_rejects_wrong_physical_gpu(self):
        from experiments.our_study.p1.runtime import gpu_guard
        root=Path(__file__).resolve().parents[2]
        a=json.loads((root/'configs/our_study/budget100.json').read_text())
        b=json.loads((root/'configs/our_study/budget100_gpu1.json').read_text())
        self.assertEqual({k:v for k,v in a.items() if k not in ['gpu_index','gpu_uuid']},
                         {k:v for k,v in b.items() if k not in ['gpu_index','gpu_uuid']})
        with patch.dict('os.environ',{'CUDA_VISIBLE_DEVICES':b['gpu_uuid']}):
            with patch('subprocess.check_output',side_effect=['1, 0, 0\n','']):gpu_guard(b)
            with patch('subprocess.check_output',return_value='0, 0, 0\n'):
                with self.assertRaises(RuntimeError):gpu_guard(b)
    def test_zero_repeat_is_not_proof_of_zero_population_rate(self):
        self.assertAlmostEqual(zero_upper(100),0.029513,places=5)
        self.assertGreater(zero_upper(10),zero_upper(100))
        self.assertIsNone(zero_upper(0))
    def test_missing_or_empty_condition_is_not_zero_repetition(self):
        s=summarize([])
        self.assertEqual(s['planned_n'],100)
        self.assertEqual(s['analyzable_n'],0)
        self.assertIsNone(s['analyzable_statistics'])
        self.assertIsNone(s['zero_repeat_one_sided_upper95']['word_level'])
    def test_refusal_and_invalid_do_not_count_as_quality_success(self):
        r={'status':'complete','content_valid':False,'refusal_heuristic':True,'id':'a','word_level':{'arr':0},'token_level':{'arr':0}}
        p=paired([r],[r],'word_level')
        self.assertEqual(p['overlap_n'],1)
        self.assertEqual(p['both_analyzable_n'],0)
        self.assertTrue(classify("I'm sorry, but I can't assist with that request."))
    def test_fixed_grid_is_legal_and_threshold_is_single_factor(self):
        root=Path(__file__).resolve().parents[2];c=json.loads((root/'configs/our_study/budget100.json').read_text())
        self.assertEqual(c['steps'],[32,64,128]);self.assertEqual(c['mini_thresholds'],[.7,.9,.95])
        self.assertEqual(c['fixed_generation']['block_length'],32)
        for s in c['steps']:self.assertEqual(s%4,0);self.assertLessEqual(s,128)
        self.assertEqual(c['models']['llada21']['editing_threshold'],.5)
