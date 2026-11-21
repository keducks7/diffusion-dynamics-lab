import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from experiments.our_study.run_controls22938 import validate_config,mask_rename,observe_forward,completed_observation_ids
from experiments.our_study.p1.runtime import gpu_guard

ROOT=Path(__file__).resolve().parents[2]
class ControlTests(TestCase):
    def test_resume_counts_only_unique_exact_observations(self):
        c={'name':'a','gen_length':128};p=[{'id':'p','prompt':'same'}]
        r={'phase':'observation','condition':'a','status':'complete','generation':{'gen_length':128},'id':'p','prompt':'same'}
        self.assertEqual(completed_observation_ids([r],c,p),{'p'})
        verify={**r,'phase':'verify'}
        self.assertEqual(completed_observation_ids([verify],c,p),set())
        with self.assertRaises(RuntimeError):completed_observation_ids([r,r],c,p)
    def test_resume_refuses_changed_prompt_or_generation(self):
        c={'name':'a','gen_length':128};p=[{'id':'p','prompt':'same'}]
        r={'phase':'observation','condition':'a','status':'complete','generation':{'gen_length':64},'id':'p','prompt':'same'}
        with self.assertRaises(RuntimeError):completed_observation_ids([r],c,p)
        r['generation']={'gen_length':128};r['prompt']='different'
        with self.assertRaises(RuntimeError):completed_observation_ids([r],c,p)
    def test_only_declared_mini_editing_factor_changes(self):
        c=validate_config(json.loads((ROOT/'configs/our_study/controls22938/mini_editing.json').read_text()))
        a,b=c['conditions'];a={k:v for k,v in a.items() if k not in ['name','editing_threshold']};b={k:v for k,v in b.items() if k not in ['name','editing_threshold']}
        self.assertEqual(a,b)
        c['conditions'][0]['threshold']=.7
        with self.assertRaises(AssertionError):validate_config(c)
    def test_dense_grid_matched_within_environment(self):
        c=validate_config(json.loads((ROOT/'configs/our_study/controls22938/llada_blocks.json').read_text()))
        self.assertEqual({(x['block_length'],x['steps']) for x in c['conditions']},{(32,32),(128,32),(32,128),(128,128)})
    def test_explicit_device_binding_refuses_wrong_physical_index(self):
        c=json.loads((ROOT/'configs/our_study/controls22938/mini_editing.json').read_text())
        with patch.dict('os.environ',{'CUDA_VISIBLE_DEVICES':c['gpu_uuid']}):
            with patch('subprocess.check_output',side_effect=['2, 0, 0\n','']):gpu_guard(c)
            with patch('subprocess.check_output',return_value='3, 0, 0\n'):
                with self.assertRaises(RuntimeError):gpu_guard(c)
    def test_keyword_rename_preserves_objects(self):
        def native(config,input_embeds,attention_mask):return input_embeds,attention_mask
        fake=SimpleNamespace(create_bidirectional_mask=native)
        cls=type('Fake',(),{'__module__':'controls_fake_module'})
        with patch.dict(sys.modules,{'controls_fake_module':fake}):
            self.assertTrue(mask_rename(cls)['adapted']);emb=object();mask=object()
            a,b=fake.create_bidirectional_mask(config=None,inputs_embeds=emb,attention_mask=mask)
            self.assertIs(a,emb);self.assertIs(b,mask)
    def test_direct_forward_observer_rejects_cache_and_preserves_output(self):
        class Fake:
            def forward(self,input_ids,use_cache=None,past_key_values=None):return SimpleNamespace(logits=13,past_key_values=None)
        m=Fake();original,observed,trace=observe_forward(m);ids=SimpleNamespace(shape=(1,128))
        self.assertEqual(m.forward(ids).logits,original(ids).logits);self.assertEqual(len(trace),1)
        with self.assertRaises(RuntimeError):m.forward(ids,use_cache=True)
