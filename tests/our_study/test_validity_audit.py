import unittest
from experiments.our_study.validity_audit import code_checks,output_checks


class ValidityDiagnostics(unittest.TestCase):
    def test_parse_is_not_execution(self):
        x=code_checks('```python\ndef f():\n    raise RuntimeError("must not run")\n```')
        self.assertTrue(x['parseable']);self.assertTrue(x['nontrivial_function_body'])

    def test_placeholders_and_incomplete_fence_separate(self):
        x=code_checks('```python\ndef f():\n    """docs"""\n    pass')
        self.assertTrue(x['parseable']);self.assertFalse(x['fence_closed']);self.assertFalse(x['nontrivial_function_body'])
        self.assertFalse(code_checks('def f(')['parseable'])

    def test_original_metrics_not_modified(self):
        row={'text':'It seems your message is incomplete.\n\n\n\n\n\n','effective_token_length':128,'task':'summary'}
        d=output_checks(row,128);self.assertTrue(d['cap_reached']);self.assertTrue(d['clarification_phrase']);self.assertTrue(d['excess_blank_lines'])
        self.assertEqual(row['effective_token_length'],128)


if __name__=='__main__':unittest.main()
