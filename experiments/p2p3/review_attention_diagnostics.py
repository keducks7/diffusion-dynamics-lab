"""Reassess saved smoke outputs without changing generated text or original gates."""
import json
from pathlib import Path
from common import sha, write
from mini21_attention_diagnostic import accepted

p = Path('/root/lkd/dLLM-dVLM-Phenomena/outputs/p3/attention_diagnostics')
for gate in sorted(p.glob('*/io_gate.json')):
    d = json.loads(gate.read_text())
    rows = [dict(id=x['id'], original_passed=x['passed'], passed=accepted(x,x['text']),
        ids_equal=x['ids_equal'], nfe_equal=x['nfe_equal']) for x in d['samples']]
    write(gate.parent/'evaluation_review.json', dict(final=d.get('final',False), samples=rows,
        evaluator_sha256=sha(str(Path(__file__).with_name('mini21_attention_diagnostic.py'))),
        note='Correct QA word boundaries: a sentence-ending period after Paris is allowed. Raw gates and outputs unchanged. Arithmetic/code checks are smoke quality criteria, not a garbling detector or formal semantic assessment.'))
    print(gate.parent.name, 'final', d.get('final',False), 'reviewed', sum(x['passed'] for x in rows), '/',len(rows))
