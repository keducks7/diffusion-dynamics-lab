"""Freeze the existing verified LLaVA-Bench questions and original images."""
import hashlib
import json
from collections import Counter
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parent
source = root / 'resource_changes/visual_prefix_20261117/llavabench_verified_source'
verified = {r['path']:r for r in json.loads((source/'verified.json').read_text())}
rows = [json.loads(line) for line in (source/'questions.jsonl').read_text().splitlines()]
assert len(rows)==len({row['question_id'] for row in rows})==60
assert len({row['image'] for row in rows})==24
assert Counter(r['category'] for r in rows)=={'conv':17,'complex':28,'detail':15}
for key in ['questions.jsonl','answers_gpt4.jsonl','context.jsonl'] + sorted({f"images/{r['image']}" for r in rows}):
    blob = (source/key).read_bytes()
    assert len(blob)==verified[key]['bytes']
    assert hashlib.sha256(blob).hexdigest()==verified[key]['sha256']
model = json.loads((root/'EXP25-B/manifest.json').read_text())
panel = [dict(question_id=r['question_id'],image=r['image'],category=r['category'],
              image_sha256=verified[f"images/{r['image']}"]['sha256'],prompt=r['text'],
              conv_template='llava_llada') for r in rows]
manifest = dict(experiment='EXP33',dataset='LLaVA-Bench In-the-Wild',config='C6',
                L=256,B=32,S=256,tau=.90,temperature=0,cache=False,
                model_revision_sha256=model['native_model_revision_sha256'],
                tokenizer_sha256=model['tokenizer_sha256'],questions_sha256=verified['questions.jsonl']['sha256'],
                source=json.loads((source/'source_metadata.json').read_text()),panel=panel)
(here/'frozen_panel.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
