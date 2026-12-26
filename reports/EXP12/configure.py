import csv,json
from pathlib import Path
from hashlib import sha256
P=Path(__file__).resolve().parent
R=Path.cwd()
candidates=json.loads((P/'expanded_candidates.json').read_text())
qs={int(r['image_id']):r for r in csv.DictReader((P/'questions.tsv').open(),delimiter='\t')}
assert len(candidates)==14 and set(qs)=={c['image_id'] for c in candidates}
for c in candidates:
    c.update({k:v for k,v in qs[c['image_id']].items() if k!='image_id'})
d=dict(config='L256/B32 nominal S256 threshold .90 temperature 0 seed 0',span_rule='B shared fact fragment, C with one adjacent complete word each side, D closed sentence',
       remaining_budget='Native nominal per-block unspent slots, with the same nominal remaining all-block ceiling across arms. No dummy steps.',
       qa='Original image, independent answer-blind question, L32/B32/S32 temperature 0; assistant checks full stated target.',
       suppression='Mask embeddings at the preexisting reference positions on every model call without changing the frozen token state or write eligibility.',
       weight_receipt_sha256=sha256((R/'profile/weight_verification.json').read_bytes()).hexdigest(),
       model_revision=json.loads((R/'run100/model_revision.json').read_text()),candidates=candidates)
(P/'experiment_config.json').write_text(json.dumps(d,indent=2,ensure_ascii=False))
