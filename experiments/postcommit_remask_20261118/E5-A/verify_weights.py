"""Verify pinned model bytes and the view actually used by the builder."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path('/root/likeda')
MODELS = {'LLaDA-V': ROOT/'Models/LLaDA-V',
          'siglip2-so400m-patch14-384': ROOT/'Models/siglip2-so400m-patch14-384'}
MODEL_VIEW = ROOT/'runtime_20261108/lladav_runview/paper_model'

def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

spec = json.load(sys.stdin)
verified = []
for row in spec:
    path = MODELS[row['model']]/row['name']
    assert path.stat().st_size == row['size'] and sha(path) == row['sha256'], path
    view = MODEL_VIEW/row['name']
    if row['model'] == 'LLaDA-V':
        if row['name'] == 'config.json':
            canonical = json.loads(path.read_text())
            actual = json.loads(view.read_text())
            assert Path(actual.pop('mm_vision_tower')).resolve() == MODELS['siglip2-so400m-patch14-384'].resolve()
            canonical.pop('mm_vision_tower')
            assert canonical == actual
        elif view.resolve() != path.resolve():
            assert sha(view) == row['sha256'], view
    verified.append(dict(row, path=str(path), resolved=str(path.resolve())))

print(json.dumps(dict(verified=verified, model_view=str(MODEL_VIEW),
                      model_view_config_sha256=sha(MODEL_VIEW/'config.json'))))
