import json,csv,hashlib
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

r=Path(__file__).resolve().parent
p=json.loads((r/'run_plan.json').read_text())
state=json.loads((r/'gpu_evidence/dispatch.json').read_text())
with (r/'pr6_generation_results.csv').open() as f: rows=list(csv.DictReader(f))
counts={k:sum(a['status']==k for a in rows) for k in set(a['status'] for a in rows)}
assert len(rows)==120 and len(p['cells'])==24
m=dict(status=state['status'],stages=dict(A='ARCHIVE_COMPLETE',B=state['status'],C='ARCHIVE_COMPLETE_GPU_OUTCOMES_PENDING_FINAL',D='NOT_RUN'),
   plan_sha256=hashlib.sha256((r/'run_plan.json').read_bytes()).hexdigest(),
   tokenizer_sha256=p['tokenizer_sha256'],source_lock=p['source_lock'],environment=p['environment'],
   settings=dict(seed=p['seed'],temperature=0,B_equals_L=True,gpu=0,existing_protection=True,
       configurations=[[128,32],[256,32],[256,64]],image_count=8,planned_runs=120,arms=p['arms']),
   progress=counts, dispatch=state, observed_cst=datetime.fromtimestamp(state['epoch'],ZoneInfo('Asia/Shanghai')).isoformat(),
   artifacts={})
items=sorted(x.name for x in r.glob('pr6_*') if x.name!='pr6_manifest.json')
items.extend(['run_plan.json','cpu_selector_audit.csv','archive_summary.json','policy.py','worker.py','gpu_evidence/results.sha256'])
for f in items:m['artifacts'][f]=hashlib.sha256((r/f).read_bytes()).hexdigest()
(r/'pr6_manifest.json').write_text(json.dumps(m,indent=2,ensure_ascii=False)+'\n')
print(m['stages'],m['progress'])
