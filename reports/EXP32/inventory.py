"""Index archived CoTA-family runs without pooling snapshots or datasets."""
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNS = ROOT / 'server22938_backup_20261107'
REPORTS = ROOT / 'reports'
OUT = []
EXACT = {}

def rel(path):
    return str(path.relative_to(ROOT))

def csv_write(name, data):
    fields = list(dict.fromkeys(k for row in data for k in row))
    with (HERE / name).open('w', newline='') as f:
        w=csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(data)

def append(**row):
    OUT.append(row)

for base in (RUNS / 'payload/cota-22938/results', *sorted((RUNS/'increments').glob('*/payload/cota-22938/results'))):
    for path in sorted(base.rglob('outputs.jsonl')):
        meta = path.with_name('run_meta.json')
        if not meta.exists():
            continue
        m = json.loads(meta.read_text())
        p = m.get('protocol', {})
        r = path.relative_to(base)
        if r.parts[0]=='results':
            r=Path(*r.parts[1:])
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        key = (r.parent.as_posix(), digest)
        if key in EXACT:
            EXACT[key]['duplicate_copies'] += 1
            continue
        malformed = 0
        valid = []
        for line in raw.splitlines():
            try:
                valid.append(json.loads(line))
            except json.JSONDecodeError:
                malformed += 1
        count = len(valid)
        ns = m.get('images_spec') or {}
        total = ns.get('n')
        if total and ns.get('limit'):
            total = min(total, ns['limit'])
        status = ('NO_RECORDS' if not count else 'COMPLETE' if count == total and not malformed
                  else 'PARTIAL' if total else 'EXPECTED_COUNT_UNKNOWN')
        row = dict(series='22938 legacy release',dataset='COCO caption reproduction',task='caption',
                   condition=r.parent.as_posix(),method=m.get('mode'),n_records=count,expected=total,status=status,
                   model=m.get('model'),L=p.get('gen_length'),B=p.get('block_length'),S=p.get('steps'),
                   Threshold=p.get('threshold'),temperature=p.get('temperature'),prompt=p.get('prompt'),
                   cache=json.dumps(m.get('cache_config')),ctae=json.dumps(m.get('ctae')),
                   ctev=json.dumps(m.get('ctev')),malformed=malformed,duplicate_copies=0,
                   output=rel(path),output_sha256=digest,config=rel(meta),task_score='NO_TASK_SCORE',
                   traces='NOT_SAVED_WITH_EXPORT')
        EXACT[key] = row
        OUT.append(row)

base=RUNS/'payload/dLLM-dVLM-Phenomena/outputs/p2'
for run in sorted(base.glob('n*/*/complete.json')):
    p=run.parent
    complete=json.loads(run.read_text())
    src=p/'native'/'outputs.jsonl'
    meta=src.with_name('run_meta.json')
    m=json.loads(meta.read_text())
    config=m['protocol']
    output=[]
    with src.open() as f:
        for line in f:
            output.append(json.loads(line))
    n=len(output)
    assert n == complete['n']
    trace_count=len(list((p/'traces').glob('*.json')))
    append(series='P2 fixed COCO',dataset='COCO seed42 subset',task='caption',
           condition=f'{p.parent.name}/{p.name}',method=complete['method'],n_records=n,expected=complete['n'],
           status='COMPLETE',model=m.get('model'),L=config['gen_length'],B=config['block_length'],S=config['steps'],
           Threshold=config.get('threshold'),temperature=0,cache=json.dumps(m.get('cache_config')),
           ctae=json.dumps(m.get('ctae')),ctev=json.dumps(m.get('ctev')),prompt=config.get('prompt'),
           output=rel(src),config=rel(meta),traces=f'{trace_count}/{n} local raw trace files',task_score='NO_TASK_SCORE')

for length in (64,128,512):
    source=REPORTS/f'cotapp_lengths_20261115/L{length}_analysis.json'
    for row in json.loads(source.read_text())['results']:
        method=row['arm']
        append(series='fresh fixed final500', dataset='COCO final500',task='caption',condition=f'{method}/L{length}',
               method=method,n_records=row['n_samples'],expected=500,status='COMPLETE_SAVED_ANALYSIS',
               model='GSAI-ML/LLaDA-V',L=length,B=length,S=length,Threshold=1,temperature=0,
               cache='None' if method=='Vanilla' else 'dLLM-Cache 25/7/0.25',prompt='Please describe the image in detail.',
               output='See historical provenance and per-condition hosts',config=rel(source),
               traces='Historical native/NFE checks, full traces not assumed from aggregate',task_score='REPRESENTATIVE_REVIEW_ONLY',
               ARR_percent=row['ARR_mean_pct'],SRR_percent=row['SRR']*100)

for method in ('Vanilla','Cache','CoTA++'):
    for steps in (32,128):
        append(series='P4-A scoped 6 new conditions',dataset='COCO P2 fixed100',task='caption',
               condition=f'{method}/B32/S{steps}',method=method,n_records=100,expected=100,
               status='COMPLETE_HISTORICAL_AUDIT',model='GSAI-ML/LLaDA-V',L=128,B=32,S=steps,Threshold=1,
               temperature=0,cache='None' if method=='Vanilla' else 'dLLM-Cache 25/7/0.25',
               task_score='NO_TASK_SCORE',config='reports/P4_MECHANISM_DIAGNOSIS.md',
               output='See historical configuration and path evidence',traces='Verified historical traces, local availability varies')

for folder,task,n,length in [('scienceqa','visual MCQ with explanation',500,256),('llavabench','conversation, complex reasoning, description',60,512)]:
    for cond in ['full_nocache','full_prefix','block32_nocache','block32_prefix']:
        f=REPORTS/f'resource_changes/visual_prefix_20261117/heartbeats/1795007131/analysis/{folder}_{cond}_responses.jsonl'
        append(series='visual prefix',dataset=folder,task=task,condition=cond,
               method='Fixed-quota unmodified selection' if cond.endswith('nocache') else 'Custom Prefix KV',
               model='GSAI-ML/LLaDA-V',n_records=n,expected=n,status='COMPLETE',L=length,
               B=length if cond.startswith('full') else 32,S=length,Threshold='DISABLED',temperature=0,
               cache='None' if cond.endswith('nocache') else 'Prefix KV refresh 32, no dual, prefix/current visible',
               prompt='Per-question prompt + /think + terminal Answer: X' if folder=='scienceqa' else 'Original question + image',
               output=rel(f),config='experiments/visual_prefix_20261117/protocol.json',
               traces='Historical trace SHA map in matching audit.json; sample rechecked from 22647',
               task_score='OFFLINE_OPTION_EM' if folder=='scienceqa' else 'OFFICIAL_JUDGE_MISSING')
    for cond in ('block32_nocache','block32_prefix'):
        completed=folder=='llavabench' or cond=='block32_prefix'
        append(series='visual suffix',dataset=folder,task=task,condition=cond,
               method='Fixed-quota unmodified selection' if cond.endswith('nocache') else 'Custom Prefix KV',
               model='GSAI-ML/LLaDA-V',n_records=n if completed else None,expected=n,
               status='SUMMARY_ONLY_AT_LAST_SNAPSHOT' if completed else 'STARTED_FINAL_COUNT_UNVERIFIED',
               L=length,B=32,S=length,Threshold='DISABLED',temperature=0,
               cache='None' if cond.endswith('nocache') else 'Prefix KV refresh 32; full future MASK visible',
               output='PER_ITEM_ARCHIVE_NOT_RECOVERED',config='experiments/visual_suffix_20261119/progress_snapshot.json',
               traces='Audit historically reported for completed conditions; raw files not rechecked',
               task_score='MISSING')

for cond in ('full_nocache','full_prefix','block32_nocache','block32_prefix'):
    append(series='MathVista historical prototype',dataset='MathVista testmini',task='visual math/CoT',condition=cond,
           method='Custom prefix experiment',model='GSAI-ML/LLaDA-V',n_records=0,expected=1000,
           status='NOT_RUN',L=256,B=256 if cond.startswith('full') else 32,S=256,Threshold='DISABLED',
           temperature=0,cache='None' if cond.endswith('nocache') else 'Prefix KV',
           config='reports/MATHVISTA_BLOCK_PREFIX_EXPERIMENT_2026-11-17.md',
           output='NONE',traces='NONE',task_score='NONE')

e5=ROOT/'experiments/postcommit_remask_20261118/E5-A-block-full-suffix'
for method in json.loads((e5/'summary.json').read_text())['eos']:
    append(series='E5-A attention',dataset='COCO fixed 7',task='caption',condition=method,
           method=method,n_records=7,expected=7,status='COMPLETE_HISTORICAL_AUDIT',
           model='GSAI-ML/LLaDA-V',L=128,B=32,S=32,Threshold='DISABLED',temperature=0,
           cache=method,output=rel(e5/'evidence'),config=rel(e5/'report.md'),
           traces='Archived output and attention probes',task_score='NO_TASK_SCORE')

for arm, threshold in [('C6',.90),('C7',.80)]:
    summary=REPORTS/f'EXP25-A/evidence/exp24/{arm}-results/summary.json'
    source=json.loads(summary.read_text())
    append(series='EXP24 with original CoTA++ list',dataset='COCO final500',task='caption',
           condition=arm,method='Native threshold',n_records=source['complete'],expected=500,
           status='COMPLETE',model='GSAI-ML/LLaDA-V',L=256,B=32,S=256,Threshold=threshold,
           temperature=0,cache='None',output='reports/EXP25-B/evidence/native_archive',
           config=rel(summary),prompt='See EXP24 frozen protocol',traces='Full native trajectories archived',
           task_score='DESCRIPTION_FACT_REVIEW_SEPARATE')

csv_write('historical_run_inventory.csv', OUT)
print(f'{len(OUT)} run records, with {sum(r["duplicate_copies"] for r in EXACT.values())} identical archive copies collapsed.')
