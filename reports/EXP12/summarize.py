"""Export measured EXP12 rows and auditable lexical/readout tables."""
import csv,json,re,sys
from collections import Counter
from pathlib import Path
from difflib import SequenceMatcher
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'experiments/p4'))
from analyze_editing import content_metrics

def getrows(path):
    return [json.loads(l) for l in path.open() if l.strip()]
def output(name,rows):
    (HERE/name).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
def table(name,rows,cols):
    with (HERE/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(rows)
def r3_pairs(text):
    sig=[]
    for m in re.finditer(r'([^.!?。！？\n\r]+)([.!?。！？]+)',text):
        words=tuple(re.findall(r"[^\W_]+(?:['’\-][^\W_]+)*",m[1].casefold()))
        if len(words)>=4 and (len(m[2])<3 or set(m[2])!={'.'}):sig.append(words)
    return sum(c*(c-1)//2 for c in Counter(sig).values()) if len(sig)>=2 else None
def extract_changed(a,b):
    a=re.findall(r'[^.!?\n]+(?:[.!?]|$)',a)
    b=re.findall(r'[^.!?\n]+(?:[.!?]|$)',b)
    diff=SequenceMatcher(None,[s.strip() for s in a],[s.strip() for s in b],autojunk=False)
    return ' '.join(s.strip() for tag,_,_,lo,hi in diff.get_opcodes() if tag!='equal' for s in b[lo:hi])

cfg=json.loads((HERE/'experiment_config.json').read_text())
cases={c['image_id']:c for c in cfg['candidates']}
span=getrows(Path(sys.argv[1])) if len(sys.argv)>1 else []
visual=getrows(Path(sys.argv[2])) if len(sys.argv)>2 else []
context=[]
for r in span:
    if r.get('arm')=='B':
        context.extend(dict(r,context_arm=arm,shared_result='Span B',nfe=0) for arm in ('A','C'))
    if r.get('arm')=='E':context.append(dict(r,context_arm='B'))
    if r.get('arm')=='Oracle':context.append(dict(r,context_arm='D'))
output('reconstruction_results.jsonl',[r for r in span if r.get('stage')!='context'])
output('visual_counterfactual_results.jsonl',visual)
output('context_intervention_results.jsonl',context)
reviews={}
if (HERE/'review.tsv').exists():
    for row in csv.DictReader((HERE/'review.tsv').open(),delimiter='\t'):
        reviews[(int(row['image_id']),row['stage'],row['arm'],row['condition'])]=row
fields=['image_id','stage','arm','condition','status','nfe','logical_nfe','budget','commits','mask_count','span_complete',
        'full_complete','id_recovery_n','id_recovery_den','revoked_recovered_n','revoked_recovery_den','R1','R2','R3','R3_pairs','fact','novelty','semantic_repeat',
        'grounded','task_correctness','language_quality','note','latency','peak_reserved_mib','prefill_count']
metrics=[];queue=[]
native = {r['image_id']:r['raw_ids'] for r in span if r.get('arm')=='A' and 'raw_ids' in r}
for r in span+visual:
    c=cases[r['image_id']]
    cond=r.get('condition','Real')
    ident=dict(image_id=r['image_id'],stage=r['stage'],arm=r.get('arm',''),condition=cond,status=r['status'])
    mark=reviews.get((r['image_id'],r['stage'],r.get('arm',''),cond),{})
    lex=content_metrics(r['text']) if r.get('full_complete') else {}
    metrics.append({key:ident.get(key,mark.get(key,lex.get(key,r.get(key)))) for key in fields})
    if r.get('full_complete'):
        pairs=r3_pairs(r['text'])
        metrics[-1]['R3_pairs']=pairs
        metrics[-1]['R3']=None if pairs is None else bool(pairs)
    if 'revoked' in r and ident['image_id'] in native:
        forced=set(r['forced'][0]) if r.get('forced') else set()
        revoked=set(r['revoked'])-forced
        metrics[-1]['revoked_recovery_den']=len(revoked)
        metrics[-1]['revoked_recovered_n']=sum(j<r['eot'] and r['raw_ids'][j]==native[ident['image_id']][j] for j in revoked)
    if 'text' in r:
        queue.append(dict(**ident,expected=c['expected'],old_sentence=c['sentence'],target=r['target_text'],
                          changed_sentences=extract_changed(c['native_text'],r['text']),full_text=r['text'],
                          independent_review='PENDING',assistant_review='YES' if mark else 'PENDING'))
cols=['image_id','stage','arm','condition','status','expected','old_sentence','target','changed_sentences','full_text','independent_review','assistant_review']
table('metrics.csv',metrics,fields);table('review_queue.csv',queue,cols)
