"""Freeze development and untouched-for-parameter-selection test panels."""
import csv,hashlib,json,sys
from collections import Counter,defaultdict
from pathlib import Path
HERE=Path(__file__).resolve().parent
R=HERE.parent
sys.path.insert(0,str(R/'EXP13-A'))
from build import TOK, MASK, rows, aligned_annotations, signature
dev=json.loads((R/'EXP13-A2/frozen_panel.json').read_text())['cases']
dev_ids={r['image_id'] for r in dev}
test=set(json.loads((R/'EXP13-A/dataset_split.json').read_text())['test'])-dev_ids
paths={r['image_id']:r for r in rows(R/'EXP13-A/native_projection.jsonl.gz')}
more={r['image_id']:r for r in rows(R/'EXP7_EXP10_SEMANTIC/exp7/retrospective.jsonl')}
meta={r['image_id']:r for r in json.loads((R/'resource_changes/server22642_20261212/final_lexical_results/per_image.json').read_text())['block32_threshold_090']}
reviews={int(r['image_id']):r for r in csv.DictReader((R/'EXP4_EXP6_COCO100/output_review.csv').open())}
atoms=defaultdict(list)
for a in rows(R/'EXP4_EXP6_COCO100/atomic_mentions.jsonl'):atoms[a['image_id']].append(a)
facts={i:aligned_annotations(paths[i],atoms[i]) for i in test|dev_ids}
def choice(i):
    a=reviews[i]['category']
    if a=='A':return 'normal'
    if any(any(q['novelty']=='first' and q['visual_status']=='supported' for q in v) and
           any(q['novelty']=='repeat' and q['visual_status']=='supported' for q in v) for v in facts[i].values()):return 'mixed'
    return 'literal_R3' if meta[i]['R3'] else 'pure_semantic'
def order(i):
    return hashlib.sha256(f'EXP14P:20261218:{i}'.encode()).digest()
group=defaultdict(list)
for i in sorted(test,key=order):group[choice(i)].append(i)
priority={'normal':8,'literal_R3':7,'mixed':8,'pure_semantic':7}
chosen=[i for s,n in priority.items() for i in group[s][:n]]
chosen+=sorted(test-set(chosen),key=order)[:30-len(chosen)]
assert len(chosen)==30
def deletion(i):
    p=paths[i]; enc=TOK.encode(p['text'],add_special_tokens=False)
    if enc.ids!=p['ids']:return None
    for pos, aa in facts[i].items():
        if not aa or not all(x['novelty']=='repeat' and x['visual_status']=='supported' for x in aa):continue
        prior={x['fact'] for js,v in facts[i].items() if js[-1]<pos[0] for x in v if x['visual_status']=='supported'}
        if not {x['fact'] for x in aa}<=prior:continue
        lo=enc.offsets[pos[0]][0];hi=enc.offsets[pos[-1]][1]
        return dict(text=p['text'][:lo]+p['text'][hi:],deleted=p['text'][lo:hi],char_span=[lo,hi],
                    status='OFFLINE_REVIEW_CANDIDATE')
    return None
def block(i):
    p=paths[i]; w=more.get(i,{})
    if w.get('status')!='MEASURED' or w['visual']!='supported':return None
    target=w['positions'];ref=w['reference']
    for pos,aa in facts[i].items():
        if set(target)<=set(pos) and any(x['novelty']=='first' and x['visual_status']=='supported' for x in aa):return None
    state=[MASK]*256;used=Counter()
    for f in p['frames']:
        k=f['block'];t=f['t']
        active=[j for j in target if state[j]==MASK]
        ready=active and set(active)<=set(f['eligible']) and t<=w['t_target'] and t>w['t_reference']
        if ready and all(f['virtual'][j]==p['ids'][j] for j in target):
            return dict(frame=t,block=k,prior_block_forwards=used[k],target_span=target,reference_span=ref,
                        state_sha=hashlib.sha256(json.dumps(state,separators=(',',':')).encode()).hexdigest(),
                        focus=w['fact'],source_sha=p['sha'],active_writable=f['eligible'])
        used[k]+=1
        for j,v in f['writes']:state[j]=v
    return None
panel=[]
for i in list(sorted(dev_ids))+chosen:
    p=paths[i]
    panel.append(dict(image_id=i,split='dev' if i in dev_ids else 'test',stratum=choice(i),native=p['text'],ids=p['ids'],
        image_sha=p['image_sha'],source_sha=p['sha'],native_nfe=meta[i]['nfe'],native_latency_s=meta[i]['generation_seconds'],
        deletion=deletion(i),block=block(i),truth=[a for a in atoms[i] if a['visual_status'] in ('supported','necessary','contradicted')]))
(HERE/'frozen_panel.json').write_text(json.dumps(dict(cases=panel,seed='20261218',K=3),ensure_ascii=False,indent=2))
with (HERE/'selection.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['image_id','split','stratum','p2_frame','offline_delete'])
 for r in panel:w.writerow([r['image_id'],r['split'],r['stratum'],r['block']['frame'] if r['block'] else 'NOT_ELIGIBLE',bool(r['deletion'])])
print(Counter((r['split'],r['stratum']) for r in panel),Counter(r['split'] for r in panel if r['block']))
