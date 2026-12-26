"""Offline prefix/whole-sentence comparisons with no model calls."""
import csv,json,re
from pathlib import Path
from tokenizers import Tokenizer
ROOT=Path.cwd();HERE=Path(__file__).resolve().parent
cfg=json.loads((HERE/'experiment_config.json').read_text())
tok=Tokenizer.from_file(str(ROOT/'profile/paper_model/tokenizer.json'))
manual={int(r['image_id']):r for r in csv.DictReader((HERE/'controls.tsv').open(),delimiter='\t')}
def normalize(s):return tuple(re.findall(r"[^\W_]+",s.casefold()))
records=[]
for c in cfg['candidates']:
    v=manual[c['image_id']]
    enc=tok.encode(c['native_text'],add_special_tokens=False)
    scope=c['positions']['D']
    lo,hi=enc.offsets[scope[0]][0],enc.offsets[scope[-1]][1]
    original=c['native_text'][lo:hi]
    lead=re.match(r'\s*',original).group()
    revised=c['native_text'][:lo]+lead+v['alternative_sentence']+c['native_text'][hi:]
    candidate=tok.encode(revised,add_special_tokens=False).ids
    replacement_n=len(candidate)-len(enc.ids)+len(scope)
    stable_left=candidate[:scope[0]]==enc.ids[:scope[0]]
    stable_right=candidate[scope[0]+replacement_n:]==enc.ids[scope[-1]+1:]
    same_len=stable_left and stable_right and replacement_n==len(scope)
    identical=normalize(c['reference_quote'])==normalize(c['sentence'])
    record=dict(image_id=c['image_id'],frame=c['frame'],D_budget=len(scope),replacement_tokens=replacement_n,
                alternative_sentence=v['alternative_sentence'],probe_phrase=lead+v['alternative_sentence'],
                status='SAME_GRID_HUMAN_WITNESS' if same_len else 'NOT_SAME_GRID',
                minimal_repair='DELETE_EXACT_DUPLICATE_OFFLINE' if identical else 'BLOCKED_NO_EXACT_DUPLICATE',
                minimal_repair_text=c['native_text'][:lo]+c['native_text'][hi:] if identical else None,
                candidate_preserves_outside=stable_left and stable_right,
                full_witness=revised if same_len else None,oracle=None)
    if same_len:
        if sum(1 for x in re.finditer(r'\b'+re.escape(v['anchor_term'])+r'\b',revised,re.I))>=1:
            reb=tok.encode(revised,add_special_tokens=False)
            marks=[m for m in re.finditer(r'\b'+re.escape(v['anchor_term'])+r'\b',revised,re.I) if lo<=m.start()<lo+len(lead+v['alternative_sentence'])]
            if len(marks)==1:
                span=[j for j,(x,y) in enumerate(reb.offsets) if x<y and x<marks[0].end() and y>marks[0].start()]
                if 0<len(span)<=3 and all(j in c['positions']['B'] for j in span):
                    record['oracle']={'positions':span,'ids':[candidate[j] for j in span],'scope':'B'}
                elif 0<len(span)<=3 and all(j in scope for j in span):
                    record['oracle']={'positions':span,'ids':[candidate[j] for j in span],'scope':'D'}
    if v['occlusion_box']:record['occlusion_box']=json.loads(v['occlusion_box'])
    if v['donor']:record.update(donor=int(v['donor']),donor_reason=v['donor_reason'])
    records.append(record)
with (HERE/'extra_controls.jsonl').open('w') as f:
    for r in records:f.write(json.dumps(r,ensure_ascii=False)+'\n')
for r in records:print(r['image_id'],r['D_budget'],r['replacement_tokens'],r['status'],r['minimal_repair'],r['oracle'])
