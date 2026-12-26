"""Read-only structural eligibility scan of the prior fact-aligned semantic panel."""
from pathlib import Path
import csv,json,re,sys,hashlib
from collections import defaultdict,Counter
from tokenizers import Tokenizer
ROOT=Path.cwd()
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'checkout/experiments/postcommit_remask_20261118/DVLM-Repetition'))
from records import MASK,EOT,read,validate_path,sha,rows
W=read(ROOT/'profile/weight_verification.json')
M=read(ROOT/'run100/manifest.json')
V=read(ROOT/'run100/model_revision.json')
T=ROOT/'profile/paper_model/tokenizer.json'
assert sha(T)==V['tokenizer_sha256']
assert sha(ROOT/'run100/model_revision.json')==M['model_revision_sha256']
assert W['revisions']==V['revisions']
tok=Tokenizer.from_file(str(T))
metadata={r['image_id']:r for r in read(ROOT/'summaries_20261212/per_image.json')['block32_threshold_090']}
images={x['image_id']:x for x in M['panel']}
raw_facts=defaultdict(dict)
for f in read(HERE/'witness_facts.json'):
    raw_facts[f['image_id']][f['role']]=f
report=[]
passed=[]
def interval(enc,text,start,end):
    indexes=[j for j,(x,y) in enumerate(enc.offsets) if x<y and x<end and y>start]
    if not indexes:return []
    if text[enc.offsets[indexes[0]][0]:start].strip() or text[end:enc.offsets[indexes[-1]][1]].strip():return []
    return indexes
for image, fact in sorted(raw_facts.items()):
    ref,tgt=fact['first'],fact['repeat']
    record=metadata[image]
    p=ROOT/'run100/groups/block32_threshold_090/measured'/(record['path']+'.json.gz')
    assert sha(p)==record['record_sha256']
    r=validate_path(read(p));body=r['text'];enc=tok.encode(body,add_special_tokens=False)
    assert sha(ROOT/'images'/images[image]['image'])==r['image_sha256']==images[image]['image_sha256']
    rp,bp=ref['positions'],tgt['positions']
    base=dict(image_id=image,reference_quote=ref['quote'],target_quote=tgt['quote'],source_path=str(p),trace_sha=sha(p),image_sha=r['image_sha256'])
    if not rp or not bp or enc.ids!=r['ids']:
        report.append(dict(base,status='TOKEN_ALIGNMENT_MISSING'));continue
    a,b=tgt['start'],tgt['end']
    sentences=[m for m in re.finditer(r'[^.!?。！？\n\r]+[.!?。！？]+',body) if m.start()<=a and b<=m.end()]
    if len(sentences)!=1:
        report.append(dict(base,status='NO_CLOSED_SENTENCE'));continue
    sentence=sentences[0]
    dp=interval(enc,body,sentence.start(),sentence.end())
    if not dp:
        report.append(dict(base,status='SENTENCE_BOUNDARY_INVALID'));continue
    if dp[0]//32!=dp[-1]//32:
        report.append(dict(base,status='SENTENCE_CROSSES_BLOCK',sentence=sentence.group()));continue
    words=[(m.start()+sentence.start(),m.end()+sentence.start()) for m in re.finditer(r"[^\W_]+(?:['’\-][^\W_]+)*",sentence.group())]
    left=[x for x,y in words if y<=a]; right=[y for x,y in words if x>=b]
    # Freeze one neighboring complete word on either side when available.
    cp=interval(enc,body,left[-1] if left else a,right[0] if right else b)
    if not cp or not (set(bp)<set(cp)<set(dp)):
        report.append(dict(base,status='NOMINAL_SPANS_NOT_DISTINCT',sentence=sentence.group()));continue
    if set(rp)&set(dp):
        report.append(dict(base,status='REFERENCE_OVERLAPS_TARGET',sentence=sentence.group()));continue
    block=(dp[0]//32)*32
    frames=[(idx,f) for idx,f in enumerate(r['trace']) if f['block_start']==block]
    found=False
    for used,(idx,frame) in enumerate(frames):
        state=frame['before'];stop=state.index(EOT) if EOT in state else len(state)
        if dp[-1]>=stop or any(state[j]!=r['ids'][j] for j in rp):continue
        sets={arm:[j for j in pos if state[j]!=MASK] for arm,pos in [('B',bp),('C',cp),('D',dp)]}
        if not (sets['B'] and set(sets['B'])<set(sets['C'])<set(sets['D'])):continue
        if any(state[j]==EOT for j in dp):continue
        masks=state[block:min(stop,block+32)].count(MASK)
        # Even one legal write per round can fit the expanded load of D.
        if masks+len(sets['D'])>32-used:continue
        contextual=[j for j in rp if state[j]!=MASK]
        found=True
        candidate=dict(base,status='STRUCTURAL_ELIGIBLE_QA_PENDING',frame=idx+1,frame_index=idx,block_start=block,
            block_end=block+32,active_masks=masks,used_in_active_block=used,block_budget=32-used,
            remaining_nfe=(256-block)-used,archive_remaining_nfe=r['nfe']-idx,new_D_masks=len(sets['D']),
            span_caps={key:len(pos) for key,pos in [('B',bp),('C',cp),('D',dp)]},positions={'B':bp,'C':cp,'D':dp},
            remasked=sets,reference_positions=contextual,sentence=sentence.group(),target_fact=ref['meaning'],
            state_sha=hashlib.sha256(json.dumps(state,separators=(',',':')).encode()).hexdigest(),
            before=state,real_before=tok.decode(state,skip_special_tokens=False),native_text=body,geometry=r['geometry'],
            image_row=images[image])
        passed.append(candidate)
        report.append({k:v for k,v in candidate.items() if k not in ('before','real_before','native_text','image_row','geometry')})
        break
    if not found:report.append(dict(base,status='NO_STATE_WITH_NESTED_WRITES_AND_SUFFICIENT_BUDGET',sentence=sentence.group()))
cols=list(dict.fromkeys(k for r in report for k in r))
with (HERE/'sample_selection.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(report)
(HERE/'structural_candidates.json').write_text(json.dumps(passed,indent=1,ensure_ascii=False))
print(Counter(r['status'] for r in report))
for c in passed:print(c['image_id'],c['frame'],c['block_start'],c['block_budget'],c['active_masks'],c['new_D_masks'],c['sentence'])
