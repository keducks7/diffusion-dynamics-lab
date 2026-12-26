"""Verify and materialize EXP16 reused controls and the equal-grid Oracle editing baseline."""
import hashlib
import json
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
R=HERE.parent
sys.path.insert(0,str(R/'EXP13-A'))
from build import TOK
sys.path.insert(0,str(R/'EXP16'))
def load(path):return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
panel=json.loads((HERE/'frozen_dev.json').read_text())['cases']
old_conditions=json.loads((R/'EXP15/c_frozen_conditions.json').read_text())['conditions']
qa={r['image_id']:r for r in load(R/'EXP12/evidence/qa/qa_results.jsonl')}
controls={r['image_id']:r for r in load(R/'EXP12/extra_controls.jsonl')}
free={r['image_id']:r for r in load(R/'EXP15/evidence/B_results.jsonl') if r['arm']=='A'}
continuation={(r['image_id'],r['arm']):r for r in load(R/'EXP15/evidence/C_results.jsonl')}
result=[]
for c in panel:
    i=c['image_id']
    image=R/'EXP4_EXP6_COCO100/images'/c['image_row']['image']
    assert hashlib.sha256(image.read_bytes()).hexdigest()==c['image_sha']
    assert qa[i]['nfe']==32 and len(free[i]['ids'])==255
    lo,hi=c['native_span_chars']; pos=c['positions']['D']
    known=controls[i]
    assert known['status']=='SAME_GRID_HUMAN_WITNESS'
    replacement=c['prefix']+known['probe_phrase']+c['suffix']
    assert replacement==known['full_witness']
    e=TOK.encode(c['native_text'],add_special_tokens=False).ids
    z=TOK.encode(replacement,add_special_tokens=False).ids
    assert e[:pos[0]]==z[:pos[0]] and e[pos[-1]+1:]==z[pos[-1]+1:] and len(z)==len(e)
    assert c['native_text'][lo:hi].strip()==c['sentence'].strip()
    assert continuation[i,'C0']['text']==c['native_text']
    pair={'image_id':i,'A_free':free[i]['text'],'A_free_nfe_reused':free[i]['nfe'],
          'D_oracle_question':qa[i]['question'],'D_oracle_answer':qa[i]['answer'],
          'D_oracle_nfe_reused':qa[i]['nfe'],'F_oracle_sentence':known['alternative_sentence'],
          'F_candidate_span_ids':z[pos[0]:pos[-1]+1],'F_preserves_outside_ids':True,
          'F_text_edited':replacement,'F_extra_nfe':0,'repeated_sentence':c['sentence'],
          'reference_sentence':next(x['reference_quote'] for x in json.loads((R/'EXP12/experiment_config.json').read_text())['candidates'] if x['image_id']==i),
          'position_first':pos[0],'position_last':pos[-1],'span_n':len(pos),
          'F_status':'ARCHIVED_OFFLINE_ORACLE_FEASIBILITY',
          'C1_native_history':{'nfe':continuation[i,'C0']['nfe'],'exec_source':'EXP15 C0','result':continuation[i,'C0']['text']}}
    result.append(pair)
(HERE/'archived_controls.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print([(r['image_id'],r['span_n'],r['F_preserves_outside_ids']) for r in result])
