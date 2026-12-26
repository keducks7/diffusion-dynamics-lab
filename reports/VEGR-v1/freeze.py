"""Freeze semantic component ablations and size-matched semantic-error controls."""
import hashlib
import itertools
import json
import re
import sys
from pathlib import Path

H=Path(__file__).resolve().parent
R=H.parent
sys.path.insert(0,str(R/'EXP13-A'))
from build import TOK,BANNED,EOT

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
src=R/'VEGR-v0/freeze.json'
v0=json.loads(src.read_text())
wrong_colors={'red':'blue','yellow':'purple','green':'blue','orange':'purple'}
for item in v0['rows']:
    c=item['case']
    units=item['anchors']
    combos=[]
    for n in (1,2):
        for inds in itertools.combinations(range(len(units)),n):
            name='part_'+'_'.join(str(j+1) for j in inds)
            hard={j:t for k in inds for j,t in zip(units[k]['positions'],units[k]['ids'])}
            old={j:t for k in inds for j,t in zip(units[k]['positions'],units[k]['control_ids'])}
            combos.append(dict(arm=name,components=list(inds),hard=hard,paired_old=old,
                               source='VEGR-v0 C_single_hard' if inds==(0,) else None))
    full={j:t for u in units for j,t in zip(u['positions'],u['ids'])}
    for u in units:
        if u['role']!='Attribute':continue
        txt=TOK.decode(u['ids'],skip_special_tokens=False)
        def replace(m):
            word=m.group()
            alt=wrong_colors[word.lower()]
            return alt.capitalize() if word[0].isupper() else alt
        text=re.sub(r'\b(?:red|yellow|green|orange)\b',replace,txt,flags=re.I)
        proposed=TOK.encode(text,add_special_tokens=False).ids
        assert len(proposed)==len(u['ids']) and not set(proposed)&(BANNED|{EOT})
        assert TOK.decode(proposed,skip_special_tokens=False)==text and proposed!=u['ids']
        for j,t in zip(u['positions'],proposed):full[j]=t
    # For a two-color relation, "Entity + X" is a separate supplementary
    # branch, because the original components contained no entity unit.
    if not any(u['role']=='Entity' for u in units):
        span=c['positions']['D']
        entity={j:t for j,t in zip(span,item['oracle_ids']) if TOK.decode([t]).strip()=='topping'}
        assert len(entity)==1 and not set(entity)&{j for u in units for j in u['positions']}
        for name,inds in [('entity_only',()),('entity_attribute',(0,)),('entity_relation',(1,))]:
            hard=dict(entity)
            hard.update({j:t for k in inds for j,t in zip(units[k]['positions'],units[k]['ids'])})
            combos.append(dict(arm=name,components=['supplement_entity',*inds],hard=hard,source=None))
    combos.append(dict(arm='wrong_color_full',hard=full,components=[0,1,2],source=None))
    item['arms']=combos
    assert all(set(r['hard'])<=set(c['positions']['D']) for r in combos)
    # Actual same-coordinate old-text controls for the five new nested arms.
    # Supplementary entity conditions and wrong-color branch are separate.
    for r in list(combos):
        if r.get('paired_old') and not r['source']:
            combos.append(dict(arm='old_'+r['arm'],components=r['components'],hard=r['paired_old'],source=None))
    print(c['image_id'],[(r['arm'],len(r['hard'])) for r in item['arms']])
out=dict(rows=v0['rows'],v0_sha=sha(src),policy=v0['policy'])
(H/'freeze_ab.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
