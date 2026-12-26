"""Pure runtime action selection, independent of gold inventories."""
from bisect import bisect_left,bisect_right
from collections import defaultdict

DYN={'D1':('commit',),'D2':('confidence','entropy'),'D3':('persistence',),
     'D4':('visual_mass','visual_entropy')}
METHODS=tuple(f'M{i}' for i in range(5))+tuple(f'D{i}' for i in range(6))

def reference_tables(rows):
    tables={}
    for keys in DYN.values():
        for key in keys:
            tables[key]=sorted(r['dynamic'][key] for r in rows if r.get('dynamic',{}).get(key) is not None)
    return tables

def effects(r,tables):
    dyn=r.get('dynamic',{})
    out={}
    for group,keys in DYN.items():
        values=[]
        for k in keys:
            v=dyn.get(k)
            ref=tables[k]
            if v is not None and ref:
                values.append((bisect_left(ref,v)+bisect_right(ref,v))/(2*len(ref))-.5)
        out[group]=sum(values)/len(values) if values else None
    ptr=[x for x in out.values() if x is not None]
    out['D5']=sum(ptr)/len(ptr) if ptr else None
    return out

def prepare(rows,tables):
    output=defaultdict(list)
    for r in rows:
        score=r['best']
        delta=effects(r,tables)
        values={}
        for m in METHODS:
            family='M4' if m.startswith('D') else m
            if family not in score:
                continue
            r0=score[family]
            raw=r0['score']
            effect=(delta.get(m) or 0)*.08 if m.startswith('D') else 0.
            values[m]=(round(raw+effect,6),r0)
        output[r['image_id']].append(dict(r,actions=values,groups=delta))
    return {i:sorted(xs,key=lambda r:r['j']) for i,xs in output.items()}

def get_action(row,method,threshold,removed,posterior_start):
    if method not in row['actions']:
        return None,'NO_EARLIER_REFERENCE'
    score,info=row['actions'][method]
    if score<threshold:
        return info,'BELOW_CALIBRATED_THRESHOLD'
    if row['dependent_start'] or posterior_start:
        return info,'KEEP_CONTEXT_DEPENDENCY'
    if not info['guard']:
        return info,'KEEP_CONTENT_OR_STRUCTURE_UNCERTAIN'
    ref=info['reference']['j']
    if ref in removed:
        return info,'KEEP_REFERENCE_ALREADY_REMOVED'
    return info,'DELETE'

def decisions(groups,method,threshold):
    for i,rows in groups.items():
        removed=set()
        for k,row in enumerate(rows):
            next_dep=k+1<len(rows) and rows[k+1]['dependent_start']
            info,reason=get_action(row,method,threshold,removed,next_dep)
            if reason=='DELETE':
                removed.add(row['j'])
            yield row,info,reason
