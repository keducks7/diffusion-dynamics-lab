"""Build EXP22 from existing traces and predeclared oracle fact scopes."""
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

H=Path(__file__).resolve().parent
R=H.parent
sys.path.insert(0,str(R/'EXP13-A'))
from build import BANNED,EOT,MASK,TOK,rows,sha

def positions(offsets,b,e):
    return [j for j,(x,y) in enumerate(offsets) if x<y and x<e and y>b]

def parts(text,offsets,b,e,keywords):
    selected=[]
    missing=[]
    hits=[]
    for word in keywords.split('|') if keywords else []:
        # All lexical occurrences within this clause, with a word boundary.
        ms=list(re.finditer(r"(?<!\w)"+re.escape(word)+r"(?!\w)",text[b:e],flags=re.I))
        if not ms:
            missing.append(word)
        for m in ms:
            span=positions(offsets,b+m.start(),b+m.end())
            selected.extend(span)
            hits.append(dict(phrase=m[0],positions=span))
    return set(selected),missing,hits

def main():
    reviews={r['key']:r for r in csv.DictReader((H/'EXP-A-Span-Audit/roles.csv').open())}
    prior={r['image_id']:r for r in rows(R/'EXP13-A/native_projection.jsonl.gz')}
    merges={(int(r['image_id']),int(r['clause'])):r for r in csv.DictReader((R/'EXP20/EXP-B/merge_plan.csv').open())}
    annotations=list(rows(R/'EXP4_EXP6_COCO100/atomic_mentions.jsonl'))
    targets=[r for r in rows(R/'EXP20/EXP-A/clause_types.jsonl') if r['type']=='T3']
    plan=[]
    screened=[]
    scope_notes={
        '477955:9':'原标注重复键 person.on.sandy-shore 与本句沙岸延伸至地平线的谓词不等义，无法精确定位独占冗余。',
        '3217:6':'原棕色土壤的归一化来自语义推断，局部措辞为大地色及暖色对比。',
        '220607:12':'人物工作与面部模糊不等义，面部模糊无法作为纯冗余删除。'
    }
    grids=H/'EXP-A-Span-Audit/grid_witnesses.json'
    fixed=json.loads(grids.read_text()) if grids.exists() else {}
    for r in targets:
        i,j=r['image_id'],r['clause']
        key=f'{i}:{j}'
        v=reviews[key]
        n=prior[i]
        text=n['text'];enc=TOK.encode(text,add_special_tokens=False)
        lo,hi=r['start'],r['end']
        assert text[lo:hi]==r['text']
        scope=positions(enc.offsets,lo,hi)
        positive,pm,ph=parts(text,enc.offsets,lo,hi,v['positive'])
        negative,nm,nh=parts(text,enc.offsets,lo,hi,v['negative'])
        core,cm,ch=parts(text,enc.offsets,lo,hi,v['core'])
        shared,sm,sh=parts(text,enc.offsets,lo,hi,v['shared'])
        assert not (pm or nm or cm or sm),(key,pm,nm,cm,sm)
        # All pronouns/other identity words outside explicit redundant spans remain untouched in B.
        exclusive=negative-(positive|core|shared)
        core=core|shared
        necessary=set(scope)-(exclusive|positive|core)
        refs={}
        for atom in r['atoms']:
            ix=atom['reference']
            if ix is not None and atom['visual_status'] in {'supported','contradicted'}:
                ref=annotations[ix]
                assert ref['image_id']==i and ref['fact']==atom['fact'] and ref['sentence']<j
                refs[atom['fact']]=dict(text=ref['context'],positions=positions(enc.offsets,ref['char_start'],ref['char_end']),fact=atom['fact'])
        ref_positions=sorted({j for x in refs.values() for j in x['positions']})
        assert positive and negative and core and ref_positions
        grid=fixed.get(key)
        grid_valid=False
        if grid:
            pad=text[lo:hi][:len(text[lo:hi])-len(text[lo:hi].lstrip())]
            grid_text=text[:lo]+pad+grid+text[hi:]
            gi=TOK.encode(grid_text,add_special_tokens=False).ids
            grid_valid=enc.ids==n['ids'] and len(gi)==len(enc.ids) and gi[:scope[0]]==enc.ids[:scope[0]] and gi[scope[-1]+1:]==enc.ids[scope[-1]+1:]
            assert grid_valid,(key,grid,len(gi),len(enc.ids))
        row=dict(image_id=i,clause=j,key=key,native_sentence=r['text'],native_text=text,source_sha=n['sha'],
                 image_sha=n['image_sha'],scope=scope,span_blocks=sorted({p//32 for p in scope}),
                 official_token_mapping=enc.ids==n['ids'],redundant_proposition=list(refs),protected_proposition=r['protected'],
                 pos_evidence=ph,neg_evidence=nh,core_evidence=ch,shared_evidence=sh,
                 reference_evidence=refs,positive=sorted(positive),exclusive_redundant=sorted(exclusive),
                 protected_core=sorted(core),necessary_context=sorted(necessary),shared=sorted(shared),
                 char_range=[lo,hi],atomic_mentions=r['atoms'],E_oracle_variable_merge=merges[i,j]['replacement'],
                 F_grid_witness=grid,F_grid_valid=grid_valid)
        screened.append(row)
        if key in scope_notes:
            row.update(status='ORACLE_SCOPE_UNCERTAIN',scope_review=scope_notes[key])
            continue
        if len(row['span_blocks'])!=1 or not row['official_token_mapping'] or not exclusive:
            row['status']='ROUNDTRIP_FAILED' if not row['official_token_mapping'] else 'CROSSES_BLOCK' if len(row['span_blocks'])!=1 else 'NO_EXCLUSIVE_REDUNDANT_TOKEN'
            continue
        frames=n['frames']
        block=scope[0]//32
        before=[MASK]*256
        visit={}
        passed=[]
        audit={}
        for f in frames:
            current=f['block']
            used=visit.get(current,0)
            visit[current]=used+1
            if current==block:
                # Keep same-block safe context as in the measured native state.
                eligible=f['eligible']
                assert all(block*32<=p<(block+1)*32 and before[p]==MASK for p in eligible)
                remaining=32-used
                committed={p for p in scope if before[p]!=MASK}
                B=sorted(committed&exclusive)
                C=sorted(committed-core)
                A=sorted(committed)
                reason=None
                if not A or not B or not set(B)<set(C)<set(A):
                    reason='NO_DISTINCT_LEGAL_AB_C'
                elif not (positive|core).issubset(committed):
                    reason='POSITIVE_OR_CORE_NOT_YET_COMMITTED'
                elif any(before[p]==MASK for p in ref_positions):
                    reason='REFERENCE_NOT_YET_COMMITTED'
                elif remaining<2:
                    reason='LESS_THAN_TWO_ACTIVE_FORWARDS'
                else:
                    available=[p for p in scope if p in committed]
                    G=sorted(sorted(available,key=lambda p:hashlib.sha256(f'22022:{i}:{j}:{f["t"]}:{p}'.encode()).digest())[:len(B)])
                    if G==B:
                        other=next(p for p in available if p not in G)
                        G=sorted(G[:-1]+[other])
                    passed.append(dict(frame=f['t'],before=before.copy(),used=used,A=A,B=B,C=C,G=G,
                                       active_masks=len(eligible),block_budget=remaining,worst_case_A_deficit=max(0,len(eligible)+len(A)-remaining),archive_remaining_nfe=len(frames)-f['t']+1,
                                       remaining_nfe=remaining+(7-block)*32))
                if reason:
                    audit[reason]=audit.get(reason,0)+1
            for p,t in f['writes']:
                assert before[p]==MASK
                before[p]=t
        row.update(screened_forwards=sum(audit.values())+len(passed),rejection_counts=audit,feasible_frames=[p['frame'] for p in passed])
        if not passed:
            row['status']='NO_FEASIBLE_ACTIVE_FORWARD'
            continue
        row['status']='ELIGIBLE'
        selected=min(passed,key=lambda v:(v['worst_case_A_deficit'],v['frame']))
        row.update(selected=selected)
        plan.append(row)
    out=dict(rows=screened,qualified_keys=[r['key'] for r in plan],source_trace_projection_sha=sha(R/'EXP13-A/native_projection.jsonl.gz'),
             protocol_sha=sha(H/'protocol.json'),roles_sha=sha(H/'EXP-A-Span-Audit/roles.csv'))
    (H/'EXP-A-Span-Audit/frozen_panel.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')
    for r in screened:
        print(r['key'],r['status'],r.get('rejection_counts',''),r.get('selected',{}).get('frame'),r['F_grid_valid'])

if __name__=='__main__':
    main()
