"""Place the executed historical interventions on a native outcome-aligned clock."""
import csv
import json
from collections import Counter

from taxonomy import H,R,jl,write_csv
from timeline import checkpoints,native_index

def regime(t,k):
    before_s2=k.get('S2_exact_virtual') is None or t<k['S2_exact_virtual']
    if t>k['S4_complete']:
        return 'AFTER_S4'
    if t==k['S4_complete']:
        return 'AT_S4_FORWARD_BEFORE_NATIVE_WRITE'
    if t>k['first_target_commit']:
        return 'S3_ALREADY_PARTIAL'
    if not before_s2:
        return 'S2_VIRTUAL_AND_NO_PRIOR_TARGET_WRITE'
    return 'BEFORE_ALIGNED_S2_AND_NO_PRIOR_TARGET_WRITE'

def main():
    native=native_index()
    a2=json.loads((R/'EXP13-A2/frozen_panel.json').read_text())['cases']
    aset={r['image_id']:r for r in a2}
    allrows=[]
    def record(source,i,arm,method,t,span,ref,actual,hold,extra=None):
        d=native[i]
        k=checkpoints(d,span,ref)
        assert k
        frac=sum(d['first'][j]<t for j in span)/len(span)
        allrows.append(dict(source=source,image_id=i,arm=arm,intervention=method,frame=t,hold=hold,
                            target_span=span,reference_span=ref,actual_intervention_positions=actual,
                            target_already_committed_fraction=frac,stage_at_frame=regime(t,k),
                            after_or_at_aligned_S2=(t>=k['S2_exact_virtual']) if k['S2_exact_virtual'] else None,
                            S2_oracle_frame=k['S2_exact_virtual'],S3_partial_frame=k['S3_first_partial_commit'],
                            S4_frame=k['S4_complete'],scope='NATIVE_COORDINATE_RETROSPECTIVE',**(extra or {})))
    for source,mapping in [
        ('EXP13-A2',{'C':'ORACLE_VETO','D':'FIXED_SUPPRESSION','E':'POSTCOMMIT_REMASK'}),
        ('EXP13-A3',{'C':'FIXED_SUPPRESSION','D':'ADAPTIVE_SUPPRESSION','E':'JOINT_SUPPRESSION'}),
    ]:
        for p in sorted((R/source/'gpu_evidence').glob('*/results.jsonl')):
            for r in jl(p):
                arm=r['arm']
                if r['status']!='MEASURED' or arm not in mapping:
                    continue
                i=r['image_id'];c=aset[i]
                def positions(fr):
                    if mapping[arm]=='ORACLE_VETO':
                        return [j for j,v in fr.get('blocked_planned',[])]
                    if mapping[arm]=='POSTCOMMIT_REMASK':
                        return fr.get('revoked',[])
                    return [v['position'] for v in fr.get('modifications',[])]
                steps=[(fr['t'],positions(fr)) for fr in r['trace'] if positions(fr)]
                t,actual=steps[0] if steps else (r['trace'][0]['t'],[])
                record(source,i,arm,mapping[arm],t,c['target_span'],c['reference_span'],actual,r['hold'],
                       dict(actual_steps=len(steps),attempt=p.parent.name,
                            phased_action='MEASURED_IMPLEMENTED' if steps else 'NO_EFFECTIVE_ACTION'))
    cfg={r['image_id']:r for r in json.loads((R/'EXP12/experiment_config.json').read_text())['candidates']}
    for r in jl(R/'EXP12/reconstruction_results.jsonl'):
        if r['arm'] not in {'B','C','D'} or r.get('status')!='MEASURED':
            continue
        c=cfg[r['image_id']]
        record('EXP12',r['image_id'],r['arm'],'ACTIVE_BLOCK_REMASK',r['frame'],r['requested'],
               c['reference_positions'],r['revoked'],None,dict(actual_steps=1,attempt='ARCHIVED',phased_action='MEASURED_IMPLEMENTED'))
    for panel_source in (R/'VEGR-v0/freeze.json',R/'EXP17/EXP-A/frozen_plan.json'):
        for row in json.loads(panel_source.read_text())['rows']:
            c=row['case']
            if 'E' in row:
                actual=[int(j) for j in row['E']]
                source='EXP17'
            else:
                actual=[j for x in row['anchors'] for j in x['positions']]
                source='VEGR-v0'
            record(source,c['image_id'],'MULTI','ORACLE_HARD_ANCHOR',c['frame'],c['positions']['D'],
                   c['reference_positions'],actual,None,dict(actual_steps=1,attempt='ARCHIVED',phased_action='MEASURED_IMPLEMENTED'))
    write_csv(H/'EXP-C/intervention_stages.csv',allrows)
    for source in sorted({r['source'] for r in allrows}):
        group=[r for r in allrows if r['source']==source and r['phased_action']=='MEASURED_IMPLEMENTED']
        print(source,len(group),len({r['image_id'] for r in group}),Counter(r['stage_at_frame'] for r in group))

if __name__=='__main__':
    main()
