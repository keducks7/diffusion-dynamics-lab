"""EXP25-B/D aligned CPU replay, with LLaVA-Bench question and image denominators."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean, median
import sys

HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent
sys.path[:0] = [str(REPORTS/'EXP25-B'),str(REPORTS/'EXP32')]
import replay as b
from summarize import audit_timing
from audit_tasks import lexical_detail


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def jsonl(path, rows):
    with gzip.open(path,'wt') as stream:
        for row in rows:
            print(json.dumps(row,ensure_ascii=False),file=stream)


def table(path, rows, default):
    columns = list(dict.fromkeys(k for row in rows for k in row)) or default
    with path.open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def average(values):
    values = [v for v in values if v is not None]
    return mean(values) if values else None


def position(sent):
    return dict(chars=sent.chars,text=sent.text,token_positions=sent.positions)


def trigger_replay(candidate, frames):
    # Same causal rules used in EXP25-D. Future outcomes are excluded from rule decisions.
    triggers, trajectory = {}, []
    previous, consecutive = None, 0
    for observation in candidate['observations']:
        t,_,_,masks,writable,planned,completion,p,_ = observation
        frame = frames[t-1]
        shared = [j for j in masks if previous and previous.before[j]==b.MASK]
        agreement = average(int(previous.virtual[j]==frame.virtual[j]) for j in shared)
        consecutive = consecutive+1 if previous and previous.step==t-1 else 1
        decisions = dict(first=True,consecutive2=consecutive>=2,consecutive4=consecutive>=4,
             confidence80=p is not None and p>=.80,
             consecutive2_conf70_agree90=(consecutive>=2 and p is not None and p>=.70
                                          and agreement is not None and agreement>=.90),
             writable=bool(writable),planned_touch=bool(planned),planned_complete=completion)
        for label, fired in decisions.items():
            if fired:
                triggers.setdefault(label,t)
        trajectory.append(dict(step=t,confidence=p,agreement=agreement,consecutive=consecutive,
                               writable=len(writable),planned=len(planned)))
        previous = frame
    return dict(candidate,triggers=triggers,decision_trajectory=trajectory)


def parse_path(file, doc, manifest, seal):
    with gzip.open(file,'rt') as f:
        r=json.load(f)
    assert r['status']=='COMPLETE' and r['panel_sha']==seal
    assert (r['config'],r['L'],r['B'],r['S'],r['S_nominal'],r['tau'])==('C6',256,32,None,256,.90)
    assert all(r[key]==doc[key] for key in ('question_id','prompt','image','image_sha256','category','conv_template'))
    assert r['model_revision_sha']==manifest['model_revision_sha256'] and r['extra_lm_forwards']==0
    assert b.MASK not in r['ids'] and b.EOT not in r['ids']
    frames=list(b.read_frames(r))
    assert r['trace'][-1]['after']==r['raw_ids']
    for raw, frame in zip(r['trace'],frames,strict=True):
        assert raw['planned']==raw['after'] and raw['mask']==[i for i,v in enumerate(frame.before) if v==b.MASK]
        assert len(raw['mask'])==len(raw['p'])==len(raw['entropy'])
        stop=raw['eot_before'] if raw['eot_before'] is not None else 256
        expected={j for j in raw['mask'] if raw['block_start']<=j<min(stop,raw['block_end'])}
        assert frame.eligible==expected and expected
        chosen=set(frame.written)
        # The observer archives fp32 probabilities. The sampler compares fp64 values.
        far_above={j for j in expected if frame.probability[j]>.90+1e-6}
        close_or_above={j for j in expected if frame.probability[j]>=.90-1e-6}
        if raw['fallback']:
            assert not far_above and len(chosen)==1
            assert frame.probability[next(iter(chosen))]>=max(frame.probability[j] for j in expected)-1e-6
        else:
            assert far_above<=chosen<=close_or_above
            assert all(p>=.90 for p in raw['commit_probabilities'])
    checksum=digest(file)
    idn=r['question_id']
    metrics=lexical_detail(r['text'],r['ids'])
    final, align=b.endpoint(r)
    online, cache, times, written, skipped=b.online_replay(frames)
    out=b.evaluate_online(online,final,times,written,len(frames),'C6',idn)
    online_for_retro={(tuple(c['positions']),tuple(c['signature'])):c for c in out}
    events, event_frames=[], []
    by_signature=defaultdict(list)
    for sent in final or []:
        by_signature[sent.signature].append(sent)
    saved=dict(question_id=idn,image=r['image'],category=r['category'])
    entropy=[dict(zip(f['mask'],f['entropy'],strict=True)) for f in r['trace']]
    for group in by_signature.values():
        for tar in group[1:]:
            ref=group[0]
            event=dict(config='C6',image_id=idn,reference=position(ref),target=position(tar),
                       trace_file=str(file.relative_to(HERE)),trace_sha256=checksum)
            result, timeline=b.retro_event(event,final,frames,cache,times,online_for_retro,r['ids'])
            result.update(saved)
            if timeline:
                for f in timeline:
                    ent=entropy[f['step']-1]
                    f['target_entropy']=[[j,ent[j]] for j in f['masks']]
                    f['mean_target_entropy']=average(ent[j] for j in f['masks'])
                    f['mean_written_entropy']=average(ent[j] for j,_ in f['actual_writes'])
                result.update({k:v for k,v in audit_timing(result,timeline).items() if k!='image_id'})
                result['max_target_parallel']=max(len(x['actual_writes']) for x in timeline)
                result['target_write_forwards']=sum(bool(x['actual_writes']) for x in timeline)
                result['target_parallel_forwards']=sum(len(x['actual_writes'])>=2 for x in timeline)
                result['complete_step_target_entropy']=timeline[-1]['mean_written_entropy']
                first=result.get('first_complete_virtual')
                result['first_complete_virtual_entropy']=timeline[first-1]['mean_target_entropy'] if first else None
            events.append(result)
            event_frames.append(dict(saved,target_positions=list(tar.positions),frames=timeline))
    if final is not None:
        mapped=sum(e['mapping']=='EXP25A_COORDINATES' for e in events)
        assert len(events)==metrics['R3_hits']
    else:
        mapped=0
    details=dict(saved,question=doc['prompt'],answer=r['text'],effective_tokens=len(r['ids']),actual_nfe=len(frames),
        eot_position=r['raw_ids'].index(b.EOT) if b.EOT in r['raw_ids'] else None,
        fallback_forwards=sum(f.fallback for f in frames),whole_parallel_forwards=sum(len(f.written)>=2 for f in frames),
        prefill_s=r['prefill_s'],generation_seconds=r['generation_seconds'],gpu_uuid=r['gpu_uuid'],
        peak_reserved_mib=r['peak_reserved_mib'],judge=r['judge'],n_mapped=mapped,alignment=align,
        trace_file=str(file.relative_to(HERE)),trace_sha256=checksum,**metrics)
    return details,events,event_frames,[dict(trigger_replay(c,frames),**saved) for c in out]


def aggregate(details,events,candidates):
    results=[]
    labels=('all','non_description','conv','complex','detail')
    for label in labels:
        ds=[d for d in details if label=='all' or (label=='non_description' and d['category'] in ('conv','complex'))
            or d['category']==label]
        qs={d['question_id'] for d in ds}
        ev=[e for e in events if e['question_id'] in qs and e.get('target_complete')]
        cs=[c for c in candidates if c['question_id'] in qs]
        alarms=[c for c in cs if c['status']=='PERSISTENT_R3']
        pos=[e for e in ev if e.get('first_complete_virtual') is not None]
        image_events=defaultdict(list)
        for event in pos:
            image_events[event['image']].append(event)
        p_virtual=average(average(e.get('same_id_mean_p_at_virtual') for e in rows)
                          for rows in image_events.values())
        p_write=average(average(e.get('same_id_mean_p_at_write') for e in rows)
                        for rows in image_events.values())
        row=dict(category=label,questions=len(qs),images=len({d['image'] for d in ds}),
            r3_positive_images=len({d['image'] for d in ds if d['R3']}),
            total_nfe=sum(d['actual_nfe'] for d in ds),mean_nfe=average(d['actual_nfe'] for d in ds),
            mean_effective_tokens=average(d['effective_tokens'] for d in ds),median_effective_tokens=median(d['effective_tokens'] for d in ds) if ds else None,
            fallback_forwards=sum(d['fallback_forwards'] for d in ds),parallel_forwards=sum(d['whole_parallel_forwards'] for d in ds),
            generation_seconds=sum(d['generation_seconds'] for d in ds),mapped_r3_events=len(ev),r3_virtual_observed=len(pos),
            r3_parallel_at_or_after_virtual=sum(bool(e.get('parallel_at_or_after_virtual')) for e in pos),
            r3_parallel_all_p90=sum(e.get('parallel_at_or_after_all_target_p90') is True for e in pos),
            mean_same_id_p_virtual_image_macro=p_virtual,mean_same_id_p_write_image_macro=p_write,
            online_candidates=len(cs),online_persistent=len(alarms),
            online_transient=sum(c['status']=='TRANSIENT_R3' for c in cs),
            online_residual_other=len(cs)-len(alarms)-sum(c['status']=='TRANSIENT_R3' for c in cs),
            online_before_first=sum(c['first']<c['target_first_write'] for c in alarms),
            online_before_complete=sum(c['first']<c['target_complete'] for c in alarms))
        row['online_ever_writable_before_first']=sum(
            any(o[4] and o[0]<c['target_first_write'] for o in c['observations']) for c in alarms)
        row['online_ever_writable_before_complete']=sum(
            any(o[4] and o[0]<c['target_complete'] for o in c['observations']) for c in alarms)
        for j in ('R1','R2','R3'):
            row.update({f'{j}_eval':sum(d[f'{j}_evaluable'] for d in ds),f'{j}_positive':sum(d[j] for d in ds),
                        f'{j}_repeat_count':sum(d[f'{j}_hits'] for d in ds)})
        for lead in (1,2,4,8):
            row[f'before_first_by_{lead}']=sum(e['first_actual']-e['first_complete_virtual']>=lead for e in pos)
            row[f'before_complete_by_{lead}']=sum(e['target_complete']-e['first_complete_virtual']>=lead for e in pos)
        results.append(row)
    return results


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--allow-partial',action='store_true')
    args=cli.parse_args()
    manifest_path=HERE/'frozen_panel.json'
    manifest=json.loads(manifest_path.read_text())
    assert digest(b.TOKENIZER)==manifest['tokenizer_sha256']
    b.initialize()
    seal=digest(manifest_path)
    ds,events,event_frames,candidates=[],[],[],[]
    for doc in manifest['panel']:
        file=HERE/'paths'/f"{doc['question_id']:03d}.json.gz"
        if not file.exists():
            continue
        detail,records,timeline,online=parse_path(file,doc,manifest,seal)
        ds.append(detail)
        events.extend(records)
        event_frames.extend(timeline)
        candidates.extend(online)
    if len(ds)!=60 and not args.allow_partial:
        raise SystemExit(f'Only {len(ds)}/60 paths available. Use --allow-partial only for a progress audit.')
    target=HERE if len(ds)==60 else HERE/'progress'
    target.mkdir(exist_ok=True)
    stats=aggregate(ds,events,candidates)
    table(target/'question_results.csv',ds,['question_id','category'])
    table(target/'category_statistics.csv',stats,[])
    table(target/'r3_event_timeline.csv',events,['question_id','category','first_actual','target_complete'])
    jsonl(target/'r3_event_frames.jsonl.gz',event_frames)
    jsonl(target/'online_candidates.jsonl.gz',candidates)
    rules=[]
    for rule in ('first','consecutive2','consecutive4','confidence80','consecutive2_conf70_agree90',
                 'writable','planned_touch','planned_complete'):
        triggered=[c for c in candidates if rule in c['triggers']]
        persistent=[c for c in triggered if c['status']=='PERSISTENT_R3']
        rules.append(dict(rule=rule,triggered=len(triggered),persistent=len(persistent),
            transient=sum(c['status']=='TRANSIENT_R3' for c in triggered),
            before_first=sum(c['triggers'][rule]<c['target_first_write'] for c in persistent),
            before_complete=sum(c['triggers'][rule]<c['target_complete'] for c in persistent)))
    table(target/'persistence_rules.csv',rules,[])
    print(json.dumps({'complete':len(ds),'total':60,'stats':stats},ensure_ascii=False))


if __name__=='__main__':
    main()
