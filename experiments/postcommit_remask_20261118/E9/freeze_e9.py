"""Freeze E9 image panel before accessing new trajectories."""
import csv
import json
from pathlib import Path
from collections import Counter
import sys

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE/'E8'))
from freeze_panel import sha,read,MASK,EOS,IMAGE_DIR
from freeze import verify_manifest

def save(name,data):
    p=HERE/name
    raw=json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    if p.exists() and name in ('plan.json','seal.json'):
        assert p.read_text()==raw
    else:
        p.write_text(raw)

def csv_out(name,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row)) or ['status']
    with (HERE/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fields)
        w.writeheader()
        for r in rows:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list,tuple)) else v for k,v in r.items()})

def main():
    prior=verify_manifest(BASE/'E8/e8_manifest.json','deliverable_sha256')
    length=read(BASE/'E8/length_stats.json')
    images=read(BASE/'E8/panel.json')
    by={(r['case'],r['config']):r for r in length['tables']}
    source={r['case']:r for r in images['panel']}
    cases=sorted(source)
    def score(c,s=32):return by[c,f'L256_S{s}']['repeat_word_fraction_r1r2']
    rank=sorted(cases,key=lambda c:(score(c),source[c]['image_id']))
    panel_low=rank[:4]
    panel_high=rank[-4:][::-1]
    b={**dict.fromkeys(panel_high,'high'),**dict.fromkeys(panel_low,'low')}
    chosen={}
    rule={
      'severe_S32': lambda c: by[c,'L256_S32']['content_sentence_r3']==False,
      'sentence_S64': lambda c: by[c,'L256_S64']['content_sentence_r3'],
      'both_relatively_normal': lambda c: not (by[c,'L256_S32']['content_sentence_r3'] or by[c,'L256_S64']['content_sentence_r3']),
      'both_local':lambda c: by[c,'L256_S32']['content_r1'] and by[c,'L256_S64']['content_r1']}
    keys={
      'severe_S32':lambda c:(-score(c),source[c]['image_id']),
      'sentence_S64':lambda c:(-by[c,'L256_S64']['sentence_pairs'],source[c]['image_id']),
      'both_relatively_normal':lambda c:(score(c)+score(c,64),source[c]['image_id']),
      'both_local':lambda c:(-min(score(c),score(c,64)),source[c]['image_id'])}
    for tag in rule:
        remaining=[c for c in cases if c not in chosen and rule[tag](c)]
        assert remaining
        chosen[min(remaining,key=keys[tag])]=tag
    cpu_traces={}
    for c in cases:
        r=source[c]
        g={}
        for z in (32,64):
            f=BASE/'E8'/f"shard{r['shard']}"/'run'/f"{r['panel_index']:02}_L256_S{z}.json"
            if not f.is_file():
                f=BASE/'E8/shard1_recovery/run'/f.name
            assert sha(f)==prior['gpu_evidence_sha256'][str(f.relative_to(BASE/'E8'))]
            x=read(f)
            assert x['image_id']==r['image_id'] and x['geometry']['image_sha256']==r['image_sha256']
            assert x['L']==x['B']==256 and x['S']==z and MASK not in x['ids']
            g[str(z)]=dict(trace=[{k:f[k] for k in ('forward','before','after','positions','proposed','commit_confidence')} for f in x['trace']],
                ids=x['ids'],raw_ids=x['raw_ids'],actual_nfe=x['nfe'],original_artifact_sha256=sha(f),
                source_path=str(f.relative_to(BASE)),original_source_p=data_p(x))
        cpu_traces[c]=g
    fixed_rows=[]
    combined=[]
    selected=sorted(set(chosen)|set(b),key=lambda c:source[c]['panel_index'])
    for i,c in enumerate(selected):
        original=source[c]
        assert sha(IMAGE_DIR/original['image'])==original['image_sha256']
        old=cpu_traces[c]
        target=None
        for t in (8,16):
            f=old['32']['trace'][t-1]
            x=f['before']
            if x[255]==EOS and EOS not in x[:255] and x.count(MASK)==8*(33-t) and x.count(MASK)>=16:
                target=t
                break
        if c in b:
            fixed_rows.append(dict(case=c,image_id=original['image_id'],image=original['image'],
               image_sha256=original['image_sha256'],stratum=b[c],e8_word_coverage=score(c),
               intervention_forward=target,mask_count=old['32']['trace'][target-1]['before'].count(MASK) if target else None,
               before_sha256=__import__('hashlib').sha256(json.dumps(old['32']['trace'][target-1]['before'],separators=(',',':')).encode()).hexdigest() if target else None))
        rec={k:original[k] for k in ('case','image_id','image','image_sha256','prompt','conv_template','expanded_prompt_tokens','panel_index')}
        rec.update(shard=i%2,case_study=chosen.get(c),quota_stratum=b.get(c),intervene_forward=target if c in b else None,baseline=old)
        combined.append(rec)
    base_records=[{k:r[k] for k in ('case','image_id','image','image_sha256','prompt','conv_template','expanded_prompt_tokens','panel_index')}|{'shard':i%2}
                  for i,r in enumerate(images['panel'])]
    plan=dict(panel=base_records,selected=combined,seed=0,environment=images['environment'],source_lock=images['source_lock'],
        tokenizer_sha256=images['tokenizer_sha256'],prior_manifest_sha256=sha(BASE/'E8/e8_manifest.json'),
        case_rule='Disjoint fixed picks in order. Largest S32 word coverage with no S32 sentence repeat. Most S64 sentence pairs. Least sum word coverage with no sentence repeat either arm. Highest smaller word coverage among both local positives. Numeric image ID breaks ties.',
        quota_rule='Four lowest and four highest archived S32 content repetition coverage, numeric image ID breaks ties. F8 if end EOS retained and enough eligible masks; otherwise F16; report if neither. Only change the first two quotas to 8+8, 4+12, or 12+4. No confidence repair or repeated-label targeting.',
        stage_c_gate='Observe interpretable chronological differences in fixed-scope E8 archives and pass all native first-forward checks. Only S48 new.')
    save('plan.json',plan)
    save('seal.json',dict(plan_sha256=sha(HERE/'plan.json')))
    save('archived_traces.json',cpu_traces)
    csv_out('e9_fixed_state_panel.csv',fixed_rows)
    csv_out('case_selection.csv',[dict(case=k,group=v,coverage32=score(k),coverage64=score(k,64),
                   sentence_pairs64=by[k,'L256_S64']['sentence_pairs']) for k,v in chosen.items()])
    print('A4',chosen,'B',[(x['case'],x['stratum'],round(x['e8_word_coverage'],3),x['intervention_forward']) for x in fixed_rows])
def data_p(x):
    return x.get('seconds')
if __name__=='__main__':main()
