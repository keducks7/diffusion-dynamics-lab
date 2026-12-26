"""Validate and summarize the authorized C6 threshold extension only."""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re
from statistics import mean
from time import time

MASK,EOT=126336,126348
WORD=re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*")
FRAGMENT=re.compile(r'[^.!?。！？\n\r]+')
END=re.compile(r'[.!?。！？]+')

def read(path):
    if path.suffix=='.gz':
        with gzip.open(path,'rt') as f:
            return json.load(f)
    return json.loads(path.read_text())

def lexical(text,ids):
    txt=text.casefold()
    segments=[]
    words=[]
    end=0
    for m in WORD.finditer(txt):
        gap=txt[end:m.start()]
        if words and any(not c.isspace() or c in '\n\r' for c in gap):
            segments.append(words)
            words=[]
        words.append(m.group())
        end=m.end()
    if words:
        segments.append(words)
    r1=any(a==b for group in segments for a,b in zip(group,group[1:]))
    r2=any(group[j:j+k]==group[j+k:j+2*k] and len(set(group[j:j+k]))>1
           for group in segments for k in range(2,min(16,len(group)//2)+1)
           for j in range(len(group)-2*k+1))
    counts=Counter()
    examples={}
    for m in FRAGMENT.finditer(text):
        s=END.match(text,m.end())
        tokens=tuple(w.casefold() for w in WORD.findall(m.group()))
        if s and len(tokens)>=4 and not (len(s.group())>=3 and set(s.group())=={'.'}):
            counts[tokens]+=1
            examples[tokens]=text[m.start():s.end()].strip()
    closed=sum(counts.values())
    return dict(R1=r1,R2=r2,R3=any(v>1 for v in counts.values()),contents=sum(map(len,segments)),
                R3_evaluable=closed>=2,R3_pairs=sum(v*(v-1)//2 for v in counts.values()),
                raw_adjacent=any(a==b for a,b in zip(ids,ids[1:])),
                repeated_sentences=[dict(text=examples[k],occurrences=v) for k,v in counts.items() if v>1])

def summarize_path(r, historical=False):
    frames=r.get('frames') if historical else r['trace']
    body=r['ids']
    assert all(type(x)==int for x in body) and len(frames)==r['nfe']
    assert frames[0]['before']==[MASK]*256
    stats=Counter()
    blocks=Counter()
    for idx,f in enumerate(frames,1):
        if idx>1:
            assert f['before']==frames[idx-2]['after']
        block=f.get('block',f.get('block_start'))
        assert block%32==0 and 0<=block<256
        blocks[block]+=1
        assert blocks[block]<=32
        assert f['writes']
        assert all(block<=j<block+32 and f['before'][j]==MASK and f['after'][j]==v
                   for j,v in f['writes'])
        chosen=dict(f['writes'])
        assert all(v==chosen.get(j,f['before'][j]) for j,v in enumerate(f['after']))
        if f['fallback']:
            assert len(f['writes'])==1
        stats['fallback']+=bool(f['fallback'])
        stats['parallel']+=len(f['writes'])>1
        stats['writes']+=len(f['writes'])
    end=frames[-1]['after']
    eot=end.index(EOT) if EOT in end else len(end)
    assert end[:eot]==body
    final=lexical(r['text'],body)
    return dict(image_id=r['image_id'],source='HISTORICAL_COCO100' if historical else 'EXP24_C6_NEW',
                image_sha256=r['image_sha256'],status='COMPLETE' if MASK not in body and r.get('status','COMPLETE')=='COMPLETE' else 'INCOMPLETE',
                actual_nfe=r['nfe'],fallback_forwards=stats['fallback'],multiwrite_forwards=stats['parallel'],
                total_writes=stats['writes'],effective_tokens=len(body),eot_index=eot if eot<256 else None,
                generation_seconds=r.get('generation_seconds'),peak_reserved_mib=r.get('peak_reserved_mib'),**final)

def write_atomic(p,text):
    tmp=p.with_name(p.name+'.tmp')
    tmp.write_text(text)
    tmp.replace(p)

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--root',required=True,type=Path)
    cli.add_argument('--config',choices=('C6','C7'),default='C6')
    a=cli.parse_args()
    config=a.config
    threshold=.90 if config=='C6' else .80
    root=a.root
    out=root/(config+'-results')
    out.mkdir(exist_ok=True)
    panel_file=root/'sample_manifest.json'
    seal=hashlib.sha256(panel_file.read_bytes()).hexdigest()
    panel=read(panel_file)['panel']
    indexed={r['image_id']:r for r in panel}
    assert len(indexed)==len(panel)==500
    reuse=set(read(root/'reuse_ids.json').get(config,[]))
    history={r['image_id']:r for r in read(root/'C6_history.json.gz')} if config=='C6' else {}
    assert set(history)==reuse and len(reuse)==(48 if config=='C6' else 0)
    output_path=root/'paths'/config
    cache_path=out/'validated_cache.json'
    cache=read(cache_path) if cache_path.exists() else {}
    rows=[]
    for i,r in indexed.items():
        f=output_path/f'{i}.json.gz'
        if i in history:
            assert not f.exists()
            data=history[i]
        elif f.exists():
            info=f.stat()
            key=str(i)
            stamp=[info.st_size,info.st_mtime_ns]
            if cache.get(key,{}).get('stamp')==stamp:
                rows.append(cache[key]['row'])
                continue
            data=read(f)
            assert (data['config'],data['L'],data['B'],data['S'],data['tau'],data['panel_sha'])==(config,256,32,None,threshold,seal)
            assert data['prompt']==r['prompt']
        else:
            continue
        assert data['image_id']==i and data['image_sha256']==r['image_sha256']
        rec=summarize_path(data,historical=i in history)
        rec['source']='HISTORICAL_COCO100' if i in history else f'EXP24_{config}_NEW'
        rows.append(rec)
        if i not in history:
            cache[str(i)]=dict(stamp=stamp,row=rec)
    write_atomic(cache_path,json.dumps(cache,separators=(',',':')))
    if not rows:
        print(json.dumps({'status':'WAITING_FOR_FIRST_RESULT','config':config,'complete':0}))
        return
    tmp=out/'image_results.tmp'
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(out/'image_results.csv')
    good=[x for x in rows if x['status']=='COMPLETE']
    valid_r3=[x for x in good if x['R3_evaluable']]
    eligible_lexical=[x for x in good if x['contents']]
    smoke=output_path/'smoke_receipt.json'
    state='COMPLETE' if len(good)==500 else 'RUNNING_OR_PARTIAL'
    failed_name='C6-only-dispatch.failed' if config=='C6' else 'C7-dispatch.failed'
    if state!='COMPLETE' and (root/'logs'/failed_name).exists():
        state='WORKER_STOPPED_OR_FAILED'
    nfe=sum(x['actual_nfe'] for x in good)
    new=[x for x in good if x['source']==f'EXP24_{config}_NEW']
    secs=[x['generation_seconds'] for x in new if x['generation_seconds'] is not None]
    result=dict(status=state,panel_sha256=seal,archived=len(good)-len(new),new=len(new),complete=len(good),written=len(rows),
                failed_or_incomplete=len(rows)-len(good),missing_paths=500-len(rows),smoke_pass=smoke.exists() and read(smoke)['pass'],
                generation_nfe=nfe,mean_actual_nfe=nfe/len(good),
                fallback=sum(x['fallback_forwards'] for x in good),parallel=sum(x['multiwrite_forwards'] for x in good),
                R1=sum(x['R1'] for x in eligible_lexical),R2=sum(x['R2'] for x in eligible_lexical),R1_R2_n=len(eligible_lexical),
                R3=sum(x['R3'] for x in valid_r3),R3_n=len(valid_r3),R3_pairs=sum(x['R3_pairs'] for x in valid_r3),
                images_with_raw_adjacent=sum(x['raw_adjacent'] for x in good),
                mean_new_generation_seconds=mean(secs) if secs else None,updated_unix=time())
    write_atomic(out/'summary.json',json.dumps(result,indent=2)+'\n')
    examples=[x for x in good if x['R3']]
    examples.sort(key=lambda x:(-x['R3_pairs'],x['image_id']))
    write_atomic(out/'r3_examples.json',json.dumps(examples[:30],ensure_ascii=False,indent=2)+'\n')
    stage='全量验收完成' if state=='COMPLETE' else '进行中，以下为已完成记录'
    if state=='WORKER_STOPPED_OR_FAILED':
        stage='任务异常退出，以下为已完成记录'
    md=[
        f'# {config} · 论文 COCO500 阈值 {threshold:.2f} 解码', '', f'**{stage}。** 同一公开 final500 面板完成 {len(good)}/500 图，历史复用 {result["archived"]}，新生成 {len(new)}。'
        f'已写入但不完整 {result["failed_or_incomplete"]}，待生成 {result["missing_paths"]}。', '',
        f'模型为 LLaDA-V，L256、B32、threshold {threshold:.2f}、temperature 0、seed 0，无 KV Cache。'
        '当轮全部可提交位置低于阈值时，fallback 写入其中概率最高的一位。', '',
        '| 口径 | 图数 |', '|---|---:|',
        f'| 内容 R1 | {result["R1"]}/{result["R1_R2_n"]} |',
        f'| 内容 R2 | {result["R2"]}/{result["R1_R2_n"]} |',
        f'| 正式整句 R3 | {result["R3"]}/{result["R3_n"]} |',
        f'| 原始相邻同 Token ID（含布局） | {result["images_with_raw_adjacent"]}/{len(good)} |',
        '', f'实际生成平均 {result["mean_actual_nfe"]:.2f} 次 Forward。'
        f'总计 {nfe:,} 次，其中 {result["fallback"]:,} 次 fallback，{result["parallel"]:,} 次写入多个位置。'
        '烟测为验收另行执行的 Forward 不计入每图原生 NFE。', '',
        '纯语义复述需按独立命题核验，当前汇总仅含词面指标。公开 final500 经过 L128 基线筛选，'
        '统计解释限于该名单。', '',
        '[逐图数据](image_results.csv) · [整句重复案例](r3_examples.json) · '
        '[公开面板](https://github.com/ErikZ719/CoTA/blob/5f1dabb6ee78ed5b35359db1f815a1f6c9b386f7/data/coco500_final.json)', ''
    ]
    write_atomic(out/'report.md','\n'.join(md))
    print(json.dumps(result))
if __name__=='__main__':
    main()
