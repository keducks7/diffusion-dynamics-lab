"""Generate checked endpoint tables, fact sample banks and the image review queue."""
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
from html import escape
import json
from itertools import chain
from pathlib import Path
import sys

H=Path(__file__).resolve().parent
R=H.parent
X=R/'EXP24'
SYS=[str(X),str(R/'EXP13-A')]
sys.path[:0]=SYS
from build import TOK
from screens import contents,exact_ids
from threshold500 import lexical

METRICS=('determinate','repeated_determinate','unique_supported','necessary','unverifiable','repeated_unverifiable','unparsed_segments')

def lines(p):
    if not p.exists():
        return
    open_path=gzip.open if p.suffix=='.gz' else open
    with open_path(p,'rt') as f:
        yield from (json.loads(line) for line in f if line.strip())

def read_csv(p):
    with p.open() as f:
        return list(csv.DictReader(f))

def write_csv(p,rows,fields=None):
    fields=fields or list(dict.fromkeys(k for x in rows for k in x))
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fields)
        w.writeheader()
        w.writerows(rows)

def write_jsonl(p,items):
    with p.open('w') as f:
        for x in items:
            f.write(json.dumps(x,ensure_ascii=False,separators=(',',':'))+'\n')

def key(r):
    content=[r['image_id'],r['image_sha256'],r['ids'],r['text']]
    return hashlib.sha256(json.dumps(content,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()

def inputs():
    root=R/'EXP4_EXP6_COCO100'
    hist={a['image_id']:a for a in lines(root/'paths.jsonl.gz') if a['config']=='block32_threshold_090'}
    projected=H/'evidence/native_review_inputs.jsonl.gz'
    proof=json.loads((H/'evidence/ready.json').read_text())
    assert proof['n_paths']==1000 and proof['gpu_forward']==0
    assert hashlib.sha256(projected.read_bytes()).hexdigest()==proof['projection_sha256']
    all_native=list(lines(projected))
    sample=X/'EXP-B-Frozen-COCO500/sample_manifest.json'
    assert hashlib.sha256(sample.read_bytes()).hexdigest()==proof['panel_sha256']
    panel={x['image_id']:x for x in json.loads(sample.read_text())['panel']}
    assert len(panel)==500
    for cfg in ('C6','C7'):
        rr=[r for r in all_native if r['config']==cfg]
        assert len(rr)==len({r['image_id'] for r in rr})==500
        assert {r['image_id'] for r in rr}==set(panel)
    for r in all_native:
        i=r['image_id']
        assert r['trace_valid'] and r['image_sha256']==panel[i]['image_sha256']
    return hist,all_native,panel

def reviews(hist):
    root=R/'EXP4_EXP6_COCO100'
    mentions=list(lines(root/'atomic_mentions.jsonl'))
    mentions_by_image=defaultdict(list)
    for n,x in enumerate(mentions):
        i=x['image_id']; r=hist[i]
        char=(x['char_start'],x['char_end'])
        assert r['text'][slice(*char)]==x['context']
        ref=x['reference']
        ref_data=mentions[ref] if ref is not None else None
        if ref_data is not None:
            assert i==ref_data['image_id'] and x['fact']==ref_data['fact']
        mentions_by_image[i].append(dict(fact=x['fact'],visual_status=x['visual_status'],novelty=x['novelty'],
                                         target_chars=char,reference_chars=(ref_data['char_start'],ref_data['char_end']) if ref_data else None,
                                         exp4_mention_index=n,span_scope='SENTENCE_CONTAINER'))
    labels={}
    for x in read_csv(root/'semantic_capacity.csv'):
        i=int(x['image_id'])
        labels[key(hist[i])]=dict(category=x['review_category'],source='EXACT_EXP4_ORIGINAL_IMAGE_REVIEW',
                                   facts=mentions_by_image[i],metrics={k:int(x[k]) for k in METRICS})
    for review in lines(H/'completed_reviews.jsonl'):
        uid=review['review_key']
        assert uid not in labels and review['review_basis']=='ORIGINAL_IMAGE_AND_COMPLETE_TEXT'
        assert review['reviewer'].strip() and review['category'] in 'ABCDEFG'
        facts=review['facts']
        counts=Counter()
        supported=set()
        for f in facts:
            s=f['visual_status']; n=f['novelty']
            assert s in ('supported','contradicted','unverifiable')
            assert n in ('first','repeat','necessary')
            if n=='necessary':
                counts['necessary']+=1
                continue
            if s=='unverifiable':
                counts['unverifiable']+=1
                counts['repeated_unverifiable']+=n=='repeat'
            else:
                counts['determinate']+=1
                counts['repeated_determinate']+=n=='repeat'
                if s=='supported':
                    supported.add(f['fact'])
        counts['unique_supported']=len(supported)
        counts['unparsed_segments']=review.get('unparsed_segments',0)
        labels[uid]=dict(category=review['category'],source=review['reviewer'],facts=facts,
                         metrics={k:counts[k] for k in METRICS})
    return labels

def position_record(text,enc,aligned,steps,chars):
    if chars is None:
        return None
    start,end=chars
    assert 0<=start<end<=len(text)
    pos=exact_ids(enc,chars) if aligned else []
    return dict(text=text[start:end],chars=chars,token_positions=pos or None,
                blocks=sorted({j//32 for j in pos}) if pos else None,
                full_submit_forward=max(steps[j] for j in pos) if pos and steps else None)

def flags(ref,target):
    a,b=ref['blocks'] if ref else None,target['blocks'] if target else None
    return dict(origin_spans_two_blocks=len(a)>1 if a else None,target_spans_two_blocks=len(b)>1 if b else None,
                reference_target_cross_block=len(set(a+b))>1 if a and b else None)

def process(r,review,is_history=False):
    lex,_,spans=contents(r['text'])
    old_rule=lexical(r['text'],r['ids'])
    assert (lex['R1'],lex['R2'])==(old_rule['R1'],old_rule['R2'])
    official=old_rule['R3']
    counts=Counter(x[0] for x in spans if x[0]!='R3')
    counts['R3']=sum(v['occurrences']-1 for v in old_rule['repeated_sentences'])
    if not is_history:
        assert all(r['lexical'][k]==old_rule[k] for k in r['lexical'])
    result=dict(config=r['config'],image_id=r['image_id'],review_key=key(r),image_sha256=r['image_sha256'],
                source=r.get('source','EXP4 COCO100'),trace_sha256=r.get('trace_sha256'),
                actual_nfe=r.get('nfe'),effective_body_tokens=len(r['ids']),
                R1=lex['R1'],R2=lex['R2'],R3=official,R1_events=counts['R1'],R2_events=counts['R2'],
                R3_events=counts['R3'],R3_pairs=old_rule['R3_pairs'],R3_evaluable=old_rule['R3_evaluable'],
                lexical_evaluable=bool(lex['content_words']),raw_adjacent=old_rule['raw_adjacent'],
                review_status='REVIEWED' if review else 'PENDING',review_category=review['category'] if review else None,
                review_source=review['source'] if review else None,
                **(review['metrics'] if review else {k:None for k in METRICS}))
    if is_history:
        return result,[]
    enc=TOK.encode(r['text'],add_special_tokens=False)
    aligned=enc.ids==r['ids']
    result['tokenizer_roundtrip']=aligned
    steps=r.get('write_steps')
    root=dict(config=r['config'],image_id=r['image_id'],review_key=key(r),trace_file=r['source'],trace_sha256=r['trace_sha256'])
    def span(chars):
        return position_record(r['text'],enc,aligned,steps,chars)

    events=[]
    # Use the EXP8 closed-sentence rule also for individual bank entries.
    for pair in accepted_r3_spans(r['text']):
        ref,tar=map(span,pair)
        events.append(dict(root,kind='R3',reference=ref,target=tar,review_status='FORMAL_LEXICAL',
                           fact=None,protected_facts=None,**flags(ref,tar)))
    assert len(events)==counts['R3']
    if review:
        fact_events=[]
        for f in review['facts']:
            n=f['novelty']
            if n!='repeat':
                continue
            assert f.get('reference_chars')
            ref=span(f['reference_chars'])
            tar=span(f['target_chars'])
            protect=[f2['fact'] for f2 in review['facts'] if f2['novelty']=='first' and f2['visual_status']=='supported'
                     and f2['target_chars'][0]<f['target_chars'][1] and f2['target_chars'][1]>f['target_chars'][0]
                     and f2['fact']!=f['fact']]
            containers=[x['target']['chars'] for x in events if x['kind']=='R3']
            no_r3_at_target=not any(lo<tar['chars'][1] and hi>tar['chars'][0] for lo,hi in containers)
            ev=dict(root,kind='SEMANTIC_REPEAT',review_status='ORIGINAL_IMAGE_REVIEW',
                    reference=ref,target=tar,fact=f['fact'],visual_status=f['visual_status'],
                    span_scope=f.get('span_scope','ANNOTATED'),protected_facts=sorted(set(protect)),
                    pure_semantic_output=review['category']=='C',not_in_r3_copy=no_r3_at_target,
                    **flags(ref,tar))
            fact_events.append(ev)
        events.extend(fact_events)
        if review['category']=='A' and not any(result[k] for k in ('R1','R2','R3')):
            for f in review['facts']:
                if f['novelty']=='first' and f['visual_status']=='supported':
                    tar=span(f['target_chars'])
                    events.append(dict(root,kind='NORMAL_SUPPORTED_FACT',reference=None,target=tar,fact=f['fact'],
                                       protected_facts=[],review_status='ORIGINAL_IMAGE_REVIEW',**flags(None,tar)))
        for ev in events:
            if ev['kind']=='R3':
                target=ev['target']['chars']
                events_in_sentence=[v for v in fact_events if v['target']['chars'][0]<target[1] and v['target']['chars'][1]>target[0]]
                ev['fact']=[v['fact'] for v in events_in_sentence]
                ev['protected_facts']=sorted({a for v in events_in_sentence for a in v['protected_facts']})
                ev['review_status']='FORMAL_LEXICAL_WITH_FACT_REVIEW'
    return result,events

def accepted_r3_spans(text):
    from threshold500 import FRAGMENT,WORD,END
    groups=defaultdict(list)
    for x in FRAGMENT.finditer(text):
        end=END.match(text,x.end())
        words=tuple(v.casefold() for v in WORD.findall(x.group()))
        if end and len(words)>=4 and not (len(end.group())>=3 and set(end.group())=={'.'}):
            groups[words].append((x.start(),end.end()))
    return ((r[0],t) for r in groups.values() for t in r[1:])

def stats(rows):
    rev=[r for r in rows if r['review_status']=='REVIEWED']
    rs=sum(r['R3_evaluable'] for r in rows)
    result=dict(n=len(rows),reviewed=len(rev),pending=len(rows)-len(rev),unjudgeable=sum(r['review_category']=='E' for r in rev),
                R1=sum(r['R1'] for r in rows),R2=sum(r['R2'] for r in rows),R3=sum(r['R3'] for r in rows),
                R1_R2_n=sum(r['lexical_evaluable'] for r in rows),
                R3_n=rs,raw_adjacent=sum(r['raw_adjacent'] for r in rows),
                semantic_any=sum(r['review_category'] in ('B','C','D','F') for r in rev),
                semantic_pure=sum(r['review_category']=='C' for r in rev))
    result.update({k:sum(r[k] for r in rev) for k in METRICS})
    result.update({f'{k}_events':sum(r[f'{k}_events'] for r in rows) for k in ('R1','R2','R3')})
    result['R3_pairs']=sum(r['R3_pairs'] for r in rows)
    result['semantic_redundancy']=result['repeated_determinate']/result['determinate'] if result['determinate'] else None
    return result

def fulltext_bank(events,texts):
    group=defaultdict(list)
    for e in events:
        i=e['review_key']
        dedup=(i,e['kind'],e['target']['chars'],e['reference']['chars'] if e['reference'] else None,json.dumps(e['fact']))
        group[dedup].append(e)
    for copies in group.values():
        a=copies[0]
        yield dict(image_id=a['image_id'],review_key=a['review_key'],type=a['kind'],
                   fact=a['fact'],reference_sentence=a['reference']['text'] if a['reference'] else None,
                   target_sentence=a['target']['text'],original_description=texts[a['review_key']],
                   per_trajectory=copies)

def report(matrix,overview,bank_stats,examples):
    doc=['# EXP25-A · COCO500 两种阈值的重复与事实审核','',
         '**交付状态。** 词面统计、轨迹核验和样本库已完成。图像语义统计仅覆盖下表列出的已审输出，待审输出继续保留在队列中。','',
         '两组使用同一公开 final500、LLaDA-V、L256/B32 和相同图像描述 Prompt，按活动块执行原生阈值解码。COCO100 的 0.90 作为历史参照。EXP25-A 未增加 GPU Forward。','',
         '## 1. 词面重复','',
         '| 面板 | 全部 | R1 图 / 事件 | R2 图 / 事件 | R3 图 / 副本 / 句对 |','|---|---:|---:|---:|---:|']
    for r in matrix:
        doc.append(f'| {r["arm"]} | {r["n"]} | {r["R1"]}/{r["R1_R2_n"]} · {r["R1_events"]} | {r["R2"]}/{r["R1_R2_n"]} · {r["R2_events"]} | {r["R3"]}/{r["R3_n"]} · {r["R3_events"]} · {r["R3_pairs"]} |')
    doc+=['','R1/R2 事件按内容词检测规则计数。R3 副本是每组相同句子中首份以外的额外副本，句对则统计所有相同句子的两两组合。词面重复与事实提及分别计数。','',
          '## 2. 语义复述、事实保护与审核分母','',
          '| 面板 | 已审 / 全部 | 广义 / 纯语义图 | 混合句 | 确定重复 / 可判定提及 | 冗余率 | 独立正确事实 | 必要 / 不可核实 / 全文不可判图 / 不可解析残串 |',
          '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in matrix:
        rate=f'{r["semantic_redundancy"]:.1%}' if r['semantic_redundancy'] is not None else '—'
        doc.append(f'| {r["arm"]} | {r["reviewed"]}/{r["n"]} | {r["semantic_any"]} / {r["semantic_pure"]} | {r["mixed_sentences"]} | {r["repeated_determinate"]}/{r["determinate"]} | {rate} | {r["unique_supported"]} | {r["necessary"]} / {r["unverifiable"]} / {r["unjudgeable"]} / {r["unparsed_segments"]} |')
    doc+=['',f'两组共 {overview["unique_outputs"]} 份唯一图文内容，待审 {overview["unique_pending"]} 份。'
          f'与历史 COCO100 同图 {overview["overlap_coco100"]} 张。双阈值完全一致的输出有 {overview["identical_paired_outputs"]}/500 张，'
          f'共享同一内容标识，各组分别保留轨迹。',
          '',
          '历史标注来自 EXP4 助手结合原图与全文逐项审核。仅图像 SHA、完整正文和正文 Token IDs 均一致时复用。'
          '已审子集的语义统计只能描述该子集，COCO500 总体语义复述率及冗余率待全量审核。未审词面阴性仍留在队列。','',
          '混合句指同一审核句段中并存重复命题和首次出现的受支持事实。EXP20 的 T3 另设可修复性条件。','',
          '## 3. 原生轨迹与样本库','',
          '两阈值各 500 条原生路径均通过图像 SHA、配置、时间顺序、可见 Token、实际写入和最终状态核验。0.90 组有 48 条精确复用历史轨迹，'
          '0.80 组 500 条均由 EXP24 生成。部分输出的重新编码与原正文 IDs 不一致，相关事件保留文本坐标，Token 范围记为缺测。','',
          '| 样本库 | 独立图像 | 去重事件 | 带完整 Token 坐标的独立图 |','|---|---:|---:|---:|']
    for x in bank_stats:
        doc.append(f'| {x["bank"]} | {x["independent_images"]} | {x["unique_events"]} | {x["token_mapped_images"]} |')
    doc+=['','可用坐标表示终态内容能够映射到真实原生 Token。干预资格仍取决于活动块、可写状态及预算。', '']
    paired_analysis=H/'paired_analysis.md'
    if paired_analysis.is_file():
        doc.extend([paired_analysis.read_text().strip(),''])
    doc.extend(['### 代表案例',''])
    for name,ex in examples.items():
        a=ex['reference_sentence']
        b=ex['target_sentence']
        doc.append(f'- {name}，图 {ex["image_id"]}，{a.strip()+" → " if a else ""}{b.strip()}')
    doc+=['',
          '[并列图文案例及全文待审队列](review.html) · [重复统计](counts_by_panel.csv) · [来源与重合](overlap.csv) · '
          '[逐路径核验](image_results.csv) · [轨迹核验凭据](evidence/ready.json) · [样本库](sample_bank/)','']
    screening=H/'semantic_sentence_candidates.jsonl.gz'
    if screening.is_file():
        screen_rows=list(lines(screening))
        unique_screened=len({x['review_key'] for x in screen_rows})
        doc.extend([f'CPU 句对筛查共为 {unique_screened} 份输出记录 {len(screen_rows):,} 条候选。'
                    '这些模型分数和类别仅供排定审核顺序，不计入原图审核分母。',
                    '[自动候选](semantic_sentence_candidates.jsonl.gz) · [审核协议](REVIEW_PROTOCOL.md)',''])
    (H/'EXP25_A_REPORT.md').write_text('\n'.join(doc))

def render(queue,summary):
    rows=[]
    for x in queue:
        flags_text=' '.join(c for c in ('R1','R2','R3') if x[c]) or '无词面命中'
        src=f'../EXP24/EXP-B-Frozen-COCO500/images/COCO_val2014_{x["image_id"]:012d}.jpg'
        fragments=x.get('representative_events',[])
        examples=''.join(f'<li>{escape(z["reference_sentence"] or "")} → {escape(z["target_sentence"])}</li>' for z in fragments)
        rows.append(f'<details><summary>{x["image_id"]} · {escape(x["arms"])} · {x["review_status"]} · {flags_text}</summary>'
                    f'<img loading="lazy" alt="COCO {x["image_id"]}" src="{src}"><ul>{examples}</ul><pre>{escape(x["text"])}</pre>'
                    f'<code>{x["review_key"]}</code></details>')
    title='EXP25-A · COCO500 双阈值原图审核'
    (H/'review.html').write_text(f'<!doctype html><html lang="zh"><meta charset="utf-8"><title>{title}</title>'
        '<style>body{max-width:74rem;margin:2rem auto;padding:0 1rem;font:16px system-ui}details{padding:0.7rem;border-bottom:1px solid #ccc}img{width:min(36rem,100%)}pre{white-space:pre-wrap}</style>'
        f'<h1>{title}</h1><p>{summary["unique_outputs"]} 份唯一内容，{summary["unique_pending"]} 份待审核。</p>'+''.join(rows)+'</html>')

def main():
    hist,all_native,panel=inputs()
    labels=reviews(hist)
    arm_text={'C6':'COCO500 0.90','C7':'COCO500 0.80'}
    metrics=[];events=[];unique={};overlap=set(hist)&set(panel)
    base=[process(dict(x,config='COCO100 0.90'),labels[key(x)],True)[0] for x in hist.values()]
    for p in all_native:
        uid=key(p);label=labels.get(uid)
        row,ee=process(p,label)
        metrics.append(row);events.extend(ee)
        first=unique.setdefault(uid,dict(image_id=p['image_id'],review_key=uid,text=p['text'],review_status=row['review_status'],
                                         R1=row['R1'],R2=row['R2'],R3=row['R3'],arms=[]))
        first['arms'].append(p['config'])
    bank=list(fulltext_bank(events,{u:r['text'] for u,r in unique.items()}))
    groups={
        'R3':lambda e,v:e['type']=='R3',
        'pure_semantic':lambda e,v:e['type']=='SEMANTIC_REPEAT' and v.get('pure_semantic_output'),
        'mixed_facts':lambda e,v:e['type']=='SEMANTIC_REPEAT' and bool(v['protected_facts']),
        'cross_block':lambda e,v:e['type']!='NORMAL_SUPPORTED_FACT' and v.get('reference_target_cross_block'),
        'normal':lambda e,v:e['type']=='NORMAL_SUPPORTED_FACT',
    }
    bank_stats=[]
    examples={}
    bank_dir=H/'sample_bank'
    bank_dir.mkdir(exist_ok=True)
    indexed=defaultdict(list)
    for v in bank:
        if v['type'] in ('R3','SEMANTIC_REPEAT'):
            indexed[v['review_key']].append(v)
    write_jsonl(bank_dir/'all_events.jsonl',bank)
    for name,rule in groups.items():
        filtered=[dict(e,per_trajectory=[v for v in e['per_trajectory'] if rule(e,v)])
                  for e in bank if any(rule(e,v) for v in e['per_trajectory'])]
        write_jsonl(bank_dir/f'{name}.jsonl',filtered)
        if filtered:
            examples[name]=filtered[0]
        for cfg in ('C6','C7'):
            views=[(x,v) for x in filtered for v in x['per_trajectory'] if v['config']==cfg]
            bank_stats.append(dict(bank=f'{name} · {cfg}',unique_events=len(views),
                                   independent_images=len({x['image_id'] for x,_ in views}),
                                   token_mapped_images=len({x['image_id'] for x,v in views
                                                           if v['target']['token_positions'] and (not v['reference'] or v['reference']['token_positions'])})))
        bank_stats.append(dict(bank=name,unique_events=len(filtered),
                               independent_images=len({x['image_id'] for x in filtered}),
                               token_mapped_images=len({x['image_id'] for x in filtered for v in x['per_trajectory']
                                                       if v['target']['token_positions'] and (not v['reference'] or v['reference']['token_positions'])})))
    hist_mixed=0
    for r in hist.values():
        facts=labels[key(r)]['facts']
        repeated={tuple(f['target_chars']) for f in facts if f['novelty']=='repeat'}
        protected={tuple(f['target_chars']) for f in facts if f['novelty']=='first' and f['visual_status']=='supported'}
        hist_mixed+=len(repeated&protected)
    matrix=[dict(arm='COCO100 0.90',mixed_sentences=hist_mixed,**stats(base))]
    for k,v in arm_text.items():
        mixed={(r['image_id'],tuple(r['target']['chars'])) for r in events
               if r['config']==k and r['kind']=='SEMANTIC_REPEAT' and r['protected_facts']}
        matrix.append(dict(arm=v,mixed_sentences=len(mixed),**stats([r for r in metrics if r['config']==k])))
    overview=dict(unique_outputs=len(unique),unique_pending=sum(r['review_status']=='PENDING' for r in unique.values()),
                  identical_paired_outputs=sum(len(r['arms'])==2 for r in unique.values()),
                  overlap_coco100=len(overlap),independent_images=len(panel),gpu_forward=0)
    queue=[]
    for u,x in sorted(unique.items(),key=lambda kv:(kv[1]['review_status']!='PENDING',not kv[1]['R3'],kv[1]['image_id'])):
        queue.append(dict(x,arms=', '.join(arm_text[c] for c in x['arms']),representative_events=indexed[u][:4]))
    write_jsonl(H/'review_queue.jsonl',queue)
    write_csv(H/'counts_by_panel.csv',matrix)
    write_csv(H/'image_results.csv',metrics)
    write_csv(H/'bank_summary.csv',bank_stats)
    write_csv(H/'overlap.csv',[dict(config=r['config'],image_id=r['image_id'],seen_in_coco100=r['image_id'] in overlap,
                                  exact_exp4_from_output=r['review_source']=='EXACT_EXP4_ORIGINAL_IMAGE_REVIEW',review_key=r['review_key'])
                               for r in metrics])
    (H/'progress.json').write_text(json.dumps(overview,indent=2)+'\n')
    render(queue,overview)
    report(matrix,overview,bank_stats,examples)
    print(json.dumps(overview),flush=True)

if __name__=='__main__':
    main()
