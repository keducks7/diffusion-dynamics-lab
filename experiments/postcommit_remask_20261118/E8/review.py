"""Join image-grounded review facts and produce the source-image review panel."""
import base64
import csv
from html import escape
from collections import defaultdict
from freeze_panel import HERE,IMAGE_DIR,read,save,sha,csv_out
from analyze_length import CODES

def main():
    facts=read(HERE/'quality_facts.json')
    assert sha(HERE/'quality_facts.json')==read(HERE/'quality_facts_seal.json')['sha256']
    panel=read(HERE/'panel.json')['panel']
    p=HERE/'e8_length_generation.jsonl'
    import json
    texts=[json.loads(x) for x in p.read_text().splitlines()]
    by={(z['panel_index'],f"L{z['L']}_S{z['S']}"):z for z in texts}
    annotations={}
    with (HERE/'review.tsv').open() as f:
        for row in csv.DictReader(f,delimiter='\t'):
            key=(int(row['image']),row['config'])
            assert key not in annotations and None not in row and all(row[k] is not None for k in row)
            annotations[key]=row
    assert len(annotations)==len(by)==120 and annotations.keys()==by.keys()
    metric=[]
    coverage={}
    for key, notes in annotations.items():
        i,code=key
        terms=set(notes['covered'])
        assert terms<=set('ABCDE') and len(terms)==len(notes['covered'])
        matched=[x for k,x in zip('ABCDE',facts[i],strict=True) if k in terms]
        coverage[i,code]=terms
        z=by[key]
        metric.append(dict(case=z['case'],image_id=z['image_id'],panel_index=i,config=code,status='assistant_image_paired_review',
            num_supported_anchors=len(matched),anchor_den=5,matched_anchors=matched,anchor_mask=notes['covered'],
            has_observed_conflict=bool(notes['contradicted']),conflicting_claims=notes['contradicted'],
            uncertain_claims=notes['uncertain'],other_grounded_detail=notes['other_grounded_detail'],
            redundant_or_generic=notes['redundant_or_generic']))
    for m in metric:
        i,code=m['panel_index'],m['config']
        reference=coverage[i,'L128_S32']
        bits=coverage[i,code]
        m.update(added_anchor_from_L128=len(bits-reference),lost_anchor_from_L128=len(reference-bits))
    metric.sort(key=lambda r:(r['panel_index'],CODES.index(r['config'])))
    csv_out('e8_visual_fact_coverage.csv',metric)
    save('review_stats.json',dict(rows=metric,factual_anchor_definition_sha256=sha(HERE/'quality_facts.json'),
        note='Five image-grounded anchors per image. The assistant read generated text against the source image. Coverage is panel-specific. Conflicts are selected explicit examples and are not exhaustive error annotations.'))
    doc=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>E8 图文审阅</title>',
        '<style>body{font:15px system-ui;max-width:1050px;margin:2rem auto;padding:0 1em}img{max-width:min(100%,440px);max-height:430px}'
        'article{padding:1em;border:1px solid #ddd;margin:.6em 0}.description{white-space:pre-wrap}</style>',
        '<h1>E8 逐图事实和生成结果</h1><p>每图五项预先记录的可见事实。展开候选可见长度条件、核对记录与原始完整描述。</p>']
    for s in panel:
        i=s['panel_index']
        q=IMAGE_DIR/s['image']
        assert sha(q)==s['image_sha256']
        img=base64.b64encode(q.read_bytes()).decode()
        doc.append(f'<section><h2>{s["case"]}</h2><img src="data:image/jpeg;base64,{img}" alt="{s["image"]}"><ol>')
        doc.extend(f'<li>{escape(fact)}</li>' for fact in facts[i])
        doc.append('</ol>')
        for m in (r for r in metric if r['panel_index']==i):
            text=by[i,m['config']]['text']
            doc.extend([f'<article><details><summary>{m["config"]} · {m["num_supported_anchors"]}/5</summary>',
                        f'<p class="description">{escape(text)}</p>',
                        f'<p>冲突或错误示例 {escape(m["conflicting_claims"])}</p>',
                        f'<p>不确定 {escape(m["uncertain_claims"])}</p>',
                        f'<p>其他细节 {escape(m["other_grounded_detail"])}</p>',
                        f'<p>重复和泛化陈述 {escape(m["redundant_or_generic"])}</p></details></article>'])
        doc.append('</section>')
    (HERE/'e8_case_review.html').write_text('\n'.join(doc+['</html>']))
    # Augment only the independent E8 data export with reviewed evidence.
    review_index={(r['panel_index'],r['config']):r for r in metric}
    with p.open('w') as f:
        for r in texts:
            r['visual_review']=review_index[r['panel_index'],f"L{r['L']}_S{r['S']}"]
            f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')

if __name__=='__main__':main()
