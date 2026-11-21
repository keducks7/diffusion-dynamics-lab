"""Select one distinct original image per review stratum from the archived P5-V panel."""
import gzip
from html import escape
import random
from pathlib import Path

from audit_trajectory import BASE, HERE, read, sha, write
from e1 import spans

P5=BASE/'sources/p5v'
SEED=20261118


def main():
    source=read(P5/'source_manifest.json')
    cases={r['case_id']:r for r in map(__import__('json').loads,(BASE/'e1_cases.jsonl').read_text().splitlines())}
    prior={r['case']:r for r in read(BASE/'quality_blind_packet.json')}
    prior_key=read(BASE/'quality_unblinding_key.json')
    available=[]
    for entry in prior_key:
        case=cases[entry['case_id']]
        relative=f"n100/{case['condition']}/attempt1/{case['source_index']:03d}.json.gz"
        blob=(P5/relative).read_bytes()
        assert sha(blob)==entry['source_sha256']==source[relative]['sha256']
        assert sha((BASE/case['image_path']).read_bytes())==case['image_sha256']
        records=__import__('json').loads(gzip.decompress(blob))['records']
        views={r['visual_condition']:r for r in records if r['arm']=='Repetition-aware Remask' and r['extra_nfe']==4}
        real=views['Real Image']
        assert all(r['positions']==real['positions'] for r in views.values())
        before=tuple(bool(real['content_before'][k]) for k in ('R1','R2','R3'))
        after=tuple(bool(real['content_after'][k]) for k in ('R1','R2','R3'))
        same_label=before==after and real['raw_ids_before']!=real['raw_ids_after']
        flags={'word_repaired':any(before[:2]) and not any(after[:2]),
            'word_unrepaired':any(before[:2]) and any(after[:2]),
            'token_changed_same_label':same_label,
            'real_control_differs':any(r['raw_ids_after']!=real['raw_ids_after'] for r in views.values()),
            'sentence_retained':any(e['type']=='S' for e in case['events']) and
                                any(e['type']=='S' for e in spans(real['metrics_after']['text']))}
        available.append((entry,case,views,flags))
    used=set()
    selected=[]
    key=[]
    for step,stratum in enumerate(['word_repaired','word_unrepaired','token_changed_same_label',
                                    'real_control_differs','sentence_retained'],1):
        entry,case,views,_=next(e for e in available if e[1]['image_id'] not in used and e[3][stratum])
        used.add(case['image_id'])
        obs=prior[entry['blind_id']]['texts'].copy()
        assert len(obs)==4
        sources=entry['labels']
        for caption in obs:
            view,arm,budget=sources[caption['label']]
            assert budget==4
            truth=case['original_text'] if arm=='No Repair' else views[view]['metrics_after']['text']
            assert truth==caption['text']
        random.Random(f'{SEED}:e3 visual:{step}').shuffle(obs)
        anon=f'V{step:02d}'
        mapping={chr(65+i):sources[row['label']] for i,row in enumerate(obs)}
        selected.append(dict(review_id=anon,image_path=case['image_path'],
                             captions=[dict(label=chr(65+i),text=row['text']) for i,row in enumerate(obs)]))
        key.append(dict(review_id=anon,original_panel_id=entry['blind_id'],case_id=case['case_id'],
                       image_id=case['image_id'],image_sha256=case['image_sha256'],
                       stratum=stratum,mapping=mapping,source_sha256=entry['source_sha256']))
    assert len(used)==5
    write(HERE/'e3_visual_packet.json',selected)
    write(HERE/'e3_visual_unblinding_key.json',key)
    body=['<!doctype html><meta charset="utf-8"><title>E3 P5-V 图像事实审阅</title>',
          '<style>body{font:16px system-ui;color:#182338;max-width:960px;padding:0 18px;margin:30px auto} img{max-width:min(100%,440px)} article{background:#f2f5f8;padding:12px;margin:12px 0;border-radius:8px;white-space:pre-wrap} section{margin-bottom:32px} textarea{width:95%;min-height:80px}</style>',
          '<h1>P5-V 匿名事实审阅</h1><p>四个候选标签随机排列。请独立核对对象、属性、数量和关系，记录事实、删减、幻觉、改写和谁更符合原图。人工记录状态为待审。</p>']
    for case in selected:
        body.append(f'<section><h2>{case["review_id"]}</h2><img src="../{escape(case["image_path"])}" alt="{case["review_id"]}">')
        for row in case['captions']:
            body.append(f'<article><b>{row["label"]}</b> {escape(row["text"])}</article>')
        body.append('<label>审阅记录<textarea placeholder="例如：B、D 漏写前景物体；C 新增了图中不可见的颜色。"></textarea></label></section>')
    (HERE/'e3_visual_review.html').write_text('\n'.join(body)+'\n')
    print('5 independent images and 20 anonymous texts')


if __name__=='__main__':
    main()
