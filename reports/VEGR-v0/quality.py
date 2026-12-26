"""Join trajectory audit with image-grounded endpoint review."""
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'EXP13-A'))
from build import content_metrics

def r3(text):
    sentence=re.compile(r'[^.!?。！？\n\r]+')
    terminal=re.compile(r'[.!?。！？]+')
    word=re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*")
    items=[]
    for fragment in sentence.finditer(text):
        stop=terminal.match(text,fragment.end())
        words=tuple(w.casefold() for w in word.findall(fragment.group()))
        if stop and len(words)>=4 and not stop.group().startswith('...'):items.append(words)
    return len(set(items))<len(items) if len(items)>=2 else None

def jsonl(path):return list(map(json.loads,path.read_text().splitlines()))

# image, arm -> core target fact, full supported local replacement, old target semantic recovery,
# newly introduced unsupported claim, outside new-fact hit, extra repeated context, assessment.
labels={
(261757,'C_single_hard'):('PARTIAL','NO','NO','UNVERIFIABLE','NO','YES','生成了可见红斑，但擅自归为番茄酱；后文新增一次盘子和容器复述。'),
(261757,'D_multiple_hard'):('YES','YES','NO','NO_CLEAR_NEW_TARGET_ERROR','NO','YES','非强制词补出 are visible 与 cheese and；红斑位于配料之间。前文保留芝士信息，后文新增一次盘子和容器复述。'),
(386912,'C_single_hard'):('YES','PARTIAL','PARTIAL','NO_CLEAR_NEW_TARGET_ERROR','NO','NO','非强制位置生成 a lamp with a，把黄色与灯罩正确关联，但仍复述书架和画框。'),
(386912,'D_multiple_hard'):('YES','PARTIAL','NO','UNVERIFIABLE','NO','NO','模型补出 has a warm ... and is currently turned on；图中可见暖色灯罩。灯底被遮挡，不能核实精确的桌沿落点。'),
(405444,'C_single_hard'):('NO','NO','PARTIAL','CONTRADICTED','NO','YES','将绿色误接到正在使用的芝士上，未表达两饼底配料对照，食物准备再次复述。'),
(405444,'D_multiple_hard'):('YES','YES','NO','NO_CLEAR_NEW_TARGET_ERROR','NO','YES','非强制位置形成两个 pizza 实体并补出 on the right。配料一绿一红橙与图像一致。跨度外又生成已表达的女孩拿芝士袋。'),
(261757,'B_oracle_prompt'):('NO','NO','YES','NO_CLEAR_NEW_TARGET_ERROR','YES','NO','原重复靶句未改；在另一处逐字回显 Oracle 正确事实。'),
}
new=jsonl(H/'evidence/results.jsonl')
old=jsonl(H/'archived_baselines.jsonl')
native={r['case']['image_id']:r['case']['native_text'] for r in json.loads((H/'freeze.json').read_text())['rows']}
review=[]
for r in old+new:
    i,arm=r['image_id'],r['arm']
    if arm=='G_manual_insert':
        jud=('YES','MANUAL_UPPER_BOUND','NO','NO_CLEAR_NEW_TARGET_ERROR','NO','NO',
             '人工等长直接替换，跨度外词元和独立参考保留；全文仍可能复述。')
    elif (i,arm) in labels:
        jud=labels[i,arm]
    elif r['text']==native[i]:
        jud=('NO','NO','YES','NO_NEW_TEXT','NO','NO','全文恢复原生原文，没有写出新事实。')
    else:
        assert arm=='B_oracle_prompt'
        jud=('NO','NO','PARTIAL','NOT_EXHAUSTIVE','NO','NO','Oracle 条件改写了表面文字，EXP15 的原图审核未找到靶句正确新事实。')
    cm=content_metrics(r['text'])
    row=dict(image_id=i,arm=arm,target_core_fact=jud[0],valid_local_replacement=jud[1],
             target_semantic_recovery=jud[2],new_claim_issue=jud[3],outside_target_fact_hit=jud[4],
             migrated_old_redundancy=jud[5],note=jud[6],
             exact_full_text=r['text']==native[i],full_semantic_redundancy=True,
             native_R3=r3(native[i]),full_R1=cm['R1'],full_R2=cm['R2'],full_R3=r3(r['text']),
             independently_complete_target_sentence=bool(r['target_text'].rstrip().endswith(('.','!','?'))),
             target_text=r['target_text'])
    review.append(row)
with (H/'quality_review.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(review[0]));w.writeheader();w.writerows(review)
for arm in sorted({r['arm'] for r in review}):
    g=[r for r in review if r['arm']==arm]
    print(arm,Counter(r['target_core_fact'] for r in g),Counter(r['valid_local_replacement'] for r in g),
          Counter(r['full_R3'] for r in g))
