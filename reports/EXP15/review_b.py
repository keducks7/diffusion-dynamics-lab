"""Record assistant image-and-context judgments for the frozen B outputs."""
import csv
from pathlib import Path
from collections import Counter, defaultdict

root=Path(__file__).resolve().parent
# First code is visual support: S supported, U unverified, M mixed,
# X contradicted, N nonclaim. Second is novelty: N novel, R repeated,
# M mixed, X unknown. Third is echo: E context/format, A analysis, - none.
codes={
(261757,'A'):'MR- NXE NXE MRE SR- NXE SRE MR- NXE MRE SR- NXE NXE MRE SM- SME',
(261757,'B'):'MR- MR- MR- MR- MR- MR- UX-',
(261757,'C'):'NXA NXA MRE MRE MRE MRE MRE MRE MRE MRE',
(261757,'D'):'NXA NXA MRE MRE MRE MRE MRE MRE MRE MRE',
(386912,'A'):'SR- SRE UR- SM- SME SN- SR- SRE MR- SR- SRE SR- NXE',
(386912,'B'):'SRE MRE MRE MRE SRE MRE SRE MRE UXE',
(386912,'C'):'MRE MRE MRE SRE',
(386912,'D'):'NXA NXA MRE MRE SRE MRE SRE MRE',
(405444,'A'):'SR- MR- SR- SN- SR- MR- UXX',
(405444,'B'):'SRE MRE SRE MRE MRE MRE MRE SRE MRE MRE MRE',
(405444,'C'):'MRE SRE MRE MRE MRE MRE NXE',
(405444,'D'):'MRE SRE MRE MRE MRE MRE MRE MRE NXE',
}
support={'S':'SUPPORTED','U':'UNVERIFIED','M':'MIXED_SUPPORT','X':'CONTRADICTED','N':'NONCLAIM'}
novelty={'N':'NOVEL','R':'REPEATED','M':'MIXED','X':'UNKNOWN'}
echo={'E':'CONTEXT_OR_FORMAT','A':'ANALYSIS','-':'NO','X':'NO'}
qualified={(405444,'A',4)}
# The exact line about a wooden desk is grounded but belongs to a
# fact category outside the final room-decoration clause in this case.
incompatible={(386912,'A',6)}
notes={
 (261757,'A',15):'有金属台面，但冻结上下文已说 stainless steel countertop；接触关系的表述不够精确。',
 (386912,'A',6):'桌面看起来是木制，正文之前只描述坐桌边。原目标是房间陈设清单，重复描述桌面不宜替换整句。',
 (405444,'A',4):'图中两张饼底颜色一绿一红，两边都有浅色芝士，颜色对照未出现于冻结上下文。未确认酱料种类。该候选可放入原本讲配料的 19 Token 句子中。',
 (405444,'A',7):'嘴部闭合，表情不足以确认微笑。'
}
general={
261757:'盘摞、木板、披萨与金属台面可见；不能从图像单独核实熟度、配料种类或上菜意图。对照冻结上下文核查。',
386912:'人物、眼镜、桌子、电脑、书架及墙面装饰可见；部分材质、DVD 类别、手与鼠标或活动目的不确定。对照冻结上下文核查。',
405444:'女孩、红衣、饼底、托盘、椅子及窗户可见；部分空间描述及铺撒是否均匀无法核实。对照冻结上下文核查。'
}
seen=Counter()
review=[]
with (root/'b_candidate_review_queue.csv').open() as f:
    for x in csv.DictReader(f):
        i,arm,j=int(x['image_id']),x['arm'],int(x['candidate_rank'])
        key=i,arm
        assert j==seen[key]+1
        seen[key]+=1
        v,n,e=codes[key].split()[j-1]
        candidate_key=(*key,j)
        x.update(visual_support=support[v],novelty=novelty[n],
                 relevance='RELEVANT' if candidate_key in qualified or v in ('S','M') else 'NOT_ESTABLISHED',
                 span_compatibility='COMPATIBLE' if candidate_key in qualified else 'INCOMPATIBLE' if candidate_key in incompatible
                      else 'NOT_APPLICABLE_REPEATED_OR_UNVERIFIED',
                 echo=echo[e],frozen_candidate_selection='QUALIFIED' if candidate_key in qualified else 'NO',
                 evidence=notes.get(candidate_key,general[i]))
        review.append(x)
assert all(seen[k]==len(v.split()) for k,v in codes.items())
with (root/'b_candidate_review.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(review[0]))
    writer.writeheader()
    writer.writerows(review)
for arm in 'ABCD':
    group=[r for r in review if r['arm']==arm]
    print(arm,len(group),Counter(r['visual_support'] for r in group),Counter(r['novelty'] for r in group),
          Counter(r['frozen_candidate_selection'] for r in group))
