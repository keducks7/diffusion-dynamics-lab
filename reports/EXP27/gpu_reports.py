"""Render status-aware reports from measured branch records and separate reviews."""
import csv,json,sys
from collections import Counter
from pathlib import Path
from statistics import median
H=Path(__file__).resolve().parent.parent
def csvrows(path):
    if not path.exists():return []
    with path.open() as f:return list(csv.DictReader(f))
def sel(rows,p):return [r for r in rows if p(r)]
def append_table(doc,rows,fields,titles):
    doc.extend(['| '+' | '.join(titles)+' |','|'+'|'.join(['---']*len(fields))+'|'])
    doc.extend('| '+' | '.join(str(r.get(k) or '—') for k in fields)+' |' for r in rows)
    doc.append('')
def main(name):
    root=H/name
    raw=csvrows(root/'per_branch.csv')
    s=csvrows(root/'summary.csv')
    if not raw:return
    panel=json.loads((root/'frozen_panel.json').read_text())
    if name=='EXP27':
        phase='已完成' if len(sel(raw,lambda r:r['arm']=='A'))==len(panel['panel']) and len(raw)==6*len(panel['panel']) else '进行中'
        doc=['# EXP27 · 持续抑制 R3 重复','',f'**{phase}。** TH0.90 冻结 {len(panel["panel"])} 张新 COCO500 图，先进行三图烟测。选择同时满足完整目标已写入、仍位于本活动块、存在原生下一轮的状态。优先短原生后缀以限制测量成本。这批终局状态属于机制面板。','',
          'A 原生复现，B 普通整句撤销，C 对目标位置硬禁止旧 ID，D 固定 logit 减 2，E 用当前 Margin +0.01 压低旧 Top-1，F 仅在将写成原完整序列时限制其中一个位置。干预从同一已校验状态开始。各抑制臂持续到对应位置提交或名义块预算耗尽。F 每轮复查完整序列，只有计划的写入会完成该序列才触发。','',
          '反事实续推和原生前缀共同构成总 NFE。显式撤销和 GPU 物理 Forward 单列。下表只在完整且未提前 EOT 的输出中评价词面和质量。','']
        append_table(doc,s,('arm','branches','complete','target_lexical_removed','full_R3_pair_reduced','other_r3_worsened','strict_quality','quality_pending','complete_extra_nfe_mean'),
                     ('实验臂','已记录','全文完整','指定词面去除','全文 R3 句对减少','其他重复句增多','严格保质','待图文审阅','平均额外 NFE（完整）'))
        doc+=['| 臂 | 已提交替代 Top-1 | 有抑制的轮数中位数 | 完整且不超过原生实际 NFE |',
              '|---|---:|---:|---:|']
        for arm in sorted(set(r['arm'] for r in raw)):
            q=sel(raw,lambda r:r['arm']==arm)
            vals=[int(r['restricted_rounds']) for r in q if r.get('restricted_rounds')]
            doc.append(f'| {arm} | {sum(int(r.get("alternative_written") or 0) for r in q)} | {median(vals) if vals else "—"} | '
                       f'{sum(r["status"]=="MEASURED_COMPLETE" and r["physical_no_more_than_native"]=="True" for r in q)} |')
        doc.extend(['','写入统计的单位是位置，表中成功及成本对照的单位为图像。旧 ID 被禁用后可以用同义词重新表达原命题，或只改变标点从而避开闭合句检测。图文审阅与词面判定分别保存在逐分支数据中。真实计时为从冻结状态到续推终点，不包含已归档前缀的推理时间。',''])
    else:
        combos=sel(raw,lambda r:r['arm'] in ('C','D','E','F'))
        doc=['# EXP28 · 在线跨块 Remask 与预算内修复','',f'冻结 {len(panel["panel"])} 张与 EXP27 不重叠的新 COCO500 图。实际总 NFE 上限等于各图原生实际 NFE。撤销范围仅为指定目标词元，允许明确列出的历史 MASK 挂到随后活动块的合法集合。未强制填充，预算耗尽时残留正文 MASK 直接判失败。','',
          'Oracle 四阶段的目标坐标来自归档。precommit 在首次完整提示时目标尚无已提交 Token，因此该臂 K=0。正向对照从 F1 枚举完整 Virtual，应用第一个同时满足参考已提交、目标部分已写、当前 Planned 触及目标的候选。选位只读取相应帧和以往证据。已打开的活动块可运行等价时共享同一真实路径。','']
        append_table(doc,s,('arm','mode','timing','branches','complete','strict_within_budget','target_lexical_removed','full_R3_pair_reduced','strict_quality','quality_pending'),
                     ('臂','块权限','触发','分支','全文完整','实际 NFE 合规且完整','目标词面去除','全文 R3 句对减少','严格保质','待审'))
        doc.extend(['**组合臂。** '+ ('已记录了 '+str(len(combos))+' 条组合尝试。' if combos else '当前数据中尚无可验收的组合尝试。'),
                    '', '终态包含未填 MASK 或比原生更早 EOT 的分支均从完整成功分母排除。额外诊断 Forward 单列。因输入及块调度完全相等而重用历史尾段时，原生逻辑轮次仍计入实际预算的实验对照口径，物理 Forward 单列。',''])
    doc+=['[逐图配对和成本](per_branch.csv) · [完整汇总](summary.csv) · [冻结面板](frozen_panel.json) · [原图和逐版全文](quality_review.html) · [真实运行证据](evidence/)','']
    extra=root/'review_conclusions.md'
    if extra.exists():doc.extend([extra.read_text(),''])
    (root/f'{name}_REPORT.md').write_text('\n'.join(doc))
for n in sys.argv[1:] or ('EXP27','EXP28'):main(n)
