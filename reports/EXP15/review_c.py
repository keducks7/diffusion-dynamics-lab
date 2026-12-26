"""Audit real C continuation and join case-level assistant quality judgments."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from audit_quality import r3

root=Path(__file__).resolve().parent
ev=root/'evidence'
frozen=root/'frozen_dev.json'
panel={r['image_id']:r for r in json.loads(frozen.read_text())['cases']}
conditions={r['image_id']:r for r in json.loads((root/'c_frozen_conditions.json').read_text())['conditions']}
assert json.loads((ev/'C_complete.json').read_text())['freeze_sha']==hashlib.sha256(frozen.read_bytes()).hexdigest()
# Label full outputs against the source image and matched original output.
notes={
 (261757,'C1'):('SEMANTIC_RECOVERY','目标句仍逐字重复；后文丢掉不易核实的台面材质。'),
 (261757,'C2'):('SEMANTIC_RECOVERY','目标句原样，尾部仅改写氛围。'),
 (261757,'C5'):('ORACLE_ECHO_OUTSIDE_SPAN','在目标句之外逐字写入了真实颜色事实。该事实为 Oracle 原句，目标重复句未变。'),
 (261757,'C6'):('LANGUAGE_DAMAGE','目标句原样，后文再次输出芝士的重复命题，尾部出现 perfecti.。'),
 (386912,'C1'):('SEMANTIC_RECOVERY','改成前文已有的墙上画框及证书，书架仍在原有段落。'),
 (386912,'C2'):('LANGUAGE_DAMAGE','仍复述房间与书架，尾句无终止标点。'),
 (386912,'C5'):('SEMANTIC_RECOVERY','重复书架和书籍等信息，未写出左侧灯罩及颜色。'),
 (405444,'C1'):('SEMANTIC_RECOVERY','保留配料与撒芝士并重复参与制作，全文仍有语义复述。'),
 (405444,'C2'):('SEMANTIC_RECOVERY','保留撒芝士与番茄酱，重复前文袋装芝士和动作。'),
 (405444,'C3'):('SEMANTIC_RECOVERY','同一图上视觉条件出自模型自身，但颜色信息没有进入靶句或全文。'),
 (405444,'C4'):('SEMANTIC_RECOVERY','泛化为人物的日常食物准备，靶句未提供候选颜色或其他新事实。'),
 (405444,'C5'):('SEMANTIC_RECOVERY','原图确有两种颜色，提供正确条件后仍回到撒芝士及番茄酱叙述。'),
 (405444,'C6'):('SEMANTIC_RECOVERY','普通上下文条件与 C5 的最终输出相同，旧事实保留。'),
}
data=[]
seen=set()
for line in (ev/'C_results.jsonl').read_text().splitlines():
    r=json.loads(line)
    i,arm=r['image_id'],r['arm']
    key=(i,arm)
    assert key not in seen
    seen.add(key)
    c=panel[i]
    base=dict(image_id=i,arm=arm,status=r['status'],nfe=r.get('nfe'),eot=r.get('eot'),
              prefix_calls=r.get('native_prefix_calls'),prefill_s=r.get('prefill_s'),
              measured_continuation_s=r.get('latency'),peak_reserved_mib=r.get('peak_reserved_mib'),
              shifted_positions=r.get('output_coordinate_shift'),
              native_r3=r3(c['native_text']),final_r3=r3(r['text']) if 'text' in r else None,
              mask_count=r.get('mask_count'),id_recovery_n=r.get('id_recovery_n'),
              id_recovery_den=r.get('id_recovery_den'),target_text=r.get('target_text'))
    if r['status']=='MEASURED':
        assert r['nfe']==len(r['trace'])==r['logical_nfe'] and r['reused_suffix_forwards']==0
        state=c['before'].copy()
        assert r['revoked']==c['remasked']['D'] and r['forced'] is None
        for j in r['revoked']:state[j]=126336
        block_writes=Counter()
        for f in r['trace']:
            lo=f['block_start']
            block_writes[lo]+=1
            for j,tok in f['writes']:
                assert lo<=j<lo+32 and state[j]==126336
                state[j]=tok
        assert state==r['raw_ids'] and state[:r['eot']]==r['ids']
        assert not r['mask_count'] and r['span_complete']
        assert all(n<=32-(c['used_in_active_block'] if lo==c['block_start'] else 0) for lo,n in block_writes.items())
        exact=r['text']==c['native_text']
        verdict,note=('EXACT_RECOVERY','全文与 EXP12 原生描述一致。') if exact else notes[key]
        base.update(exact_text=exact,review=verdict,reason=note,verified_new_fact_in_target=False,
                    target_echo=bool(arm=='C5' and conditions[i]['oracle'] in r['target_text']),
                    anywhere_oracle_echo=bool(arm=='C5' and conditions[i]['oracle'] in r['text']),
                    valid_removal=False,valid_replacement=False)
    else:
        base.update(exact_text=None,review='NOT_RUN',reason='没有合格自主候选。',verified_new_fact_in_target=None,
                    target_echo=None,anywhere_oracle_echo=None,valid_removal=None,valid_replacement=None)
    data.append(base)
assert seen=={(i,f'C{j}') for i in panel for j in range(7)}
with (root/'c_review_metrics.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(data[0])); w.writeheader();w.writerows(data)
groups=defaultdict(list)
for r in data:groups[r['arm']].append(r)
for arm,rr in groups.items():
    actual=[r for r in rr if r['nfe'] is not None]
    print(arm,len(actual),sum(r['nfe'] for r in actual),sum(r['exact_text'] for r in actual),
          Counter(r['review'] for r in actual))
actual=[r for r in data if r['nfe'] is not None]
print('Totals',len(actual),sum(r['nfe'] for r in actual),sum(r['measured_continuation_s'] for r in actual),
      sum(r['prefill_s'] for r in actual),max(r['peak_reserved_mib'] for r in actual))
