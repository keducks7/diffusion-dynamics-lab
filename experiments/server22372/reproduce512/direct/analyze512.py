"""Read-only table comparison. Completion deliberately excludes pending quality review."""
from pathlib import Path
import json,sys
R=Path('/root/likeda');D=R/'reproduce512_20261111/direct_formal_user_20261111';P=R/'study_20261108/dLLM-dVLM-Phenomena'
sys.path[:0]=[str(P/'eval'),str(P/'experiments/p4'),str(P/'experiments/p2p3')]
import repeat_metrics as RM
from common import spans
from analyze_editing import content_metrics
images=json.loads((D/'images500.json').read_text())['files'];results=[]
for t in json.loads((D/'tasks.json').read_text()):
 if t['phase']!='formal500':continue
 marker=Path(t['out'])/'complete.json'
 if not marker.exists():continue
 complete=json.loads(marker.read_text());rows=[json.loads(l) for l in Path(complete['output']).read_text().splitlines() if l.strip()];assert len(rows)==500 and [r['image'] for r in rows]==images
 metrics=[RM.sample_metrics(r['ids'],126348) for r in rows];pooled=sorted(n for r in rows for n in RM.run_lengths(RM.strip_layout(RM.trim_at_eot(r['ids'],126348))))
 content=[content_metrics(r['text']) for r in rows]
 results.append(dict(arm=t['arm'],length=t['length'],**RM.aggregate(metrics),pooled_MRL=max(pooled,default=0),pooled_ARL=sum(pooled)/len(pooled) if pooled else 0,pooled_p95RL=RM._quantile(pooled,.95),raw_phrase_R2_count=sum(bool(spans(RM.trim_at_eot(r['ids'],126348),126336)[1]) for r in rows),content_metrics=content,reused=complete['reused'],new_generated=complete['new_generated'],quality_pending=True))
averages=[]
for arm in sorted({x['arm'] for x in results}):
 group=[x for x in results if x['arm']==arm]
 if {x['length'] for x in group}=={64,128,512} and len(group)==3:
  fields=['ARR_mean_pct','SRR','pooled_MRL','pooled_ARL','pooled_p95RL']
  averages.append(dict(arm=arm,lengths=[64,128,512],**{k:sum(x[k] for x in group)/3 for k in fields},definition='Arithmetic mean of the three length-level metrics; run statistics pooled within each length first.'))
out=dict(complete_formal_conditions=len(results),target_conditions=5,results=results,averages=averages,all_GPU_data_complete=len(results)==5,quality_pending=True,overall_complete=False,metric_boundary='ARR/SRR use saved content-token evaluator; run lengths pooled for paper table. Raw adjacent metrics kept separately. No semantic quality inferred from zero ARR.')
(P/'outputs/cotapp500_L512_fresh_22372_20261111/analysis.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
lines=['# 22372全新L512固定500图复现与相邻同Token强基线','','配置：LLaDA-V+dLLM-Cache，固定coco500_final，L=B=Steps为512，seed0/temp0/batch1。保留原名单筛选元数据及版本对应限制。','',f'正式计算完整{len(results)}/5条件；图像描述质量评审待完成，整体尚未完成。','','|方法|L|n|ARR%|SRR%|MRL|ARL（全部重复串）|p95RL|复用/新生成|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for x in results:lines.append(f"|{x['arm']}|{x['length']}|500|{x['ARR_mean_pct']:.4f}|{100*x['SRR']:.1f}|{x['pooled_MRL']}|{x['pooled_ARL']:.3f}|{x['pooled_p95RL']:.3f}|{x['reused']}/{x['new_generated']}|")
if averages:
 lines += ['', '|方法|Avg. ARR%|Avg. SRR%|Avg. MRL|Avg. ARL|Avg. 95pRL|', '|---|---:|---:|---:|---:|---:|']
 for x in averages:lines.append(f"|{x['arm']}|{x['ARR_mean_pct']:.4f}|{100*x['SRR']:.3f}|{x['pooled_MRL']:.3f}|{x['pooled_ARL']:.3f}|{x['pooled_p95RL']:.3f}|")
 lines += ['', 'Avg.为64、128、512三个长度各项指标的算术平均；仅三个长度各500图全部齐备时报告，不跨长度重新混合重复串。']
lines+=['','强基线的raw相邻重复为0只说明硬约束成立；仍需看内容短语/整句循环、图像事实一致性、细节和连贯性，不能以此替代论文质量评估。本轮全部为22372新结果；共享GPU/负载，时间不作为完整500图的严格吞吐。','', '所有5条件计算后，还需固定图像ID配对和盲评；不生成整体完成marker。']
(P/'reports/COTAPP512_FRESH_22372.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(dict(complete_formal_conditions=len(results),quality_pending=True,overall_complete=False)))
