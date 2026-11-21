"""Read-only, fixed-ID phase analysis; never marks all of P4-A complete."""
from pathlib import Path
import json,gzip,hashlib,statistics,datetime,argparse

def run(project,destination):
 A=project/'outputs/p4/a';images=json.loads(Path('/root/lkd/runtime_20261108/lladav_runview/images100.json').read_text())['files'];data={};sources={}
 for method in ['Vanilla','Cache','CoTA++']:
  folder=A/'n100'/f'{method}_B32_S32';marker=json.loads((folder/'complete.json').read_text());assert marker['n']==100 and marker['all_native_observer_ids_nfe_equal'] and marker['commit_scope_and_full_input_extent_audited']
  native=Path(marker.get('native_output',str(folder/'attempt1/native/outputs.jsonl')));rows=[json.loads(l) for l in native.read_text().splitlines() if l.strip()]
  summary=folder/'observed_summary.json'
  if not summary.exists():summary=Path(marker['observation_root']).parent/'observed_summary.json'
  samples=json.loads(summary.read_text())['samples'];assert [r['image'] for r in rows]==[s['image'] for s in samples]==images and len(set(images))==100
  assert all(s['passed'] and s['ids_equal'] and s['native_nfe']==s['observed_nfe']==32 and s['context_lengths_match'] and s['cross_block_observed'] and s['metrics']['termination']['unresolved_masks']==0 for s in samples)
  data[method]=dict(rows=rows,samples=samples);sources[method]=dict(native=str(native),native_sha256=hashlib.sha256(native.read_bytes()).hexdigest(),summary=str(summary),summary_sha256=hashlib.sha256(summary.read_bytes()).hexdigest(),marker=marker)
 # Independently audit the newly executed recovery gate+tail, while preserving the original63 SHA.
 folder=A/'n100/CoTA++_B32_S32';out=folder/'cards14_20261110';spec=json.loads((out/'images_gate3_and_tail.json').read_text());assert spec['preserved']==63
 original=folder/'attempt1/native/outputs.jsonl';assert hashlib.sha256(original.read_bytes()).hexdigest()=='f38f7fd21931c531d64859d01ad31e6deee1f6c05003488cbdc9db6275258793'
 replay=[json.loads(l) for l in (out/'attempt1/native/outputs.jsonl').read_text().splitlines()];assert len(replay)==40 and [r['image'] for r in replay]==spec['files']
 recovery_files=[]
 for i,row in enumerate(replay):
  path=out/'attempt1'/f'{i:03d}.json.gz'
  with gzip.open(path,'rt') as f:r=json.load(f)
  assert r['passed'] and r['image']==row['image'] and r['native_ids']==r['observed_ids']==row['ids'] and r['native_nfe']==r['observed_nfe']==32 and r['context_lengths_match'] and r['metrics']['termination']['unresolved_masks']==0
  assert r['formal_counted']==(i>=3)
  contexts={s['forward']:s['context'] for s in r['observations']['forwards']}
  for commit in r['commit_counts']:
   lo,hi=contexts[commit['forward']]['active_generated'];assert all(lo<=p<hi for p in commit['positions'])
  if i<3:
   with gzip.open(folder/'attempt1'/f'{i:03d}.json.gz','rt') as f:old=json.load(f)
   assert old['native_ids']==r['native_ids'] and old['native_nfe']==r['native_nfe']
  recovery_files.append(dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),formal_counted=i>=3))
 assert json.loads((out/'replay3_passed.json').read_text())['native_observer_saved_ids_nfe_equal']
 def mean(values):return statistics.mean([x for x in values if x is not None])
 aggregate={}
 for method,group in data.items():
  rows=group['samples'];aggregate[method]=dict(n=100,raw_R1=sum(r['metrics']['R1'] for r in rows),raw_R2=sum(r['metrics']['R2'] for r in rows),raw_R3=sum(r['metrics']['R3'] for r in rows),raw_ARR_mean_pct=100*mean(r['metrics']['ARR'] for r in rows),raw_Distinct2_mean=mean(r['metrics']['distinct']['2'] for r in rows),content_R1=sum(r['content_metrics']['R1'] for r in rows),content_R2=sum(r['content_metrics']['R2'] for r in rows),content_R3=sum(r['content_metrics']['R3'] for r in rows),content_coverage_R1_R2_mean_pct=100*mean(r['content_metrics']['repeat_coverage_R1_R2'] for r in rows),eos=sum(r['metrics']['termination']['eos'] for r in rows),native_nfe_total=sum(r['native_nfe'] for r in rows),extra_observer_nfe_total=sum(r['observed_nfe'] for r in rows),QKV_projection_input_token_total={p:sum(r['costs']['qkv_projection_input_tokens'][p] for r in rows) for p in ['q','k','v']},gen_full_partition_writes=sum(r['costs']['kv_full_partition_write_events'].get('gen',0) for r in rows),prompt_full_partition_writes=sum(r['costs']['kv_full_partition_write_events'].get('prompt',0) for r in rows),adaptive_selected_token_layer_events=sum(r['costs']['adaptive_selected_token_layer_events'] for r in rows))
 def pair(base,variant,metric,content=False):
  key='content_metrics' if content else 'metrics';a=[bool(r[key][metric]) for r in data[base]['samples']];b=[bool(r[key][metric]) for r in data[variant]['samples']]
  return dict(base=base,variant=variant,metric=('content_' if content else 'raw_')+metric,base_positive=sum(a),base_negative=sum(not x for x in a),repaired=sum(x and not y for x,y in zip(a,b)),introduced=sum(not x and y for x,y in zip(a,b)),same_final_ids=sum(x['ids']==y['ids'] for x,y in zip(data[base]['rows'],data[variant]['rows'])))
 pairs=[pair(b,'CoTA++',k,c) for b in ['Vanilla','Cache'] for c in [False,True] for k in ['R1','R2','R3']]
 case=dict(index=0,image=images[0],outputs={m:dict(text=d['samples'][0]['metrics']['text'],ids=d['rows'][0]['ids'],raw_R1=d['samples'][0]['metrics']['R1'],content=d['samples'][0]['content_metrics']) for m,d in data.items()},selection='First fixed image, chosen by original index; illustrative, not an independent quality assessment')
 result=dict(time=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),scope='P4-A L128/B32/S32 fixed100 three-method phase only',phase_complete=True,all_P4A_complete=False,P4B_started=False,configuration=dict(length=128,block_length=32,steps_total=32,seed=0,temperature=0,n=100),fixed_ID_native_NFE_audit=True,recovered_original63_plus_new37=True,validation3_formal_counted=False,failed_image_index63_native_observer_passed=True,layout_filtered_metrics_included=False,quality_review_pending=True,sources=sources,aggregate=aggregate,pairs=pairs,fixed_first_case=case,recovery_raw_files=recovery_files,boundaries=['Raw Token repetition includes layout; content words use casefold, punctuation/newline hard boundaries.','Each condition has 3200 native and 3200 extra observation forwards; matching NFE is not matching projection cost or FLOPs.','Paired repair/introduced denominators are base-positive/base-negative fixed inputs; these are descriptive configuration comparisons.','Projection costs are logged layer-input tokens; KV writes and adaptive selection are different measured units.','Shared GPU/load and restored63/new37 prevent strict complete500 or deployment throughput claims.','Three S128 conditions, B128 pairings, full cross-block age/mask analysis, P4-B and semantic quality remain unfinished.'])
 destination.mkdir(parents=True,exist_ok=False);(destination/'phase_analysis.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
 report=['### P4-A阶段结果：L128/B32/S32三方法固定100图','',f"审计快照：{result['time']}。Vanilla、Cache、CoTA++各100唯一固定图，逐ID/NFE与提交范围、完整输入审计通过；CoTA++为原63＋新37，额外三条回放不计正式。当前仅P4-A的新B32条件3/6完整，A整体尚未完成。",'', '|方法|raw Token R1 /100|raw ARR均值%|内容R1 /100|内容R2 /100|内容R3 /100|内容Coverage均值%|Distinct2均值|','|---|---:|---:|---:|---:|---:|---:|---:|']
 for m,a in aggregate.items():report.append(f"|{m}|{a['raw_R1']}|{a['raw_ARR_mean_pct']:.4f}|{a['content_R1']}|{a['content_R2']}|{a['content_R3']}|{a['content_coverage_R1_R2_mean_pct']:.4f}|{a['raw_Distinct2_mean']:.4f}|")
 report+=['','raw Token包含布局，不是论文布局过滤口径；内容Coverage仅R1/R2位置并集，不包含R3，也不是图像语义质量。','', '|Cache→CoTA++内容配对|修复 / Cache阳性|新增 / Cache阴性|','|---|---:|---:|']
 for p in pairs:
  if p['base']=='Cache' and p['metric'].startswith('content_'):report.append(f"|{p['metric']}|{p['repaired']}/{p['base_positive']}|{p['introduced']}/{p['base_negative']}|")
 report+=['','|方法|原生NFE合计|额外观察NFE|Q投影输入Token|K投影输入Token|V投影输入Token|','|---|---:|---:|---:|---:|---:|']
 for m,a in aggregate.items():
  q=a['QKV_projection_input_token_total'];report.append(f"|{m}|{a['native_nfe_total']}|{a['extra_observer_nfe_total']}|{q['q']}|{q['k']}|{q['v']}|")
 report+=['','相同NFE不等于相同投影成本或FLOPs；共享负载与恢复混合计时不作为部署吞吐。首次固定图`'+images[0]+'`中CoTA++仍出现`polkakaka`相关重复，完整逐Token输出和三方法配对保存在phase_analysis.json；该案例不能代替100图统计或图像质量评审。','', '已实测此前OOM的index63在36GiB上限的新原生与observer运行中通过；这支持恢复已奏效，但未直接测量28GiB与36GiB的峰值差异。跨块KV写龄、mask可见性及B128对照仍需完整A分析后解释，不能据B32本身断言缓存失效原因。','']
 (destination/'phase_report.md').write_text('\n'.join(report));print(json.dumps(dict(aggregate=aggregate,phase_path=str(destination),all_P4A_complete=False),indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True);p.add_argument('--destination',type=Path,required=True);a=p.parse_args();run(a.project,a.destination)
