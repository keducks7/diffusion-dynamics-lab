"""Audit evidence and write E5 tables, interactive views, and the scoped report."""
from collections import Counter,defaultdict
from base64 import b64encode
import csv
import gzip
from html import escape
import json
from pathlib import Path
import statistics

from prediction import HERE,BASE,TOKENIZER,MASK,EOS,Tokenizer,read,sha,outcome
from audit_trajectory import write


def table_csv(name,rows,headers=()):
    fields=list(dict.fromkeys([*headers,*(k for r in rows for k in r)]))
    with (HERE/name).open('w',newline='') as out:
        writer=csv.DictWriter(out,fields)
        writer.writeheader()
        writer.writerows({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v
                          for k,v in r.items()} for r in rows)


def md(headers,rows):
    return '\n'.join('| '+' | '.join('—' if x is None else str(x).replace('|','\\|') for x in row)+' |'
                    for row in [headers,['---']*len(headers),*rows])


def jsonl(name,rows):
    with (HERE/name).open('w') as f:
        for r in rows:
            f.write(json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')


def mean(values):
    v=[x for x in values if x is not None]
    return statistics.mean(v) if v else None


def rounded(value, digits=4):
    return round(value,digits) if value is not None else None


def geometry(plan):
    doc={}
    for case,s in plan['states'].items():
        g0=s['expanded_prompt_tokens']
        source=s.get('source_vision')
        fresh=HERE/'run/geometry'/f'{case}.json'
        info=dict(case=case,image_id=s['image_id'],image_sha256=s['image_sha256'],
                  generation=[g0,g0+128],generation_length=128,source='P2 g0',full_sequence_length=g0+128)
        if source:
            pos=source['input_ids'].index(-200)
            n=source['vision_tokens']
            assert g0==len(source['input_ids'])-1+n
            prompt=[(i if i<pos else i+n-1,v) for i,v in enumerate(source['input_ids']) if i!=pos]
            info.update(image=[pos,pos+n],source='E3 validated prompt expansion',
                prompt_tokens=prompt,prompt_special_positions=[i for i,v in prompt if v>=126080])
        if fresh.exists():
            r=read(fresh)
            image=[r['vision_start'],r['vision_end_exclusive']]
            assert r['expanded_prompt_tokens']==g0 and (not source or image==info['image'])
            info.update(image=image,source='E5 embedding boundary verified',
                        prompt_raw_ids=r['input_ids'],q_heads=r['q_heads'],kv_heads=r['kv_heads'],
                        layers=r['layers'],head_dimension=r['head_dimension'])
        doc[case]=info|dict(copy_ranges=s.get('copy_ranges',[]),extra_phrase_positions=s.get('other_phrase_positions',[]),
                selected_forward_groups={t:[dict(query=e['query'],other_copy_visible=
                  [p for p in e['other_copy'] if s['trace'][int(t)-1]['before'][p]!=MASK],
                  other_copy_masked=[p for p in e['other_copy'] if s['trace'][int(t)-1]['before'][p]==MASK])
                  for e in entries] for t,entries in s['attention'].items()})
    return doc


def attention_data(plan,recognition,timeline):
    file=HERE/'run/attention_rows.jsonl.gz'
    complete=recognition.get('run')
    rows=[]
    if file.exists() and complete and complete['attention_valid']:
        assert recognition['gate']['passed']
        with gzip.open(file,'rt') as f:
            rows=[json.loads(line) for line in f]
        assert len(rows)==complete['attention_rows']
        matrix=[(r['case'],r['step'],r['layer'],r['head'],r['pair_id'],r['kind']) for r in rows]
        assert len(matrix)==len(set(matrix))
        expected={(case,int(step),layer,head,pair,kind)
                  for case,state in plan['states'].items() for step,entries in state['attention'].items()
                  for pair,entry in enumerate(entries) for layer in plan['layers'] for head in range(32)
                  for kind,key in (('repeat','query'),('normal','normal_query')) if entry[key] is not None}
        assert set(matrix)==expected
        for row in rows:
            assert row['layer'] in plan['layers'] and row['step'] in plan['attention_steps'][row['case']]
            assert abs(sum((x['mass'] or 0.) for x in row['regions'].values())-1)<3e-6
    per_head=[]
    region_summary=[]
    joined=[]
    for r in rows:
        flat={k:r[k] for k in ('case','step','layer','head','q','kind','query_role','copy_index',
                                'pair_id','dtype','scale','analytical_precision','actual_mask_dtype','accessible_keys','entropy_nats',
                                'all_mask_mass','generation_distance_weighted_mass','generation_distance_buckets','top_keys')}
        for name,region in r['regions'].items():
            for bucket,item in [('all',region),('visible',region['already_visible']),('mask',region['mask'])]:
                for metric in ('count','mass','density','enrichment','max_key'):
                    flat[f'{name}_{bucket}_{metric}']=item[metric]
        for mode,value in r['matched'].items():
            for b in ('all','already_visible','mask'):
                ctrl=value['control'][b]
                ref=value['reference'][b]
                flat[f'{mode}_{b}_control_enrichment']=ctrl['enrichment']
                flat[f'{mode}_{b}_reference_enrichment']=ref['enrichment']
                flat[f'{mode}_{b}_paired_delta']=None if ref['count']!=ctrl['count'] or not ref['count'] else (
                    ref['enrichment']-ctrl['enrichment'])
        per_head.append(flat)
    if rows:
        groups=defaultdict(list)
        for r in per_head:
            groups[(r['case'],r['step'],r['layer'],r['kind'],r['query_role'])].append(r)
        metrics=[f'{region}_{subset}_{metric}' for region in rows[0]['regions'] for subset in ('all','visible','mask')
                 for metric in ('count','mass','density','enrichment','max_key')]
        for key,bucket in groups.items():
            cohort=dict(zip(('case','step','layer','kind','query_role'),key,strict=True))
            cohort.update(n_rows=len(bucket),n_queries=len({(r['pair_id'],r['q']) for r in bucket}),
                **{k:mean(r.get(k) for r in bucket) for k in metrics})
            region_summary.append(cohort)
        by_frame={(r['case'],r['step']):r for r in timeline}
        paired={(r['case'],r['step'],r['layer'],r['head'],r['pair_id']):r for r in per_head if r['kind']=='normal'}
        for r in per_head:
            if r['kind']!='repeat':
                continue
            f=by_frame[r['case'],r['step']]
            n=paired.get((r['case'],r['step'],r['layer'],r['head'],r['pair_id']))
            joined.append(dict(case=r['case'],step=r['step'],layer=r['layer'],head=r['head'],q=r['q'],
                query_role=r['query_role'],copy_index=r['copy_index'],
                target_D1=f['target_present'].get('D1'),target_D0=f['target_present']['D0'],target_D2=f['target_present']['D2'],
                same_step_planned=r['q'] in f['planned_commit_positions'],
                top1_confidence=f['top1_confidence'][r['q']] if f['top1_confidence'] else None,
                other_copy_visible_enrichment=r['OTHER_COPY_visible_enrichment'],
                other_copy_visible_keys=r['OTHER_COPY_visible_count'],
                C2_distance_visible_delta=r['distance_already_visible_paired_delta'],
                C3_state_visible_delta=r['state_already_visible_paired_delta'],
                repeat_image_mass=r['IMAGE_all_mass'],normal_image_mass=n['IMAGE_all_mass'] if n else None,
                repeat_mask_mass=r['all_mask_mass'],normal_mask_mass=n['all_mask_mass'] if n else None,
                normal_reference_enrichment=n['state_already_visible_reference_enrichment'] if n else None))
    att_headers=['case','step','layer','head','q','kind','query_role','OTHER_COPY_visible_mass',
                'OTHER_COPY_visible_count','OTHER_COPY_visible_enrichment','OTHER_COPY_mask_mass','IMAGE_all_mass']
    table_csv('e5_attention_per_head.csv',per_head,att_headers)
    table_csv('e5_attention_region_summary.csv',region_summary,['case','step','layer','kind','query_role','n_rows','n_queries'])
    table_csv('e5_attention_prediction_joint.csv',joined,['case','step','layer','head','q','query_role','target_D1',
        'C2_distance_visible_delta','C3_state_visible_delta','repeat_image_mass','normal_image_mass'])
    return rows,per_head,joined


def observed_attention(plan,rows,joined,first_alerts):
    by_case=defaultdict(list)
    by_layer=defaultdict(list)
    by_step=defaultdict(list)
    for row in joined:
        by_case[row['case'],row['query_role']].append(row)
        by_layer[row['case'],row['layer']].append(row)
        by_step[row['case'],row['step']].append(row)

    def mass_difference(row,region):
        ref=row[f'normal_{region}_mass']
        repeat=row[f'repeat_{region}_mass']
        return 100*(repeat-ref) if ref is not None and repeat is not None else None

    def stats(items):
        c2=[r['C2_distance_visible_delta'] for r in items if r['C2_distance_visible_delta'] is not None]
        c3=[r['C3_state_visible_delta'] for r in items if r['C3_state_visible_delta'] is not None]
        return (len(items),len(c2),rounded(mean(c2)),len(c3),rounded(mean(c3)),
                f'{sum(d>0 for d in c3)}/{len(c3)}' if c3 else None,
                rounded(mean(mass_difference(r,'image') for r in items)),
                rounded(mean(mass_difference(r,'mask') for r in items)))

    header=['Head×Query 行','C2 可比行','C2 平均差','C3 可比行','C3 平均差','C3 差值 >0',
            '图像 mass 差 (百分点)','MASK mass 差 (百分点)']
    report=[
        '#### 跨副本与匹配区域',
        '',
        md(['案例','Query 状态',*header],
           [(case,role,*stats(items)) for (case,role),items in sorted(by_case.items())]),
        '',
        md(['案例','层',*header],[(case,layer,*stats(items)) for (case,layer),items in sorted(by_layer.items())]),
        '',
        'C2 优先匹配距离，C3 同时匹配 MASK/可见状态。差值用跨副本对应子集减去同 Query 的匹配普通文本区域。只比较双方可访问可见 Key 数相同且非空的行。图像和 MASK 的 mass 差均为重复 Query 减同帧同 Head 的正常 Query。逐行权重来自两条轨迹，Head、Query 和 Forward 都不能用作独立样本。',
        '',
        '#### Forward 与目标整句预警',
        '',
    ]
    step_rows=[]
    for case,state in plan['states'].items():
        for step in plan['attention_steps'].get(case,[]):
            items=by_step[case,step]
            first=first_alerts.get(case)
            mark='首次 D1 新增目标' if first==step else ('首次前' if first is not None and step<first else None)
            g=items[0]
            step_rows.append((case,step,mark,g['target_D0']['Sentence_R3'],
                              (g['target_D1'] or {}).get('Sentence_R3'),g['target_D2']['Sentence_R3'],
                              rounded(mean(r['other_copy_visible_keys'] for r in items),2),
                              rounded(mean(r['C3_state_visible_delta'] for r in items)),
                              rounded(mean(mass_difference(r,'image') for r in items))))
    report.append(md(['案例','Forward','预警阶段','D0 整句','D1 整句','D2 整句','对侧可见 Key 均数',
                      'C3 平均差','图像 mass 差 (百分点)'],step_rows))
    report.extend(['',
        '各步按当时可比的 Query 汇总，同一案例的不同时点仍可能对应不同位置。这个表用于对齐事件，不能把均值变化解释为固定 Query 的因果效应。',
        '',
        '#### Head 集中与全局高权重位置',''])
    head_rows=[]
    by_head=defaultdict(list)
    top_keys=defaultdict(Counter)
    for r in joined:
        delta=r['C3_state_visible_delta']
        if delta is not None:
            by_head[r['case'],r['layer'],r['head']].append(delta)
    for r in rows:
        k=r['top_keys'][0]
        top_keys[r['case'],r['layer'],r['head'],r['kind']][k['position']]+=1
    for case,layer in sorted(by_layer):
        heads=[(head,values) for (c,l,head),values in by_head.items() if (c,l)==(case,layer)]
        if not heads:
            continue
        heads.sort(key=lambda x:(-mean(x[1]),x[0]))
        h,values=heads[0]
        rep=top_keys[case,layer,h,'repeat']
        normal=top_keys[case,layer,h,'normal']
        pos,n=sorted(rep.items(),key=lambda x:(-x[1],x[0]))[0]
        head_rows.append((case,layer,len(heads),h,len(values),rounded(mean(values)),
                          pos,f'{n}/{rep.total()}',f'{normal[pos]}/{normal.total()}'))
    report.extend([md(['案例','层','可比 Head','C3 均值最高 Head','该 Head 可比行','最高 C3 均值',
                       '该 Head 重复 Query 最常见首位 Key','重复 Query 命中','正常 Query 命中'],head_rows),
                   '',
                   'Head 按观测差值排序，仅用于定位后续检查。首位 Key 在正常 Query 中也常出现时，固定位置偏好可以解释部分高权重。完整逐 Head 数值和 Key 类型见 CSV。'])
    return report


def controls(plan,timeline,active):
    frames={(t['case'],t['step']):t for t in timeline}
    result=[]
    for case,s in plan['states'].items():
        for t,entries in s['attention'].items():
            f=frames[case,int(t)]
            for e in entries:
                conf=f['top1_confidence']
                q,n=e['query'],e['normal_query']
                result.append(dict(case=case,step=int(t),query=q,query_role=e['role'],normal_query=n,
                   matched_query_distance=e['normal_distance'],normal_also_planned=e['normal_also_planned'],
                   archived_commit_confidence_gap=e['normal_confidence_delta'],
                   same_forward_confidence_gap=abs(conf[q]-conf[n]) if n is not None and conf and
                         conf[q] is not None and conf[n] is not None else None,
                   copy_positions=e['other_copy'],copy_visible=sum(f['before_ids'][i]!=MASK for i in e['other_copy']),
                   copy_masked=sum(f['before_ids'][i]==MASK for i in e['other_copy']),
                   C2=e['repeat_controls']['distance'],C3=e['repeat_controls']['state'],
                   normal_controls=e.get('normal_controls'),
                   measurement='measured' if active else 'awaiting matched native Forward'))
    table_csv('e5_attention_controls.csv',result)
    return result


def view(tk,timeline,rows,plan,recognition):
    """Embed only summaries and bounded visualization rows, no external scripts."""
    labels={MASK:'MASK',EOS:'EOS'}
    all_ids={p for r in timeline for field in ('before_ids','after_ids','top1_ids')
             for p in (r[field] or [])}
    for i in all_ids:
        labels.setdefault(i,tk.decode([i],skip_special_tokens=False))
    by_forward=defaultdict(list)
    for row in rows:
        by_forward[(row['case'],row['step'])].append(
            {k:row[k] for k in ('layer','head','q','kind','query_role','generation_keys',
                                'image_bins','prompt_keys','top_keys','regions')})
    frames={
        f'{case}/{step}':b64encode(gzip.compress(
            json.dumps(items,separators=(',',':')).encode(),compresslevel=4,mtime=0)).decode('ascii')
        for (case,step),items in by_forward.items()
    }
    data=dict(labels=labels,timeline=timeline,attention=frames,copy_ranges={k:s.get('copy_ranges',[])
                   for k,s in plan['states'].items()})
    payload=json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    html=r'''<!doctype html>
<html lang="zh"><head><meta charset="utf-8"><title>E5-A 注意力与提交前时间线</title>
<style>
body{font:16px/1.5 system-ui,sans-serif;margin:1.5rem auto;padding:0 1rem;max-width:1250px;color:#202020}
.hl{padding:.5rem;background:#f4f6f7} .panel{border:1px solid #aaa;padding:1rem;margin:1rem 0} select{margin:.4rem;font-size:1rem}
.cells{display:flex;flex-wrap:wrap;gap:.2rem;margin:.5rem 0}.cell{font:12px/1.3 ui-monospace,monospace;padding:.2rem;border:1px solid #888;border-radius:3px;max-width:7rem;overflow-wrap:anywhere}
.copy0{border-top:4px solid #a94634}.copy1{border-top:4px solid #4c52b0}.mask{background:#dedee3}.planned{outline:2px solid #0b725b}.image{border-top:4px solid #bd6d18}.other{border-top:4px solid #747474}.pred{border-bottom:3px dashed #ac7219}
.note{white-space:pre-wrap}h3{margin:.9rem 0 .35rem} th,td{text-align:left;padding:.25rem .4rem}
</style></head><body>
<h1>E5-A 注意力与提交前时间线</h1>
<p class="hl">红、蓝顶线分别为两份目标句，灰底为尚未提交的 MASK，虚线为当前预测，绿框标示本步原生提交。Attention 图中橙线为 IMAGE，视觉 Key 按 32 个一组，透明度为该单元的平均权重。</p>
<label>State <select id="case"></select></label><label>Forward <select id="step"></select></label>
<section class="panel"><h2>Prediction Timeline</h2><div id="timeline"></div></section>
<section class="panel"><h2>Attention Heatmap</h2><p id="attentionStatus"></p>
<label>Layer <select id="layer"></select></label><label>Head <select id="head"></select></label><label>Query <select id="query"></select></label>
<div id="heatmap"></div></section>
<script type="application/json" id="data">__PAYLOAD__</script>
<script>
const D=JSON.parse(document.getElementById('data').textContent);
const by=id=>document.getElementById(id);
function node(tag,text,cls) {const t=document.createElement(tag);t.textContent=text;if(cls)t.className=cls;return t}
function opt(select,values,label=x=>x) {
 const old=select.value;select.replaceChildren();for(const value of values){const item=node('option',label(value));item.value=value;select.append(item)}
 if([...select.options].some(x=>x.value===old))select.value=old;
}
function group(caseId,p){const c=D.copy_ranges[caseId].findIndex(([a,b])=>a<=p&&p<b);return c<0?'other':'copy'+c}
function tiles(root,ids,f,isPrediction){
 const box=node('div','','cells');ids.forEach((t,i)=>{
   const kind=[group(f.case,i),t===126336?'mask':'',f.planned_commit_positions.includes(i)?'planned':'',
      isPrediction&&f.before_ids[i]===126336&&t!==126336?'pred':''].join(' ');
   const c=node('span',i+' · '+(D.labels[t]??t).replace(/\n/g,'↵'),'cell '+kind);c.title='ID '+t;box.append(c);
 });root.append(box);
}
function timeline(){
 const c=by('case').value;const stages=D.timeline.filter(x=>x.case===c);opt(by('step'),stages.map(x=>x.step));
 const f=stages.find(x=>String(x.step)===by('step').value);const pane=by('timeline');pane.replaceChildren();
 const first=(k,type)=>stages.find(x=>x.target_present[k]?.[type]&&!x.target_present.D0[type])?.step??'未观测';
 pane.append(node('p','目标句首次预测 Forward '+first('D1','Sentence_R3')+' · 首次实际提交可见 Forward '+first('D2','Sentence_R3')+
   ' · 最终整句重复 '+(f.terminal_sentence_r3?'有':'无')+' · 计划提交位置 '+f.planned_commit_positions.join(', ')));
 pane.append(node('h3','D0 · Forward 前已提交状态'));tiles(pane,f.before_ids,f,false);
 pane.append(node('h3','D1 · 当前 Forward 暂态预测'));
 if(f.predicted_state_ids){pane.append(node('p',f.prediction_source));tiles(pane,f.predicted_state_ids,f,true)}
 else pane.append(node('p','此帧无可核验的未提交位置 Top-1。'));
 pane.append(node('h3','D2 · 只加入本步计划提交'));tiles(pane,f.after_ids,f,false);
 pane.append(node('pre',JSON.stringify(f.repeat_counts,null,2),'note'));
 attention();
}
let loading;
async function attention(){
 const c=by('case').value,t=+by('step').value;
 const key=c+'/'+t, frame=D.attention[key];
 if(loading?.key!==key){
   const rows=async()=>{
     if(!frame)return [];
     const bytes=Uint8Array.from(atob(frame), char=>char.charCodeAt(0));
     const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
     return JSON.parse(await new Response(stream).text());
   };
   loading={key,rows:rows()};
   by('heatmap').replaceChildren();
   by('attentionStatus').textContent='正在读取该 Forward 的注意力。';
 }
 const current=loading;
 let rows;
 try{rows=await current.rows;}catch(err){
   if(loading===current)by('attentionStatus').textContent='无法读取该 Forward 的注意力。';
   return;
 }
 if(loading!==current)return;
 opt(by('layer'),[...new Set(rows.map(x=>x.layer))]);const l=rows.filter(x=>String(x.layer)===by('layer').value);
 opt(by('head'),[...new Set(l.map(x=>x.head))]);const h=l.filter(x=>String(x.head)===by('head').value);
 const id=r=>r.kind+' · '+r.query_role+' · '+r.q;
 opt(by('query'),[...new Set(h.map(id))]);
 const a=h.find(x=>id(x)===by('query').value),pane=by('heatmap');pane.replaceChildren();
 by('attentionStatus').textContent=a?'FP32 从实际 SDPA 输入重建。详细统计见 CSV。':'该选择没有通过验收的注意力观测。';
 if(!a)return;
 const before=D.timeline.find(x=>x.case===c&&x.step===t).before_ids;
 function spectrum(caption,values){
   pane.append(node('h3',caption));const box=node('div','','cells');
   const max=Math.max(...values.map(x=>x.weight),1e-9);
   for(const x of values){const cell=node('span',x.label,'cell '+x.cls);cell.style.background='rgba(17,99,139,'+(0.04+0.6*x.weight/max)+')';
     cell.title='weight '+x.weight.toExponential(5);box.append(cell)}pane.append(box);
 }
 spectrum('生成区 Key',a.generation_keys.map((v,i)=>({label:i+': '+v.toExponential(2),weight:v,cls:group(c,i)+(before[i]===126336?' mask':'')})));
 spectrum('视觉 Key 分箱',a.image_bins.map(b=>({label:b.lo+'–'+(b.hi-1),weight:b.mass/(b.hi-b.lo),cls:'image'})));
 spectrum('Prompt / Special Key',a.prompt_keys.map(([i,v])=>({label:i+': '+v.toExponential(2),weight:v,cls:'other'})));
 pane.append(node('h3','Top Key 与区域统计'));pane.append(node('pre',JSON.stringify({top:a.top_keys,regions:a.regions},null,2),'note'));
}
opt(by('case'),[...new Set(D.timeline.map(x=>x.case))]);
for(const id of ['case','step'])by(id).addEventListener('change',timeline);
for(const id of ['layer','head','query'])by(id).addEventListener('change',attention);
timeline();
</script></body></html>'''
    (HERE/'e5_attention_heatmaps.html').write_text(html.replace('__PAYLOAD__',payload))


def read_validation(plan):
    config_file=BASE.parents[1]/'server22938_backup_20261107/payload/models/LLaDA-V/config.json'
    config=read(config_file)
    source=BASE.parents[1]/'server22938_backup_20261107/payload/cota-22938/paper_runtime/train/llava/model/language_model/modeling_llada.py'
    assert sha(source.read_bytes())==plan['source_lock']['live_original_sampler_sha256']
    paths={x:HERE/path for x,path in [('gate','run/gate.json'),('run','run/complete.json'),
          ('cpu_fixture','cpu_observer_check.json'),('deployment','deployment.json'),
          ('launcher','launcher_state.json')]}
    values={k:read(p) for k,p in paths.items() if p.exists()}
    archived_geometry=dict(layers=config['num_hidden_layers'],query_heads=config['num_attention_heads'],
        kv_heads=config['num_key_value_heads'],head_dimension=config['hidden_size']//config['num_attention_heads'],
        rope_theta=config['rope_theta'],archive_config_sha256=sha(config_file.read_bytes()),
        sampler_sha256=sha(source.read_bytes()),attention_api='LLaDASdpaAttention -> torch SDPA',
        attention_scaling='Default 1/sqrt(head_dimension); reconstructed using actual SDPA kwargs',
        qkv_projection='Separate q_proj, k_proj, v_proj; Q and K post-RoPE; K/V repeat before kernel if GQA',
        position_mask='is_causal=False; Model constructs zero additive mask without external padding mask',
        internal_backend='Native SDPA dispatcher backend not inferred from source',
        reconstructed_precision='FP32 softmax over actual native-dtype query/key; no eager fallback')
    gpu_run=values.get('run')
    gate=values.get('gate')
    if gpu_run and not gpu_run['attention_valid']:
        gate_status='failed'
    else:
        gate_status=('passed' if gate['passed'] else 'failed') if gate is not None else 'not_run'
    connections={p.name:p.read_text().strip() for p in sorted(HERE.glob('ssh_*.log'))}
    if gpu_run is not None:
        stage='native_observations_collected'
    elif 'deployment' in values:
        stage=values.get('launcher',{}).get('stage','deployed_awaiting_evidence')
    elif connections and all('Connection closed' in s for s in connections.values()):
        stage='blocked_ssh_before_worker_launch'
    else:
        stage='awaiting_gpu_run'
    result=dict(stage=stage,attention_native_gate=gate_status,archived_source_geometry=archived_geometry,
        ssh_attempt_logs=connections,required_equalities=['generation logits','all generation Top-1',
            'planned commit positions and Token IDs','archived per-step chain and final IDs','native NFE'],
        gate_step_selection=plan['gate_steps'],**values)
    write(HERE/'e5_attention_validation.json',result)
    return result


def report(plan,validation,geo,ctrl,timeline,events,summaries,request,rows,joined):
    d1_count=sum(r['prediction_source'] is not None for r in timeline)
    matched_gpu=validation.get('run',{})
    positives=list(plan['attention_steps'])
    measured=[r for r in summaries if r['case'] in positives and r['kind'] in ('Sentence_R3','Partial_R3')
              and r['phase'] in ('D1','D1_high','D2')]
    sn=[r for r in measured if r['kind']=='Sentence_R3' and r['phase']=='D1']
    new_early=[r for r in sn if (r['observed_lead_forward'] or 0)>0]
    d1_request=next(r for r in request if r['phase']=='D1' and r['kind']=='Sentence_R3')
    observations=validation.get('gate',{}).get('rows',[])
    span_snapshots=[]
    for r in new_early:
        e=next(x for x in events if x['case']==r['case'] and x['step']==r['first_target_alert'] and
            x['kind']=='Sentence_R3' and x['phase']=='D1' and x['target_event'] and x['introduced_vs_D0'])
        span_snapshots.append((r,e))
    false_examples=[]
    for case in positives:
        candidate=[x for x in events if x['case']==case and x['kind']=='Sentence_R3' and
                   x['phase']=='D1' and x['introduced_vs_D0'] and not x['event_final_exact']]
        if candidate:
            false_examples.append(min(candidate,key=lambda x:(x['step'],x['first'],x['second'])))
    vis_count=sum(r['normal_query'] is not None for r in ctrl)
    def interval(bounds):
        return f'[{bounds[0]}, {bounds[1]})' if bounds is not None else None
    report_lines=[
        '# E5-A · LLaDA-V 整句重复的注意力与提交前预测','',
        ('已完成归档轨迹分析及部分历史 Top-1 复核。新原生 Forward 的状态见下文。' if not matched_gpu else
         '已复核归档轨迹并收集新原生 Forward 证据。各案例的实际验证状态见清单。'),
        '',
        '## E5-A1 · Attention','',
        '### 配置和验收','',
        '固定 L128 / B128 / S32、温度 0、原始真实图和描述提示词。已核对采样器源码 SHA 及归档模型配置。LLaDA-V 为 32 层、32 Q Head、32 KV Head、每 Head 128 维。Q/K/V 分别投影，Q 与 K 应用 RoPE（θ=500000）之后送入 SDPA。这里 Q 与 KV Head 数相同，当前配置无需 KV 重复。无外部 padding 时源码给出全零加性掩码，is_causal=False。源码仅确定 SDPA API，底层融合内核尚未实测。',
        '',
        md(['样本','图像 ID','图像 Key 半开区间','生成区半开区间','完整输入','映射依据'],
           [(c,g['image_id'],interval(g.get('image')),interval(g['generation']),g['full_sequence_length'],g['source']) for c,g in geo.items()]),
        '',
        ('诊断观测器在原生 SDPA 调用旁重建选定 Q/K 行。原生少量 Forward 验收与模型采集未做。'
         if not rows else f'原生通过等价验收。输出 {len(rows)} 行逐 Head 结果，覆盖两条轨迹预定 Forward 与 5 个代表层。'),
        '',
        f'Gate 状态为 {validation["attention_native_gate"]}。CPU 合成张量验证为 {bool(validation.get("cpu_fixture"))}。'
        '合成验收覆盖算子返回值逐位等同、布尔/加性掩码及 GQA 映射，无法替代真实 GPU 的 logits、Top-1、提交与链式状态验收。',
        '',
        '### 层、Head、正常文本与阶段对照','',
        f'预登记 5 层 {plan["layers"]}，{sum(len(v) for v in plan["attention_steps"].values())} 个 case-Forward，{len(ctrl)} 个重复 Query，其中 {vis_count} 个有同帧正常 Query。Q1 在 Forward 前为 MASK 且本步未提交，Q2 为本步提交，Q3 为已提交。匹配置信度先用各 Token 自身原始提交时分数，非同帧预测；同帧概率可用时另列。正常 Query 及其 Key 区均保留距离与状态匹配误差。',
        '',
        '报告区域权重总量、密度、enrichment 及实际可访问 Key 数。MASK 与已提交的 Key 分列，自身单列。与普通区域仅在匹配 Key 数相同的子集计算差值。空组为 NA。',
        '',
    ]
    if not joined:
        report_lines+=['当前逐 Head 实测为 0 行。跨副本和对照差值、Attention Sink、图像区域权重及其阶段关系尚不可测。预登记的 Query/区域没有填入估计权重。']
    else:
        report_lines+=observed_attention(plan,rows,joined,{r['case']:r['first_target_alert'] for r in sn})
        common_positive=[
            layer for layer in plan['layers']
            if all((mean(r['C3_state_visible_delta'] for r in joined
                         if r['case']==case and r['layer']==layer) or 0)>0 for case in positives)
        ]
        if common_positive:
            report_lines+=['',
                f'两个固定案例在层 {common_positive} 的 C3 可见 Key 平均差均为正。表中也有负差值的层、阶段和 Query 组，'
                '说明跨副本集中随位置和阶段变化。两例最高 Head 的编号不同，当前覆盖不足以判断这些头能否迁移到新样本。']
    report_lines+=['',
        '## E5-A2 · Pre-commitment Prediction','',
        '### 观测覆盖及规则','',
        f'从 P2 审计 {len(plan["states"])} 条同条件原生轨迹，共 {len(timeline)} 个 Forward 前后状态及逐步提交位置/ID。D1 有 {d1_count}/{len(timeline)} 帧可核验。D0 仅编入当前已提交 Token；D1 用同轮 Top-1 暂填 MASK，保留原有已提交 ID；D2 只加入本轮原生拟提交项，并与归档提交后状态逐位核对。',
        '',
        'R1/R2 沿用内容级相邻词与周期 2–16 口径。Partial R3 至少四个词，完整句 R3 还要求明确句首与句末边界。检测只接受该可见段 decode/re-encode IDs 一致的词边界。当前预测为特殊 Token 或无可用预测时保留 MASK 边界；检测时已观察到的 EOS 保持有效。',
        '',
        f'高置信度阈值预登记为 {plan["confidence_threshold"]:.2f}，沿用项目曾用的诊断门槛，未在 LLaDA-V 上标定。历史 E3 的 A0 分数仅覆盖已选提交位置。本轮保存的完整分数用于计算 D1_high，只有该帧所有 MASK 的分数齐全才纳入。',
        '',
        '### 目标重复的可见时刻','',
        md(['状态','类型','观察','有数据的帧','首次观测新增目标','首次实际可见','观察差 Forward','是否全时段确定'],
           [(r['case'],r['kind'],r['phase'],r['frames_available'],r['first_target_alert'],r['first_target_actual'],
             r['observed_lead_forward'],r['lead_exact']) for r in measured]),
        '',
        '提前量以实际提交后首次可见减去当前 Forward 编出的初次新增事件计。D2 的 0 表示当步即可观测。全 32 帧覆盖且首次观测列为空时，表示该检测口径未给出新增目标。部分短语范围会随补全改变，比较精确的提前量应以目标整句为准。',
        '',
    ]
    for r,e in span_snapshots:
        confidence=e['min_predicted_confidence']
        probability=f'最低 Top-1 概率 {confidence:.3f}。' if confidence is not None else ''
        report_lines.append(f'- {r["case"]} 第 {r["first_target_alert"]} 个 Forward 的暂态已出现目标整句，实际到第 {r["first_target_actual"]} 个 Forward 提交后可见。涉及尚为 MASK 的位置 {e["predicted_positions"]}，与该步计划提交重叠 {e["next_planned_positions"]}。{probability}')
    if all(r['frames_available']==32 for r in sn):
        high=[r for r in measured if r['phase']=='D1_high' and r['kind']=='Sentence_R3']
        detected=[r for r in high if r['first_target_alert'] is not None]
        advance=sum((r['observed_lead_forward'] or 0)>0 for r in detected)
        report_lines.append(
            f'- 0.70 阈值下，目标整句在 {len(detected)}/{len(high)} 个固定正例被检测到，'
            f'比实际提交早至少一步的有 {advance} 个。该信号可以在本步提交前观测，跨步预警仍缺少稳定证据。')
    for e in false_examples:
        report_lines.append(f'- {e["case"]} Forward {e["step"]} 暂态出现句子 “{" ".join(e["words"])}”，对应生成位置 {e["first"][0]} 与 {e["second"][0]}。终态未观察到相同词序和位置的完整事件。')
    report_lines+=['',
        '### 阴性与误报','',
        md(['正例','D1 可核验帧','新增整句事件','有同位置同词序终态','无对应终态'],
           [(r['case'],r['frames_available'],r['observed_event_alerts'],
             r['observed_true_event_alerts'],r['observed_false_event_alerts']) for r in sn]),
        '',
        '表内是可用帧观察到的去重事件。同一请求内的多次预警相关，请求级统计单列。',
        '',
        md(['层','请求池','固定样本'],[(kind,n,', '.join(c for c,s in plan['states'].items() if s['stratum']==kind))
              for kind,n in plan['negative_pool_counts'].items()]),
        '',
        md(['检查','有完整时序的请求','TP','FP','FN','TN','Precision','Recall','FPR'],
           [(r['phase'],r['requests_with_full_timeline'],r['tp'],r['fp'],r['fn'],r['tn'],
             r['precision'],r['recall'],r['fpr']) for r in request if r['kind']=='Sentence_R3']),
        '',
        '按固定样本最终整句事件标注检查，D2 依赖实际提交方案。普通短语复用按词面模式选取，未做图像事实评分。事件级统计将位置与归一化词序都一致的终态事件记作复现，嵌套的部分短语合并。事件级 FPR 缺少定义好的真阴性跨度；请求级 D1 FPR 只在完整阴性时序上计。32 个相关 Forward 不是 32 个独立请求。',
        '',
        '## 联合研究判断','',
        md(['问题','判断','证据与边界'],[
            ('Q1 已提交另一副本是否受异常关注','INCONCLUSIVE',
             '两例的可见 Key 配对结果见上表。需要更多独立样本评估异常是否普遍。' if joined else
             '缺少正常对照的实测配对。可见 Key 数随提交变化。'),
            ('Q2 是否集中于特定层、Head、Step','INCONCLUSIVE',
             '各层及最高 Head 已单列。强 Head 的事后排序不能验证稳定性。' if joined else '缺少真实逐层观测。'),
            ('Q3 是否有别于正常文本、距离和 sink','INCONCLUSIVE',
             '距离和已提交 Key 数已作配对。正常 Query 的首位 Key 提供位置偏好对照，未控制语义相似度。'
             if joined else '缺少实测正常 Query 权重。'),
            ('Q4 当前 Forward 能否早见最终重复','SUPPORTED' if new_early else 'INCONCLUSIVE',
             f'{len(new_early)}/2 个固定正例在已有 D1 帧内观察到目标整句先于实际提交。只支持个案可见性。'),
            ('Q5 误报和干预窗口是否可用','INCONCLUSIVE',
             f'D1 固定阴性误报 {d1_request["fp"]}/{(d1_request["fp"] or 0)+(d1_request["tn"] or 0)}。样本少，首次预警与同轮提交的重叠单列。'
             if d1_request['fpr'] is not None else '请求级 D1 误报需要完整阴性时序。同轮位置重叠单独保存。'),
            ('Q6 Attention 还是 Logits 引导','INCONCLUSIVE',
             '当前 Forward 的 Top-1 可直接用于诊断。Attention 还需重建 Q/K 权重，现有数据不足以证明它带来额外预测收益。'),
        ]),
        '',
        ('当前证据支持继续检验低成本 Top-1 信号的误报与提前窗口，尚不足以启动预防式 Remasking。'
         'E4-2、Attention 因果干预、预防式 Remasking 均未运行。'),
        '',
        f'本轮模型调用记录为 {matched_gpu.get("text_forwards",0)} 次文本 Forward，{matched_gpu.get("vision_preparations",0)} 次新视觉准备。原 P2 请求没有重新发起。E3 已完成的 Forward 仅按归档复用。',
        '',
        '[交互图与时间线](e5_attention_heatmaps.html) · [逐 Head](e5_attention_per_head.csv) · [预警分母](e5_early_warning_summary.csv) · [验收](e5_attention_validation.json) · [清单](e5_manifest.json)',
    ]
    if validation['stage']=='blocked_ssh_before_worker_launch':
        report_lines[4:4]=['22372 和 22647 在本轮有界 SSH 连接中均被远端关闭，未启动 E5 GPU worker。','']
    deployment=validation.get('deployment',{})
    if deployment.get('ssh_host')=='A800-80G':
        note='E5-A 已迁至 A800-80G。固定权重、原图和 CPU 环境已核对。'
        if deployment.get('shared_gpu')==0:
            note+='按用户指示使用共享的 GPU 0。'
            if validation['stage']=='waiting_stable_free_memory':
                if deployment.get('admission_seconds')==0:
                    note+='调度在可用显存达到 32000 MiB 时立即启动。'
                else:
                    note+='调度等待可用显存连续 60 秒达到 32000 MiB。'
        elif validation['stage']=='waiting_stable_free_memory':
            note+='当前各卡都有计算进程。调度在等待一张显存足够且连续 60 秒无计算进程的卡。'
        if deployment.get('previous_attempt'):
            note+='前一次共享显存降至 4 GiB 以下时终止，未保存通过验收的案例。本报告使用独立续跑目录的完整结果。'
        report_lines[4:4]=[note,'']
    if deployment.get('migration_fix'):
        report_lines[4:4]=[
            'server22986 首次加载模型后，提示词模板仍指向旧机 Tokenizer 目录，文本 Forward 为 0。'
            '续跑在独立目录将已校验的 Tokenizer 传入模板。7 条输入均核对通过，其中 2 条与历史提示词和输入 ID 逐项一致。','']
        if validation['stage']=='waiting_stable_free_memory':
            report_lines[6:6]=['已启动续跑调度。两张卡仍有其他计算进程，正在等一张卡连续 60 秒无计算进程。','']
    if matched_gpu:
        report_lines[4:4]=[
            f'主机 {deployment.get("ssh_host","未记录")}。GPU 为 {matched_gpu["gpu"]}。'
            f'固定状态一致性对照通过 {sum(r["passed"] for r in observations)}/{len(observations)} 组。'
            f'文本 Forward 共 {matched_gpu["text_forwards"]} 次，含 {matched_gpu["gate_forwards"]} 次一致性检查。'
            f'实验进程峰值保留显存 {matched_gpu["peak_reserved_MiB"]:.0f} MiB。','']
    (HERE/'e5_report.md').write_text('\n'.join(report_lines)+'\n')


def main():
    plan=read(HERE/'input.json')
    assert sha((HERE/'input.json').read_bytes())==read(HERE/'sealed.json')['input_sha256']
    tk=Tokenizer.from_file(str(TOKENIZER))
    assert sha(TOKENIZER.read_bytes())==plan['tokenizer_sha256']
    validate=read_validation(plan)
    geo=geometry(plan)
    write(HERE/'e5_token_groups.json',geo)
    timeline,events,summaries,request=outcome(tk,plan)
    jsonl('e5_predicted_tokens.jsonl',timeline)
    table_csv('e5_precommit_events.csv',events)
    table_csv('e5_early_warning_summary.csv',summaries+request)
    table_csv('e5_negative_controls.csv',[
        dict(case=k,image_id=s['image_id'],stratum=s['stratum'],final_e1_flags=s['final_e1_flags'],
            trace_sha256=s['trace_sha256'],trace_coverage=32,lexical_reuse_candidates=s.get('lexical_reuse_candidates',[]),
            D1_frame_coverage=sum(r['case']==k and r['prediction_source'] is not None for r in timeline),
            D1_fpr_eligibility='eligible' if all(r['prediction_source'] is not None for r in timeline if r['case']==k)
                 else 'incomplete D1 timeline')
        for k,s in plan['states'].items() if k not in plan['attention_steps']])
    rows,per_head,joined=attention_data(plan,validate,timeline)
    ctrl=controls(plan,timeline,bool(rows))
    view(tk,timeline,rows,plan,validate)
    report(plan,validate,geo,ctrl,timeline,events,summaries,request,rows,joined)
    artifacts={p.name:sha(p.read_bytes()) for p in sorted(HERE.glob('e5_*')) if p.name!='e5_manifest.json'}
    write(HERE/'e5_manifest.json',dict(stage=validate['stage'],model='GSAI-ML/LLaDA-V',
        model_revision='a10ba1790083e10e07cfcab6e7be93e1823f5792',vision_revision='e8e487298228002f3d8a82e0cd5c8ea9c567f57f',
        frozen_input_sha256=sha((HERE/'input.json').read_bytes()),weights_spec_sha256=sha((HERE/'weight_spec.json').read_bytes()),
        source_locks=plan['source_lock'],source_evidence=plan['historical_evidence'],
        stages=dict(attention=validate['attention_native_gate'],D0_D2='complete_for_fixed_archive_panel',
                    D1='complete_for_fixed_panel' if all(r['prediction_source'] for r in timeline) else 'partial_archived_coverage'),
        config={key:plan[key] for key in ('seed','L','B','steps','temperature','selection_seed','confidence_threshold',
                                        'threshold_source','attention_steps','gate_steps','layers','selection_rule')},
        counts=dict(native_archive_frames=len(timeline),D1_covered_frames=sum(r['prediction_source'] is not None for r in timeline),
                    panel_requests=len(plan['states']),positive_cases=len(plan['attention_steps']),
                    planned_attention_query_matches=len(ctrl),attention_rows_measured=len(rows)),
        historical_cpu_or_GPU_runs_reused=True,new_gpu=validate.get('run'),
        extra_original_requests=0,artifacts_sha256=artifacts))
    print(validate['stage'],len(timeline),'archive frames',len(rows),'attention rows')


if __name__=='__main__':
    main()
