from pathlib import Path
import gzip,json,collections
P=Path('/root/lkd/study_20261108/dLLM-dVLM-Phenomena');A=P/'outputs/p4/a';dest=A/'phase_s32_20261110';facts={}
for m in ['Vanilla','Cache','CoTA++']:
 folder=A/'n100'/f'{m}_B32_S32';marker=json.loads((folder/'complete.json').read_text());root=Path(marker.get('observation_root',str(folder/'attempt1')))
 with gzip.open(root/'000.json.gz','rt') as f:record=json.load(f)
 data=record['observations'];first=[x for x in data['forwards'] if x['context']['block_index'] not in {y['context']['block_index'] for y in data['forwards'] if y['forward']<x['forward']}]
 full={p:[dict(forward=x['forward'],clock=x['clock'],block=x['context']['block_index']) for x in data['cache_events'] if x.get('cache_layer')==0 and x['action']=='set' and x.get('feature')=='kv_cache' and x.get('partition')==p and x.get('write_scope_basis')=='full_partition_refresh'] for p in ['gen','prompt']}
 first_gets=[]
 for boundary in first:
  if boundary['context']['block_index']==0:continue
  f=boundary['forward']
  for p in ['gen','prompt']:
   rows=[x for x in data['cache_events'] if x['forward']==f and x.get('cache_layer')==0 and x['action']=='get' and x.get('feature')=='kv_cache' and x.get('partition')==p]
   if rows:
    x=rows[0];ages=x.get('kv_age_by_position') or [];completed=boundary['context']['completed_generated'][1]
    first_gets.append(dict(forward=f,block=boundary['context']['block_index'],partition=p,clock=x['clock'],position_count=len(ages),known_age_min=min([a for a in ages if a is not None],default=None),known_age_max=max([a for a in ages if a is not None],default=None),completed_generated_0_age=ages[0] if p=='gen' and completed and ages else None,completed_generated_last_age=ages[completed-1] if p=='gen' and completed and len(ages)>=completed else None,unknown_age_positions=sum(a is None for a in ages)))
 counts=collections.Counter((x['implementation'],x['mask']['present'],x['mask'].get('all_zero'),x.get('is_causal')) for x in data['attention'])
 facts[m]=dict(image=record['image'],nfe=data['nfe'],reset_events=[dict(forward=x['forward'],context=x['context']) for x in data['cache_events'] if x['action']=='reset'],first_forward_per_block=[dict(forward=x['forward'],context=x['context'],full_input_shape=x['full_input_shape'],mask_at_model_boundary=x['mask_at_model_boundary']) for x in first],layer0_full_KV_writes=full,layer0_boundary_get_ages=first_gets,attention_mask_call_counts=[dict(implementation=k[0],mask_present=k[1],all_zero=k[2],is_causal=k[3],calls=v) for k,v in counts.items()],evidence_scope='Fixed index0 only; cache ages from logged KV writes, not model counterfactual or semantic failure proof')
 values=[]
 for forward in [1,9,17,25]:
  matches=[x for x in data['attention'] if x['forward']==forward and x.get('attention_layer',x.get('layer'))==0 and x['implementation'] in ['actual_SDPA_call','native_cache_attention_forward_for_cache']]
  assert len(matches)==1;v=matches[0];values.append({k:v.get(k) for k in ['forward','implementation','query_tokens','key_tokens','value_tokens','mask','is_causal']})
 facts[m]['layer0_first_attention_each_block']=values
(dest/'first_case_crossblock.json').write_text(json.dumps(facts,indent=2));print(json.dumps(facts,indent=2)[:16000])
