"""Create a task-owned path-only runtime view; never loads models or starts generation."""
from pathlib import Path
import hashlib,json,os,time
B=Path('/root/likeda/p2p3-22642');S=B/'lladav_runtime_source';V=B/'lladav_runview';R=Path('/root/likeda/models')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 manifest=json.loads((S/'runtime_bundle_manifest.json').read_text())
 for name,expected in manifest['sha256'].items():assert sha(S/name)==expected,name
 models={}
 for name in ['LLaDA-V','siglip2-so400m-patch14-384']:
  root=R/name;m=json.loads((root/'download_verified.json').read_text());assert m['complete']
  for entry in m['files']:assert (root/entry['name']).stat().st_size==entry['size']
  models[name]=m['revision']
 original=json.loads((S/'paper_model_config.original.json').read_text());official=json.loads((R/'LLaDA-V/config.json').read_text())
 difference={k for k in set(original)|set(official) if original.get(k)!=official.get(k)};assert difference<= {'mm_vision_tower'},difference
 assert not V.exists(),'Existing runview preserved; inspect readiness rather than overwrite'
 V.mkdir();view=V/'paper_model';view.mkdir()
 for entry in json.loads((R/'LLaDA-V/download_verified.json').read_text())['files']:
  if entry['name']!='config.json':(view/entry['name']).symlink_to(R/'LLaDA-V'/entry['name'])
 config=dict(original);config['mm_vision_tower']=str(R/'siglip2-so400m-patch14-384');(view/'config.json').write_text(json.dumps(config,indent=2))
 driver=(S/'paper_driver.py').read_text();mapping={'/root/lkd/cota-22938/paper_model':str(view),'/root/lkd/dLLM-dVLM-Phenomena/eval':str(S/'eval')}
 for before,after in mapping.items():assert driver.count(before)==1;driver=driver.replace(before,after)
 compile(driver,str(V/'paper_driver.py'),'exec');(V/'paper_driver.py').write_text(driver)
 images=json.loads((S/'images100.original.json').read_text());assert len(images['files'])==len(set(images['files']))==100
 images['src']=str(S/'images100');assert all((Path(images['src'])/name).is_file() for name in images['files']);(V/'images100.json').write_text(json.dumps(images,indent=2))
 environment=dict(PYTHONPATH=':'.join(str(S/p) for p in ['runtime/train','eval','p2p3'])+':'+str(B/'p4'),LLADA_CONF_GEN_ONLY='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
 (V/'runtime_environment.json').write_text(json.dumps(environment,indent=2))
 record=dict(time=time.time(),original_source_bundle=str(S),path_mapping=mapping,model_revisions=models,
             config_change={'mm_vision_tower':{'before':original['mm_vision_tower'],'after':config['mm_vision_tower']}},
             images_change={'src':{'before':manifest['original_images_spec']['src'],'after':images['src']}},
             fixed_image_files_unchanged=images['files']==manifest['original_images_spec']['files'],
             original_driver_sha256=sha(S/'paper_driver.py'),runview_driver_sha256=sha(V/'paper_driver.py'),
             files_sha256={str(f.relative_to(V)):sha(f) for f in [V/'paper_driver.py',view/'config.json',V/'images100.json',V/'runtime_environment.json']},
             gpu_native_observer_ids_nfe_passed=False,formal_started=False,scope='Path-only preparation; do not bypass C completion, environment verification, or native replay gates')
 (V/'prepared.json').write_text(json.dumps(record,indent=2));print(json.dumps(record,indent=2))
if __name__=='__main__':main()
