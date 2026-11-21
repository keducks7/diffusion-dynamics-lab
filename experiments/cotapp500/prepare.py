from pathlib import Path
import json,hashlib,zipfile,shutil,ast,sys,time
R=Path('/root/lkd');S=R/'resume_20261109';D=S/'cotapp500_20261109';P=R/'study_20261108/dLLM-dVLM-Phenomena';C=R/'study_20261108/cota-22938';B=R/'runtime_20261108';OUT=P/'outputs/cotapp500'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);b=json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)
 if p.exists():assert p.read_text()==b,'Existing preparation differs: '+str(p)
 else:p.write_text(b)
source=P/'data/coco500_final.json';spec=json.loads(source.read_text());images=spec['files'];assert len(images)==len(set(images))==500
archive=S/'coco500_restore/val2014.zip';assert archive.stat().st_size==6645013297
previous=json.loads((S/'coco500_restore/state.json').read_text());assert previous['stage']=='fixed500_images_verified'
image_root=D/'images500';image_root.mkdir(exist_ok=True);hashes=[]
with zipfile.ZipFile(archive) as z:
 for name in images:
  existing=C/'coco2014/val2014'/name;dst=image_root/name
  if existing.exists():
   if not dst.exists():dst.symlink_to(existing)
   data=dst.read_bytes();origin='previously_restored_seed42_image'
  else:
   data=z.read('val2014/'+name)
   if dst.exists():assert dst.read_bytes()==data
   else:dst.write_bytes(data)
   origin='CRC_verified_file_from_previously_LFS_verified_archive'
  hashes.append(dict(file=name,bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),origin=origin))
save(D/'images500.json',dict(spec,src=str(image_root)))
save(D/'image_identity.json',dict(source_list_sha256=sha(source),archive_source=json.loads((S/'coco500_restore/source.json').read_text()),archive_prior_verification=str(S/'coco500_restore/state.json'),images=hashes,new_images_old22938_individual_SHA_unavailable=True))
train=D/'train';src=B/'lladav_runview/runtime/train'
if not train.exists():shutil.copytree(src,train,symlinks=False,ignore=shutil.ignore_patterns('__pycache__','*.pyc','.git'))
model=train/'llava/model/language_model/modeling_llada.py';original=(src/'llava/model/language_model/modeling_llada.py').read_text()
anchor='                    # === EXP3-PATCH (a): n-gram penalty baseline (opt-in, ngram > 0)'
assert original.count(anchor)==1
patch='''                    # COTAPP500 opt-in strong control, single-position commits only.
                    if bool(kwargs.get('strict_adjacent_ban', False)):
                        assert steps == gen_length == block_length, 'Adjacent control requires one commit per step'
                        from adjacent_constraint import bans as _adjacent_bans
                        _adj_g0 = int(inputs_embeds.shape[1])
                        _adj_seq = x[0, _adj_g0:_adj_g0 + gen_length].tolist()
                        _adj_excluded = {126348, 126081, 126080, 126346, 126347}
                        for _adj_p, _adj_ids in _adjacent_bans(_adj_seq, mask_id, _adj_excluded).items():
                            if _adj_ids:
                                logits[0, _adj_g0 + _adj_p, list(_adj_ids)] = -float('inf')

'''
modified=original.replace(anchor,patch+anchor);assert modified.replace(patch,'')==original;compile(modified,str(model),'exec');model.write_text(modified)
provenance=dict(original_file=str(src/'llava/model/language_model/modeling_llada.py'),original_sha256=hashlib.sha256(original.encode()).hexdigest(),overlay_file=str(model),overlay_sha256=sha(model),only_opt_in_logit_constraint_added=True,source_unchanged_when_removed=True,all_existing_runtime_files_untouched=True)
save(D/'source_provenance.json',provenance)
driver=(B/'lladav_runview/paper_driver.py').read_text();save_driver=D/'paper_driver.py'
if save_driver.exists():assert save_driver.read_text()==driver
else:save_driver.write_text(driver)
arms=['Vanilla','Cache','CoTA','CoTA++','Cache_AdjacentBan'];reuse_counts={};tasks=[]
jobs=json.loads((C/'baseline_jobs.json').read_text())
for L in [64,128,512]:
 for arm in arms:
  candidates={}
  def add_rows(path,nfe=None):
   path=Path(path);fingerprint=sha(path)
   for idx,line in enumerate(path.read_text().splitlines()):
    if not line.strip():continue
    row=json.loads(line);image=row['image']
    if image not in images:continue
    if image in candidates:assert candidates[image]['row']['ids']==row['ids'],'Conflicting saved IDs'
    candidates[image]=dict(image=image,row=row,source_file=str(path),source_sha256=fingerprint,source_index=idx,nfe=nfe)
  if arm in ['Vanilla','Cache']:
   id=f'L{L}_B{L}_'+('vanilla' if arm=='Vanilla' else 'cache')
   match=next((j for j in jobs if j['id']==id and j['status']=='complete'),None)
   if match:
    cfg=match['config'];assert cfg['length']==L and cfg.get('block',L)==L and cfg.get('steps',L)==L
    add_rows(Path(match['out'])/'outputs.jsonl')
  if L==128 and arm!='Cache_AdjacentBan':
   q=P/'outputs/p2/n100'/f'{arm}_S128';assert json.loads((q/'complete.json').read_text())['n']==100
   add_rows(q/'native/outputs.jsonl',128)
  selected=[candidates[x] for x in images if x in candidates];save(D/'reuse'/f'{arm}_L{L}.json',dict(arm=arm,length=L,rows=selected,selection='Exact fixed-image identity and matching L=B=Steps, method settings; no result-based choice'))
  reuse_counts[f'{arm}_L{L}']=len(selected)
  for phase in ['pilot3','formal500']:
   tasks.append(dict(id=f'{phase}_{arm}_L{L}',phase=phase,arm=arm,length=L,out=str(OUT/phase/f'{arm}_L{L}'),reused=0 if phase=='pilot3' else len(selected),generate=3 if phase=='pilot3' else 500-len(selected)))
tasks.sort(key=lambda t:(t['phase']!='pilot3',[128,64,512].index(t['length']),arms.index(t['arm'])))
save(D/'tasks.json',tasks)
plan=dict(dataset='Preserved code-version coco500_final, fixed supplied order; publication-version mapping remains a stated provenance limit',source_list=str(source),source_list_sha256=sha(source),model='LLaDA-V',model_revision='a10ba1790083e10e07cfcab6e7be93e1823f5792',vision_revision='e8e487298228002f3d8a82e0cd5c8ea9c567f57f',lengths=[64,128,512],B_equals_L=True,steps_equals_L=True,seed=0,temperature=0,batch=1,cache=[25,7,0.25],arms=arms,formal_conditions=15,pilot_conditions=15,formal_target_rows=7500,reuse_counts=reuse_counts,new_formal_rows=sum(t['generate'] for t in tasks if t['phase']=='formal500'),simple_baseline='Cache plus opt-in hard -inf ban of already committed left/right identical raw IDs; exactly one committed position per step audited; EOS excluded, no output deletion',metrics=['raw and layout-filtered ARR/SRR','pooled MRL/ARL/p95RL','seq-rep2/4 and Distinct2','content R1/R2/R3','EOS/masks','native NFE, validation NFE, reused NFE availability','image factuality/detail/coherence quality review'],quality_pending=True,overall_complete=False,priority='Existing running tasks untouched; P4 new tasks first; P4/own failure and P4B hold block new claims',resource_policy='Existing 32000MiB stable60s, cap<=28672MiB and free-6144; no approval to raise cap inferred',paper_url='https://arxiv.org/html/2610.23290#S6',CoTA_reference='Saved release gated CTAE sigma5 gamma.5 + ctx CTEV lambda.75 window1; implementation/formula differences remain disclosed',CoTApp='reroute_q layers24..31 zero-index, theta1 w5; DAR legacy r4; CTEV ctx lambda.25 w5 layers26..30',no_other_models_or_backends_in_this_queue=True)
save(D/'protocol.json',plan)
sys.path.insert(0,str(D));from adjacent_constraint import cpu_checks
checks=cpu_checks()
for path in D.glob('*.py'):compile(path.read_text(),str(path),'exec');ast.parse(path.read_text())
save(D/'cpu_readiness.json',dict(passed=True,constraint_checks=checks,source_overlay_reversible=True,all500_images_present=True,all_frozen_reuse_sources_hashed=True,GPU_native_trace_gate_passed=False,model_generation_started=False,manager_not_started_yet=True))
print(json.dumps(dict(formal_conditions=15,pilots=15,images=500,reuse_counts=reuse_counts,new_formal_rows=plan['new_formal_rows'],CPU_passed=True,GPU_started=False)))
