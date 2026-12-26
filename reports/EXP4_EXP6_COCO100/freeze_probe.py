import sys,json,gzip
from pathlib import Path
from PIL import Image
R=Path.cwd(); P=R/'exp456_cpu'
sys.path.insert(0,str(R/'checkout/experiments/postcommit_remask_20261118/DVLM-Repetition'))
from records import sha,fingerprint,read,save
evidence=R/'summaries_20261212/review_bad_cases/rq_metrics.json'
g=P/'cf_gate.json';save(g,dict(status='PARTIALLY_SUPPORTED',allow_fixed_state_probe=True,evidence=str(evidence),evidence_sha256=sha(evidence),scope='Only exploratory drift difference in 5 images motivates distinguishing attention from conditional sensitivity; not a dependence finding'))
panel=read(R/'run100/manifest.json')['panel'];cases=[];excluded=[]
for img,q,j in [(356742,21,4),(504977,82,65),(473299,133,148)]:
 c=next(x for x in read(P/'cf_candidate_pool.json') if x['image_id']==img and x['positions']==[q,j])
 rpath=R/'run100/groups/block32_threshold_090/measured'/(c['path']+'.json.gz');r=read(rpath);frame=r['trace'][c['forward']-1]
 ds=sorted(x['image_id'] for x in panel if x['image_id']!=img and list(Image.open(R/'images'/x['image']).size)==r['geometry']['size'])
 if not ds:excluded.append([img,'NO_SAME_SIZE_DONOR']);continue
 cases.append(dict(c,native_sha256=sha(rpath),state_sha256=fingerprint(frame['before']),donor_image_id=ds[0],reviewed_fact_candidate_ids={str(i):r['ids'][i] for i in [q,j]},native_selected=frame['positions']))
save(P/'cf_freeze.json',dict(frozen_before_probe=True,gate_sha256=sha(g),cases=cases,excluded=excluded,donor_rule='smallest different frozen panel image ID with identical pixel size',selection='paired content queries within same active block, same forward, inspected for distinct fact roles; exploratory offline selection, no outcome selection'))
print([(c['image_id'],c['donor_image_id']) for c in cases],excluded)
