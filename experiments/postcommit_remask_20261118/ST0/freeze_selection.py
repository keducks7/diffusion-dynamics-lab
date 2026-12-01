import csv,hashlib,json,random,re,sys
from pathlib import Path
here=Path(__file__).resolve().parent
base=here.parent
sys.path.insert(0,str(base))
from e1 import TOKENIZER,Tokenizer
paths=sorted([p for p in base.glob('*/plan.json') if p.parent!=here]+list(base.glob('*/input.json'))+
             [base/'e1_cases.jsonl',base/'E8/panel.json',base/'E8/image_plan.json',base/'L0/oracle_case_freeze.json'])
cases=set()
images=set()
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
for p in paths:
 s=p.read_text()
 cases.update(int(i) for i in re.findall(r'(?:Vanilla|CoTA\+\+)_S(?:32|64|128)_(\d{3})\b',s))
 images.update(int(i) for i in re.findall(r'COCO_val2014_(\d{12})',s))
images.add(68050)  # Named P4-A CoTA++ recovery/allocator diagnostic case.
index={int(r['source_index']):r for r in csv.DictReader((base/'e1_taxonomy.csv').open()) if r['condition']=='Vanilla_S32'}
pool=[i for i,r in sorted(index.items()) if i not in cases and int(r['image_id']) not in images]
assert len(index)==100 and len(pool)>=8
seed=20261129
selected=random.Random(seed).sample(pool,8)
tk=Tokenizer.from_file(str(TOKENIZER))
prompts={'P1':'Describe the image briefly, focusing on the main subject and its most important visible details only.',
         'P2':'Describe the image fully, including the main objects, attributes, spatial relations, and scene.'}
prompt_rows={name:{'text':txt,'raw_prompt_token_ids':tk.encode(txt,add_special_tokens=False).ids}
    for name,txt in prompts.items()}
rows=[dict(panel_index=j,source_index=i,image_id=int(index[i]['image_id']),image=index[i]['image'],
           image_sha256=sha(base/'sources/images/images'/index[i]['image'])) for j,i in enumerate(selected)]
data=dict(seed=seed,criterion='Random sample without replacement from P2 COCO100 after excluding image IDs and case indices in archived focused E1–E14/L0 panels plus the named prior P4-A recovery case 68050. No P2 output quality or text used.',
          exclusion_sources={str(p.relative_to(base)):sha(p) for p in paths}, eligible_pool=pool,
          excluded_case_indices=sorted(cases),excluded_image_ids=sorted(images),images=rows,
          prompts=prompt_rows,tokenizer_sha256=sha(TOKENIZER))
p=here/'selection.json'
s=json.dumps(data,ensure_ascii=False,indent=2)+'\n'
if p.exists():assert p.read_text()==s
else: p.write_text(s)
print(len(pool),[(k,len(r['raw_prompt_token_ids'])) for k,r in prompt_rows.items()]);print(*rows,sep='\n')
