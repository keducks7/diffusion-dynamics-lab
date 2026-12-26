import json,re,sys,collections,math
from pathlib import Path
data=json.loads(Path('review_text_index.json').read_text())
stop=set("the of is and are in on with a an it as by has this these that there be to for from image picture appears can seen also their its seems which other some one two they at situated positioned".split())
for n,r in enumerate(data):
 if not int(sys.argv[1])<=n<int(sys.argv[2]):continue
 s=r['sent'];words=[set(re.findall("[a-z]+",x.lower()))-stop for x in s]
 pairs=[]
 for i,w in enumerate(words):
  for j in range(i+1,len(s)):
   v=words[j]; common=w&v
   if v and w:pairs.append((len(common)/math.sqrt(len(w)*len(v)),i,j))
 print(n,r['image_id'])
 for score,i,j in sorted(pairs,reverse=True)[:2]:print(f' {i}/{j}: {s[i].strip()} | {s[j].strip()}')
