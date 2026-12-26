import hashlib
import json
import re
import sys
from collections import defaultdict
from tokenizers import Tokenizer

tok=Tokenizer.from_file(sys.argv[1])
totals=defaultdict(lambda:dict(n=0,exact=0,whitespace_only=0,other=0,examples=[]))
for line in sys.stdin:
    config,image,ids,text=json.loads(line)
    audit=totals[config]
    audit['n']+=1
    body=ids[:ids.index(126348)] if 126348 in ids else ids
    decoded=tok.decode(body,skip_special_tokens=True)
    if decoded==text:
        audit['exact']+=1
    elif ' '.join(decoded.split())==' '.join(text.split()):
        audit['whitespace_only']+=1
    else:
        audit['other']+=1
        if len(audit['examples'])<3:
            audit['examples'].append(dict(image=image,stored=text[:180],decoded=decoded[:180]))
print(json.dumps(totals,ensure_ascii=False,indent=1))
