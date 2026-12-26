import csv,gzip,json,re,sys
from pathlib import Path
from statistics import mean

H=Path(__file__).resolve().parent
R=H.parent
sys.path.insert(0,str(R/'EXP13-A'))
from build import TOK,content_metrics,signature

SPLIT_PATH=R/'EXP13-A/dataset_split.json'
NATIVE_PATH=R/'EXP13-A/native_projection.jsonl.gz'
ATT_PATH=R/'EXP13-A/attention_projection.jsonl.gz'
STOP=re.compile(r'^(?:he|she|it|they|his|her|its|their|these|those|this|that|which|therefore|however|also|then|again|both|the other|the latter|the former|as mentioned|respectively)\b',re.I)
SENTENCE=re.compile(r'[^.!?\n\r]+[.!?](?![.!?])')
GUARD_WORDS={'not','no','never','only','possibly','probably','perhaps','might','may','seem','appear'}
GENERIC={'image','picture','photo','photograph','scene','depict','show','feature','overall'}

def jl(p):
    op=gzip.open if p.suffix=='.gz' else open
    with op(p,'rt') as f:
        return [json.loads(x) for x in f if x.strip()]

def dump(p,data):
    p.write_text(''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in data))

def write(p,rows):
    if not rows:
        return
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)

def csv_rows(p):
    with p.open() as f:
        return list(csv.DictReader(f))

def read(p):
    return json.loads(p.read_text())

def avg(x):
    z=[v for v in x if v is not None]
    return mean(z) if z else None

def r3(text):
    words=[signature(m[0]) for m in SENTENCE.finditer(text)]
    complete=[w for w in words if len(w)>=4]
    return len(complete)-len(set(complete))
