"""Write assistant labels for complete unique changed texts, pinned by hash."""
import csv,sys
from pathlib import Path
H=Path(__file__).resolve().parent
F=['image_id','text_sha256','verdict','semantic_target_before','semantic_target_after',
   'repeat_absolute_before','repeat_absolute_after','correct_facts_preserved','new_correct_facts',
   'hallucination','language','note']
with (H/'review_queue.csv').open() as f:queue=list(csv.DictReader(f))
with (H/'quality_annotations.csv').open('a+',newline='') as f:
    f.seek(0);old={r['text_sha256'] for r in csv.DictReader(f)}
    if f.tell()==0:csv.DictWriter(f,F).writeheader()
    w=csv.DictWriter(f,F)
    for line in sys.stdin:
        h,*fields=line.rstrip('\n').split('\t')
        [row]=[r for r in queue if r['text_sha256'].startswith(h)]
        if row['text_sha256'] in old:continue
        assert len(fields)==len(F)-2,(h,len(fields))
        d=dict(zip(F[2:],fields))
        w.writerow(dict(image_id=row['image_id'],text_sha256=row['text_sha256'],**d))
