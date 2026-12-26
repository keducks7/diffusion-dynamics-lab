"""Screen the fully annotated atomic repetitions for active-block span proposals."""
import csv,json,re,sys,hashlib
from collections import defaultdict,Counter
from pathlib import Path
from tokenizers import Tokenizer
ROOT=Path.cwd()
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'checkout/experiments/postcommit_remask_20261118/DVLM-Repetition'))
from records import MASK,EOT,read,validate_path,sha,rows
M=read(ROOT/'run100/manifest.json')
V=read(ROOT/'run100/model_revision.json')
T=ROOT/'profile/paper_model/tokenizer.json'
assert sha(T)==V['tokenizer_sha256']
tok=Tokenizer.from_file(str(T))
metadata={r['image_id']:r for r in read(ROOT/'summaries_20261212/per_image.json')['block32_threshold_090']}
images={x['image_id']:x for x in M['panel']}
facts=list(rows(HERE/'atomic_mentions.jsonl'))
by_image=defaultdict(list)
for f in facts:
    if f['novelty']=='repeat' and f['visual_status']=='supported':
        q=facts[f['reference']]
        assert q['image_id']==f['image_id'] and q['fact']==f['fact']
        by_image[f['image_id']].append((q,f))
word=re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*")
stop={'the','a','an','are','is','in','it','of','to','on','with','and','this','image','photo','scene','that','which','its','there','as','also'}
def tokens(text):return [(m.group().casefold(),m.start(),m.end()) for m in word.finditer(text)]
def find_anchors(ref,target):
    first=tokens(ref['context']);second=tokens(target['context'])
    seeds={v for v in re.findall(r'[a-z]+',target['fact'].lower()) if v not in stop}
    pieces=set()
    for n in range(2,7):
        known={tuple(x[0] for x in first[k:k+n]) for k in range(len(first)-n+1)}
        for k in range(len(second)-n+1):
            seq=second[k:k+n]
            values=tuple(x[0] for x in seq)
            if values in known and any(x in seeds or x.rstrip('s') in seeds for x in values) and len(set(values)-stop)>=1:
                pieces.add((k,k+n-1))
    # Larger fragments first, without selecting on intervention outcomes.
    return sorted(pieces,key=lambda w:(-(w[1]-w[0]),w[0]))
def map_span(encoded,text,a,b):
    pos=[j for j,(x,y) in enumerate(encoded.offsets) if x<y and x<b and y>a]
    if not pos or text[encoded.offsets[pos[0]][0]:a].strip() or text[b:encoded.offsets[pos[-1]][1]].strip():return []
    return pos
def ending(text):
    return bool(re.search(r'[.!?。！？]$',text.strip()))
reports=[];selected=[]
for image,group in sorted(by_image.items()):
    meta=metadata[image];path=ROOT/'run100/groups/block32_threshold_090/measured'/(meta['path']+'.json.gz')
    assert sha(path)==meta['record_sha256']
    r=validate_path(read(path));text=r['text'];enc=tok.encode(text,add_special_tokens=False)
    if enc.ids!=r['ids']:
        reports.append(dict(image_id=image,status='TOKEN_ROUNDTRIP_MISSING',facts=len(group)));continue
    per_block=defaultdict(list)
    for index,frame in enumerate(r['trace']):per_block[frame['block_start']].append((index,frame))
    options=[];counts=Counter()
    for reference,target in group:
        lo,hi=target['char_start'],target['char_end']
        if not ending(target['context']) or not ending(reference['context']):continue
        dp=map_span(enc,text,lo,hi)
        rp=map_span(enc,text,reference['char_start'],reference['char_end'])
        if not dp or not rp or dp[0]//32!=dp[-1]//32 or set(dp)&set(rp):
            counts['boundary_or_crossing']+=1;continue
        block=dp[0]//32*32;words=tokens(target['context'])
        for a,b in find_anchors(reference,target):
            bp=map_span(enc,text,lo+words[a][1],lo+words[b][2])
            cp=map_span(enc,text,lo+words[max(0,a-1)][1],lo+words[min(b+1,len(words)-1)][2])
            if not bp or not (set(bp)<set(cp)<set(dp)):continue
            for used,(idx,f) in enumerate(per_block[block]):
                state=f['before'];eot=state.index(EOT) if EOT in state else 256
                if dp[-1]>=eot or any(state[j]!=r['ids'][j] for j in rp):continue
                sets={arm:[j for j in pos if state[j]!=MASK] for arm,pos in [('B',bp),('C',cp),('D',dp)]}
                if not (sets['B'] and set(sets['B'])<set(sets['C'])<set(sets['D'])):continue
                masks=state[block:min(eot,block+32)].count(MASK)
                slack=32-used-masks-len(sets['D'])
                if slack<0 or any(state[j]==EOT for j in dp):continue
                item=dict(image_id=image,frame=idx+1,frame_index=idx,block_start=block,block_end=block+32,
                          active_masks=masks,used_in_active_block=used,block_budget=32-used,remaining_nfe=256-block-used,
                          archive_remaining_nfe=r['nfe']-idx,positions={'B':bp,'C':cp,'D':dp},remasked=sets,
                          reference_positions=rp,sentence=target['context'],reference_quote=reference['context'],
                          target_quote=text[enc.offsets[bp[0]][0]:enc.offsets[bp[-1]][1]],target_fact=target['fact'],
                          image_sha=r['image_sha256'],trace_sha=meta['record_sha256'],source_path=str(path),
                          state_sha=hashlib.sha256(json.dumps(state,separators=(',',':')).encode()).hexdigest(),
                          before=state,real_before=tok.decode(state,skip_special_tokens=False),native_text=text,geometry=r['geometry'],
                          image_row=images[image],slack=slack)
                options.append(item)
                break
    if options:
        item=min(options,key=lambda x:(-x['slack'],x['remaining_nfe'],-len(x['positions']['B']),x['frame'],x['target_fact']))
        assert sha(ROOT/'images'/images[image]['image'])==item['image_sha']==images[image]['image_sha256']
        selected.append(item)
    reports.append(dict(image_id=image,status='STRUCTURAL_PROPOSAL_QA_PENDING' if options else 'NO_VALID_PROPOSAL',facts=len(group),options=len(options)))
(HERE/'expanded_candidates.json').write_text(json.dumps(selected,ensure_ascii=False,indent=1))
with (HERE/'expanded_screen.csv').open('w',newline='') as out:
    w=csv.DictWriter(out,fieldnames=['image_id','status','facts','options']);w.writeheader();w.writerows(reports)
print('images',len(by_image),'retained',len(selected))
for c in selected:print(c['image_id'],c['frame'],c['remaining_nfe'],c['target_quote'],c['sentence'])
