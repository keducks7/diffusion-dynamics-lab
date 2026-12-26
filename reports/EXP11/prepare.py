import csv,gzip,json,re,sys
from pathlib import Path
from tokenizers import Tokenizer
from hashlib import sha256
ROOT=Path.cwd()
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'checkout/experiments/postcommit_remask_20261118/DVLM-Repetition'))
from records import MASK,EOT,read,validate_path,sha,rows
M=read(ROOT/'run100/manifest.json')
V=read(ROOT/'run100/model_revision.json')
W=read(ROOT/'profile/weight_verification.json')
assert W['revisions']==V['revisions']
assert sha(Path(W['model_view'])/'config.json')==W['model_view_config_sha256']
assert sha(ROOT/'run100/model_revision.json')==M['model_revision_sha256']
token_path=ROOT/'profile/paper_model/tokenizer.json'
assert sha(token_path)==V['tokenizer_sha256']
tok=Tokenizer.from_file(str(token_path))
config=dict(L=256,B=32,S=256,tau=.9,temperature=0,seed=0,prompt='Please describe the image in detail.',
            resume_budget='Original remaining per-block Forward allowance, plus hard ceiling at original total NFE. No dummy Forward or reopening earlier blocks.',
            expanded_rule='Within target sentence, add up to four complete words on each side of original span.',
            sentence_rule='Original contiguous sentence including terminal punctuation. Ranges are set using archive for the diagnostic.',
            vision_rule='Same pixel and prefill geometry; subject-incompatible donor selected before reading counterfactual outcomes.',
            model_revision=V,weight_receipt_sha256=sha(ROOT/'profile/weight_verification.json'),cases=[])
audit=[]
from collections import defaultdict
qa=defaultdict(dict)
for x in rows(HERE/'qa.jsonl'):
    if 'arm' in x:qa[x['image_id']][x['arm']]=x['text']
panel={x['image_id']:x for x in M['panel']}
for f in rows(HERE/'frozen.jsonl'):
    i=f['image_id'];p=ROOT/'exp7_exp10/native'/f'block32_threshold_090__{i}.json.gz'
    assert sha(p)==f['native_sha256']
    r=validate_path(read(p));idx=f['frame']-1;step=r['trace'][idx];state=step['before']; pos=f['positions']
    assert sha256(json.dumps(state,separators=(',',':')).encode()).hexdigest()==f['state_sha256']
    assert sha(ROOT/'images'/panel[i]['image'])==f['image_sha256']==r['image_sha256']
    assert panel[i]['prompt']==f['Q0']==config['prompt']
    assert tok.decode(state,skip_special_tokens=False)==f['real_before']
    assert any(state[j]==MASK for j in pos) and set(pos)&set(step['positions'])
    assert r['L']==256 and r['B']==32 and r['tau']==.9
    text=r['text'];enc=tok.encode(text,add_special_tokens=False)
    assert enc.ids==r['ids'] and tok.decode(r['ids'])==text
    lo,hi=enc.offsets[pos[0]][0],enc.offsets[pos[-1]][1]
    assert text[lo:hi].strip()==f['target_quote'].strip()
    sentences=[m for m in re.finditer(r'[^.!?\n\r]+[.!?]+',text) if m.start()<=lo and hi<=m.end()]
    assert len(sentences)==1,(i,lo,hi)
    sentence=sentences[0]
    words=[(m.start()+sentence.start(),m.end()+sentence.start()) for m in re.finditer(r"[^\W_]+(?:['’\-][^\W_]+)*",sentence.group())]
    left=[a for a,b in words if b<=lo]; right=[b for a,b in words if a>=hi]
    def span(a,b):
        indexes=[j for j,(x,y) in enumerate(enc.offsets) if x<y and x<b and y>a]
        assert indexes==list(range(indexes[0],indexes[-1]+1))
        assert not text[enc.offsets[indexes[0]][0]:a].strip() and not text[b:enc.offsets[indexes[-1]][1]].strip()
        return indexes
    ranges={'A':[],'B':pos,'C':span(left[-min(4,len(left))] if left else lo,right[min(4,len(right))-1] if right else hi),
            'D':span(sentence.start(),sentence.end())}
    blocks=[]
    for arm,positions in ranges.items():
        committed=[j for j in positions if state[j]!=MASK]
        blocked=[j for j in committed if j<step['block_start']]
        status='INFEASIBLE_CLOSED_BLOCK' if blocked else 'READY'
        if arm!='A' and not committed:status='NO_COMMITTED_TOKENS'
        blocks.append(dict(arm=arm,positions=positions,remasked=committed,closed_block_positions=blocked,status=status))
    item=dict(f,block_start=step['block_start'],block_end=step['block_end'],original_nfe=r['nfe'],frame_index=idx,arms=blocks,
              native_path=str(p),qa=qa[i],sentence=sentence.group(),image_row=panel[i],
              diagnostic_target={108982:' short dark bill',394478:' a small screen to the right',397063:' rests on an open palm',
              504977:' the seat beside her is empty',473299:' a ski lift above the slope',567198:' rocks on the ground'}[i])
    config['cases'].append(item)
    audit.append(dict(image_id=i,forward=f['frame'],trace_sha=f['native_sha256'],state_sha=f['state_sha256'],image_sha=f['image_sha256'],
                      mask_positions=json.dumps([j for j,t in enumerate(state) if t==MASK]),active_block_start=step['block_start'],
                      prompt=f['Q0'],original_text=text,span_plan=json.dumps(blocks),status='VERIFIED'))
for r in W['verified']:
    p=Path(r['path']); assert p.stat().st_size==r['size'] and sha(p)==r['sha256'],p
(HERE/'experiment_config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2))
with (HERE/'state_validation.csv').open('w',newline='') as out:
    writer=csv.DictWriter(out,fieldnames=list(audit[0]));writer.writeheader();writer.writerows(audit)
for c in config['cases']:
    print(c['image_id'],c['block_start'],c['original_nfe']-c['frame']+1,[(x['arm'],len(x['positions']),len(x['remasked']),x['status']) for x in c['arms']])
