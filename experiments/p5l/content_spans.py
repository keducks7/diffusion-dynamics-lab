"""P4 lexical definitions plus audited character-to-token alignment."""
import re,collections
MASK=156895;EOS=156892
WORD=r"[^\W_]+(?:['’\-][^\W_]+)*"
def lexical_spans(text):
 matches=list(re.finditer(WORD,text,re.UNICODE));units=[];cur=[];previous=0
 for m in matches:
  gap=text[previous:m.start()]
  if cur and any(not c.isspace() or c in '\n\r' for c in gap):units.append(cur);cur=[]
  cur.append(m);previous=m.end()
 if cur:units.append(cur)
 out=[]
 def emit(kind,first,second):
  words=first+second
  out.append(dict(kind=kind,words=[m.group().casefold() for m in first],char_spans=[[m.start(),m.end()] for m in words],first_chars=[first[0].start(),first[0].end()],later_chars=[second[0].start(),second[0].end()]))
 for ws in units:
  for i in range(1,len(ws)):
   if ws[i].group().casefold()==ws[i-1].group().casefold():emit('R1',[ws[i-1]],[ws[i]])
  for k in range(2,min(16,len(ws)//2)+1):
   for i in range(len(ws)-2*k+1):
    left=ws[i:i+k];right=ws[i+k:i+2*k];v=[m.group().casefold() for m in left]
    if len(set(v))>1 and v==[m.group().casefold() for m in right]:emit('R2',left,right)
 seen={}
 for s in re.finditer(r'[^.!?。！？\n\r]+',text):
  ws=[m for m in matches if s.start()<=m.start()<s.end()]
  key=tuple(m.group().casefold() for m in ws)
  if len(ws)>=4:
   if key in seen:emit('R3',seen[key],ws)
   else:seen[key]=ws
 return out

def detect(ids,tok):
 stop=ids.index(EOS) if EOS in ids else len(ids);body=list(ids[:stop]);result=[];unmapped=0;chunks=[];start=None
 for i in range(len(body)+1):
  if i<len(body) and body[i]!=MASK:
   if start is None:start=i
  elif start is not None:chunks.append((start,i));start=None
 text_parts=[];offsets=[];bad=[];cursor=0
 for lo,hi in chunks:
  segment=body[lo:hi];text=tok.decode(segment,skip_special_tokens=False,clean_up_tokenization_spaces=False)
  encoded=tok(text,add_special_tokens=False,return_offsets_mapping=True)
  aligned=list(encoded['input_ids'])==segment and '\ufffd' not in text
  if aligned:offsets.extend((lo+j,cursor+x,cursor+y) for j,(x,y) in enumerate(encoded['offset_mapping']))
  else:bad.append((cursor,cursor+len(text)))
  text_parts.append(text);cursor+=len(text)+1
 text='\n'.join(text_parts)
 for span in lexical_spans(text):
  def positions(intervals):return sorted({pos for pos,a,b in offsets if b>a and any(b>x and a<y for x,y in intervals)})
  aligned=not any(b>x and a<y for a,b in bad for x,y in span['char_spans'])
  span.update(mapped=aligned,positions=positions(span['char_spans']) if aligned else [],first_positions=positions([span['first_chars']]) if aligned else [],later_positions=positions([span['later_chars']]) if aligned else [],text=text)
  if not aligned:unmapped+=1
  span['token_ids']=[body[p] for p in span['positions']];result.append(span)
 return dict(flags={k:any(s['kind']==k for s in result) for k in ['R1','R2','R3']},spans=result,unmapped_spans=unmapped,effective_end=stop,masked_before_eos=body.count(MASK),text=text)

def failure_category(span,editable,changed,persisted):
 scope=set(span['positions'])&set(editable)
 if not scope:return 'outside_editable_range'
 if not scope&set(changed):return 'inside_not_triggered'
 return 'edited_still_repeated' if persisted else 'repaired_by_logged_T2T'
