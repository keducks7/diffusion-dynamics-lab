"""Audit raw one-sentence compliance and exact retokenization at the local edit boundary."""
import json
import re
import sys
from pathlib import Path

H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'EXP13-A'))
from build import TOK, content_metrics
case={r['image_id']:r for r in json.loads((H/'frozen_dev.json').read_text())['cases']}
source=H/'evidence/B_results.jsonl'
out=H/'b_edit_audit.jsonl'
with source.open() as f,out.open('w') as w:
    for raw in map(json.loads,f):
        c=case[raw['image_id']]
        text=raw['text'].strip()
        # Single complete sentence conservatively; retain unparsed output for manual inspection.
        single=bool(re.fullmatch(r"[^.!?\r\n]+[.!?]",text) and
                    not re.match(r'(?i)^(replacement|revised|answer|here is)\b',text))
        # A secondary predeclared extraction arm uses the first closed sentence
        # after one exact heading. It never selects among later alternatives.
        stripped=re.sub(r'(?i)^\s*(?:replacement sentence|revised sentence|answer)\s*:\s*','',text,count=1)
        first=re.match(r'[^.!?\r\n]+[.!?]',stripped)
        diagnostic=first.group(0).strip() if first and not single else None
        prefix,suffix=c['prefix'],c['suffix']
        left,right=c['native_span_chars']
        source_text=c['native_text']
        span=c['positions']['D']
        original=TOK.encode(source_text,add_special_tokens=False).ids
        whitespace=source_text[left:right][:len(source_text[left:right])-len(source_text[left:right].lstrip())]
        replacement=whitespace+text
        modified=prefix+replacement+suffix if single else None
        new=TOK.encode(modified,add_special_tokens=False).ids if single else None
        before_n,after_n=span[0],len(original)-(span[-1]+1)
        preserved=(new[:before_n]==original[:before_n] and (not after_n or new[-after_n:]==original[-after_n:])) if new else None
        span_n=len(new)-before_n-after_n if preserved else None
        secondary=prefix+whitespace+diagnostic+suffix if diagnostic else None
        secondary_new=TOK.encode(secondary,add_special_tokens=False).ids if secondary else None
        secondary_preserved=(secondary_new[:before_n]==original[:before_n] and
                             (not after_n or secondary_new[-after_n:]==original[-after_n:])) if secondary_new else None
        secondary_n=len(secondary_new)-before_n-after_n if secondary_preserved else None
        original_metrics=content_metrics(source_text)
        edited_metrics=content_metrics(modified) if modified else None
        diagnostic_metrics=content_metrics(secondary) if secondary else None
        def lex(x):
            return {k:x[k] for k in ('R1','R2','R3')} if x else None
        data=dict(native_lexical=lex(original_metrics),edited_lexical=lex(edited_metrics),
                  first_sentence_lexical=lex(diagnostic_metrics),first_sentence_diagnostic=diagnostic,first_sentence_edited_full=secondary,
                  first_sentence_exact_grid=secondary_n==len(span),first_sentence_span_tokens=secondary_n,
                  first_sentence_outside_ids_preserved=secondary_preserved,image_id=c['image_id'],arm=raw['arm'],single_complete_sentence=single,
                  outside_ids_preserved=preserved,target_len=span_n,slot_len=len(span),
                  exact_grid=span_n==len(span),fits_budget=span_n is not None and span_n<=len(span),
                  editing_status='PENDING_VISUAL_AND_CONTINUITY_REVIEW' if single else 'FORMAT_NOT_COMPLIANT',
                  text=text,edited_full=modified,nfe=raw['nfe'],prefill_s=raw['prefill_s'],
                  decoder_s=raw['latency_s'],peak_reserved_mib=raw['peak_reserved_mib'])
        w.write(json.dumps(data,ensure_ascii=False)+'\n')
