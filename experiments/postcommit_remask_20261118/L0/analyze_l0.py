"""Analyze fixed archived E8 outputs and text-only edit controls. No model imports."""
from collections import Counter, defaultdict
from csv import DictReader, DictWriter
from html import escape
from itertools import combinations
from pathlib import Path
from statistics import mean, median
import hashlib
import json
import re
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = BASE.parents[1]
sys.path.insert(0, str(BASE / "E8"))
from analyze_length import lexical_metrics, terminal_words
from freeze_panel import e1, TK

EOT = 126348
EOSTEXT = 126081
MASK = 126336
PHRASE = re.compile(r"[^.!?]+[.!?]*|[.!?]+")
SPECS = [(64,16),(128,32),(256,64),(64,32),(256,32)]
MISSING = "MISSING"
FACT_HASH = "3c97c57c7cd349192cc215a32a95564e576f4e608ea03adb0ff686cea1127db0"
CASE_HASH = "6031ffb50a81b5f1b4f11d265c8484e6179cbbd185d27e1c628308150d5a9934"
CLAIM_SPANS = {
    (1,128,32): [(1,"F03","pointed roof"),(2,"F05","a clock face that is illuminated"),
                 (3,"F04","clock face is circular"),(4,"F02","tower is made of stone")],
    (3,256,64): [(4,"F05","curved tracks"),(6,"F08","a hill stretches out")],
    (12,256,64): [(13,"F07","toilet brush is positioned to the right of the toilet")],
    (16,256,64): [(2,"F06","white tank top"),(2,"F07","green shorts"),(3,"F09","black flip-flops")],
    (19,256,64): [(4,"F04","She is wearing sunglasses"),(15,"F11","standing on a concrete surface")],
    (20,256,64): [(3,"F02","traffic light is mounted on a gray pole and is currently red"),
                  (5,"F04","自転車停泊場所"),(7,"F05","blue car")],
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def lines(path):
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def read_csv(path):
    with path.open(newline="") as f:
        return list(DictReader(f))


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def write_csv(name, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (HERE/name).open("w",newline="") as f:
        writer = DictWriter(f, fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: compact(v) if isinstance(v,(dict,list,tuple)) else v for k,v in row.items()})


def row_label(item):
    return f"L{item['L']}_S{item['S']}"


def sentences(text):
    return [(m.start(),m.end(),m.group()) for m in PHRASE.finditer(text) if m.group().strip()]


def load_annotations():
    lookup = {}
    for line in (HERE/"proposition_annotations.tsv").read_text().splitlines():
        label, *entries = line.split()
        assert label not in lookup
        parsed = {}
        for entry in entries:
            positions, codes = entry.split(":")
            for pos in positions.split(","):
                j = int(pos)
                assert j not in parsed
                parsed[j] = codes.split(",")
        lookup[label] = parsed
    return lookup


def prepare_text(text, annotation, fact_count):
    spans = sentences(text)
    assert set(annotation) == set(range(1,len(spans)+1)), (len(spans),sorted(annotation),text[:100])
    content = []
    for i,(a,b,s) in enumerate(spans,1):
        tagged = []
        for symbol in annotation[i]:
            if symbol.isdigit():
                assert 0 < int(symbol) <= fact_count
                tagged.append(f"F{int(symbol):02}")
            else:
                assert symbol.startswith(("V","U","E")) or symbol in ("A?","M")
                tagged.append(symbol)
        assert len(tagged) == len(set(tagged))
        content.append(dict(sentence=i, char_start=a, char_end=b, text=s, codes=tagged))
    return content


def stats(items):
    counts = Counter(k for row in items for k in row["codes"] if k[:1] in ("F","V","U","E"))
    fact = sorted(k for k in counts if k.startswith("F"))
    extra = sorted(k for k in counts if k.startswith("V"))
    confirmed = sum(v for k,v in counts.items() if k.startswith(("F","V")))
    red = sum(v-1 for v in counts.values())
    red_verified = sum(v-1 for k,v in counts.items() if k.startswith(("F","V")))
    return dict(supported_frozen_facts=len(fact), supported_frozen_ids=fact, other_supported_labels=extra,
                claim_mentions=sum(counts.values()), confirmed_claim_mentions=confirmed,
                repeat_claim_mentions=red, repeated_confirmed_mentions=red_verified,
                semantic_redundancy_fraction=red/sum(counts.values()) if counts else None,
                confirmed_redundancy_fraction=red_verified/confirmed if confirmed else None,
                unsupported_mentions=sum(v for k,v in counts.items() if k.startswith("U")),
                erroneous_mentions=sum(v for k,v in counts.items() if k.startswith("E")),
                unique_unverifiable_labels=sorted(k[1:] for k in counts if k.startswith("U")),
                unique_contradiction_labels=sorted(k[1:] for k in counts if k.startswith("E")),
                nonclaim_or_transition_blocks=sum("M" in z["codes"] for z in items),
                undecidable_or_broken_blocks=sum("A?" in z["codes"] for z in items))


def metrics(ids,text):
    q=lexical_metrics(ids,text)
    return dict(word_r1_present=q["content_r1"],word_r2_present=q["content_r2"],
                word_r1r2_coverage=q["repeat_word_fraction_r1r2"],formal_r3_present=q["content_sentence_r3"],
                formal_r3_pairs=q["sentence_pairs"],r3_evaluable=q["eval_sentence_r3"],
                wider_lexical_r3=q["lexical_r3"])


def first_writes(path):
    frames=path["trace"]
    prior=[MASK]*path["L"]
    new={}
    for f,step in zip(frames,range(1,len(frames)+1),strict=True):
        assert f["forward"]==step and f["before"]==prior
        after=prior.copy()
        for j,value in zip(f["positions"],f["proposed"],strict=True):
            assert after[j] in (MASK,value)
            if after[j]==MASK and value!=MASK:
                new[j]=step
            after[j]=value
        assert after==f["after"]
        prior=after
    assert prior==path["raw_ids"]
    return new


def eos_observations(path, writes):
    result=[]
    init=path["trace"][0]
    commits={j:writes[j] for j,t in enumerate(path["raw_ids"]) if t==EOT}
    first=[j for j,t in zip(init["positions"],init["proposed"],strict=True) if t==EOT]
    assert first==[path["L"]-1]
    assert path["ids"]==path["raw_ids"][:min(commits)]
    assert path["nfe"]==len(path["trace"])
    stop=None
    for f in path["trace"]:
        before=f["before"]; after=f["after"]; step=f["forward"]
        fresh=[j for j,t in zip(f["positions"],f["proposed"],strict=True) if before[j]==MASK and t==EOT]
        seen=f.get("eos_stats",None)
        if seen is not None:
            assert {i for i,p,r in seen}=={i for i,t in enumerate(before) if t==MASK}
            observed={i:[p,r] for i,p,r in seen}
            top=f["predicted_eos_top1"]
            assert set(top)=={i for i,p,rank in seen if rank==1} or set(top)<={i for i,p,rank in seen if rank==1}
        else:
            observed={}
            scores=dict(zip(f["positions"],f["confidence"],strict=True))
            for j in fresh:
                observed[j]=[scores[j],1]
            top=MISSING
        outside=f.get("outside_generation_noop_indices",MISSING)
        tail_writes=[j for j in f["positions"] if stop is not None and j>=stop and before[j]!=after[j]]
        update=min([j for j,t in enumerate(after) if t==EOT], default=None)
        row=dict(case=path["case"],panel_index=path["panel_index"],condition=row_label(path), L=path["L"],
                 S=path["S"],actual_nfe=path["nfe"],forward=step,
                 eot_id=EOT,eos_endoftext_id=EOSTEXT,raw_eos_logits=MISSING,raw_eot_logits=MISSING,
                 eos_endoftext_postfilter_probability_rule=0,
                 observed_rank_probability_scope="all MASK postfilter" if seen is not None else "newly committed EOT only",
                 eot_probs_and_ranks_by_mask_position=observed,unobserved_mask_positions=sum(t==MASK for t in before)-len(observed),
                 first_forward_terminal_eot_prob=(list(observed.get(path["L"]-1,[MISSING]))[0] if step==1 else ""),
                 first_forward_top1_n=(len(top) if step==1 and top!=MISSING else MISSING if step==1 else ""),
                 eot_top1_positions=top,new_eot_positions=fresh,
                 new_eot_confidence={j:observed[j][0] for j in fresh},
                 eot_stop_before=stop,eot_stop_after=update,mask_total_after=after.count(MASK),
                 mask_before_stop_after=sum(t==MASK for t in after[:update]) if update is not None else "",
                 mask_at_or_after_stop_after=sum(t==MASK for t in after[update:]) if update is not None else "",
                 real_state_changes_at_or_after_preexisting_stop=tail_writes,
                 tracked_outside_generation_noops=outside,
                 in_window_non_mutating_selected_positions=[j for j in f["positions"] if before[j]==after[j]],
                 effective_length=path["effective_length"],final_raw_mask_n=path["mask_in_raw_window"])
        stop=update
        result.append(row)
    return result


def fact_timing(path, items, writes):
    enc=TK.encode(path["text"],add_special_tokens=False)
    exact=enc.ids==path["ids"] and "\ufffd" not in path["text"]
    occurrences=[]
    first={}
    for item in items:
        item["claim_occurrences"]=[]
        normalized=tuple(w.casefold() for w in re.findall(e1.WORD,item["text"]))
        for code in item["codes"]:
            if code in ("A?","M"):
                item["claim_occurrences"].append(dict(label=code,status="nonclaim_or_transition" if code=="M" else "unresolved_fragment"))
                continue
            prior=first.get(code)
            item["claim_occurrences"].append(dict(label=code,
                factual_status={"F":"frozen_supported","V":"other_supported","U":"unverifiable","E":"contradicted"}[code[0]],
                occurrence="first_mention" if prior is None else "same_normalized_sentence" if prior[1]==normalized else "same_claim_different_sentence",
                first_narrative_sentence=item["sentence"] if prior is None else prior[0]))
            first.setdefault(code,(item["sentence"],normalized))
    for item in items:
        begin,end=item["char_start"],item["char_end"]
        tokens=[i for i,(a,b) in enumerate(enc.offsets) if b>a and a<end and b>begin] if exact else []
        if tokens and all(i in writes for i in tokens):
            cross=any((a<begin and path["text"][a:begin].strip()) or (b>end and path["text"][end:b].strip())
                      for i in tokens for a,b in [enc.offsets[i]])
            event=dict(token_indices=tokens, first_support_sentence_token_commit=min(writes[i] for i in tokens),
                       supporting_sentence_complete_by_forward=max(writes[i] for i in tokens),
                       mapping="upper_bound_sentence_plus_shared_boundary" if cross else "upper_bound_full_supporting_sentence")
        else:
            event=dict(mapping="MISSING_ID_ROUNDTRIP_OR_BOUNDARY",
                       supporting_sentence_complete_by_forward=MISSING)
        occurrences.append(dict(item,**event))
    return occurrences


def exact_claim_times(path, items, writes):
    key=(path["panel_index"],path["L"],path["S"])
    targets=CLAIM_SPANS.get(key,[])
    results=[]
    text=path["text"]
    encoded=TK.encode(text,add_special_tokens=False)
    for j, code, phrase in targets:
        item=items[j-1]
        assert code in item["codes"] and item["text"].casefold().count(phrase.casefold())==1
        a=item["char_start"]+item["text"].casefold().index(phrase.casefold())
        b=a+len(phrase)
        offsets=encoded.offsets
        positions=[i for i,(start,end) in enumerate(offsets) if end>start and start<b and end>a]
        valid=(encoded.ids==path["ids"] and "\ufffd" not in text and positions and
               all(i in writes and not text[offsets[i][0]:a].strip() and
                   not text[b:offsets[i][1]].strip() for i in positions))
        rec=dict(code=code,phrase=text[a:b],chars=[a,b],narrative_sentence=j,
                 status="EXACT_ATTESTED_PHRASE" if valid else "MISSING_STRICT_ID_OR_TOKEN_BOUNDARY",
                 evidence_token_complete_forward=max(writes[i] for i in positions) if valid else MISSING,
                 supporting_sentence_upper_bound=item["supporting_sentence_complete_by_forward"])
        if valid: rec["evidence_tokens"]=positions
        results.append(rec)
    return results


def find_whole_duplicates(text, items):
    closed, _ = terminal_words(text)
    signatures={}
    for sig,start,end in closed:
        owners=[z["sentence"] for z in items if z["char_start"]<=start and z["char_end"]>=end]
        if len(owners)==1:
            signatures[owners[0]]=sig
    kept={}
    removed=set()
    for item in items:
        j=item["sentence"]
        sig=signatures.get(j)
        if sig is None: continue
        if sig in kept:
            old=item["codes"]
            retains=kept[sig]["codes"]
            if sorted(old)==sorted(retains):
                removed.add(j)
        else:
            kept[sig]=item
    return removed, signatures


def edited(text,items,remove):
    # Retain original word/punctuation bytes. Only repair blank margins at cuts.
    deleted=[x for x in items if x["sentence"] in remove]
    kept=[x for x in items if x["sentence"] not in remove]
    fragments=[]
    previous=0
    for z in deleted:
        fragments.append(text[previous:z["char_start"]])
        previous=z["char_end"]
    fragments.append(text[previous:])
    return "".join(fragments).strip(), kept


def edits_for(case, path, items, c1):
    full=path["text"]
    removed,sigs=find_whole_duplicates(full,items)
    # Frozen safety annotation for the duplicate library: no subsequent unique
    # dependent pronoun in these cases needs the removed occurrence itself.
    assert removed
    c2,keep2=edited(full,items,removed)
    sig_before=stats(items)
    sig_after=stats(keep2)
    assert sig_before["supported_frozen_ids"]==sig_after["supported_frozen_ids"]
    assert sig_before["other_supported_labels"]==sig_after["other_supported_labels"]
    assert sig_before["unique_contradiction_labels"]==sig_after["unique_contradiction_labels"]
    assert sig_before["unique_unverifiable_labels"]==sig_after["unique_unverifiable_labels"]
    length=lambda s: len(TK.encode(s,add_special_tokens=False).ids)
    n2=length(c2)
    c3c=[]
    for i,x in enumerate(items,1):
        if x["sentence"] not in sigs: continue
        seq=full[:x["char_end"]].strip()
        n=length(seq)
        c3c.append((abs(n-n2),n>n2,x["char_end"],seq,items[:i]))
    _,_,end,c3,keep3=min(c3c) if c3c else (0,False,0,"",[])
    # Ordinary deletion candidates carry at least one supported fact that occurs
    # only once in C0. Repeated sentences and anaphoric fragment-only rows are excluded.
    all_mentions=Counter(k for row in items for k in row["codes"] if k.startswith(("F","V")))
    duplicate_keys={sigs[i] for i in removed}
    eligible=[x["sentence"] for x in items if x["sentence"] in sigs and sigs[x["sentence"]] not in duplicate_keys
              and any(all_mentions[k]==1 for k in x["codes"] if k.startswith(("F","V")))]
    c4_pool=[]
    for k in range(1,len(eligible)+1):
        for option in combinations(eligible,k):
            text,keep=edited(full,items,set(option))
            if text:
                c4_pool.append((abs(length(text)-n2),abs(k-len(removed)),option,text,keep))
    if c4_pool:
        _,_,option,c4,keep4=min(c4_pool,key=lambda a:a[:3])
    else:
        option,c4,keep4=(),None,[]
    available=dict(C0=(full,items,[],path["ids"]),C2=(c2,keep2,sorted(removed),None),
                   C3=(c3,keep3,[z["sentence"] for z in items if z["char_start"]>=end],None),
                   C4=(c4,keep4,list(option),None))
    if c1 is not None:
        available["C1"]=(c1["text"],c1["claims"],[],c1["final_ids"])
    else:
        available["C1"]=(None,[],[],None)
    gold=set(sig_before["supported_frozen_ids"])
    out=[]
    for arm in ("C0","C1","C2","C3","C4"):
        new,claims,deleted,ids=available[arm]
        label={"C0":"archived original","C1":"historical exact E10-D",
               "C2":"later duplicate closed sentences without distinct claim",
               "C3":"nearest length full sentence boundary",
               "C4":"remove independent ordinary facts near same token amount"}[arm]
        row=dict(case=case,panel_index=path["panel_index"],image_id=path["image_id"],arm=arm,
                 status=("NOT_AVAILABLE" if arm=="C1" else "NOT_FEASIBLE") if not new else "MEASURED_TEXT",
                 source_config=row_label(path),original_text=full,version_text=new,
                 comparison_token_count_scope="offline re-encoded text for all arms",deletion_rule=label)
        if not new:
            out.append(row)
            continue
        n=length(new)
        reason={"C2":"same closed normalized sentence and same claim labels appeared earlier",
                "C3":"outside chosen continuous prefix","C4":"independent ordinary content chosen without considering quality result"}
        intervals=[dict(sentence=z["sentence"],chars=[z["char_start"],z["char_end"]],text=z["text"],reason=reason[arm])
                   for z in items if z["sentence"] in deleted]
        q=stats(claims)
        measured_ids=ids if ids is not None else TK.encode(new,add_special_tokens=False).ids
        actual=path["effective_length"] if arm=="C0" else len(ids) if arm=="C1" else ""
        row.update(q,**metrics(measured_ids,new),edit_char_intervals=intervals,
                   effective_tokens_original_id_stream=actual,effective_tokens_reencoded=n,
                   removed_tokens_from_c0_text=length(full)-n,target_c2_token_len=n2,
                   length_difference_from_c2=n-n2,within_8_tokens_of_c2=abs(n-n2)<=8,
                   frozen_facts_retained=sorted(gold.intersection(q["supported_frozen_ids"])),
                   frozen_facts_lost=sorted(gold.difference(q["supported_frozen_ids"])),
                   extra_supported_lost=sorted(set(sig_before["other_supported_labels"])-set(q["other_supported_labels"])),
                   run_cost_new_forward=0)
        out.append(row)
    return out


def main():
    invpath=HERE/"l0_visual_fact_inventory.jsonl"
    cpath=HERE/"oracle_case_freeze.json"
    assert sha(invpath)==FACT_HASH and sha(cpath)==CASE_HASH
    inv={r["panel_index"]:r for r in lines(invpath)}
    gen=lines(BASE/"E8/e8_length_generation.jsonl")
    legacy={(r["case"],r["config"]):r for r in read_csv(BASE/"E8/e8_visual_fact_coverage.csv")}
    histories={r["case"]:r for r in read(BASE/"E10/plan.json")["D"]}
    annotations=load_annotations()
    B=[]; E=[]; cases={}
    for path in gen:
        i, l, s=path["panel_index"],path["L"],path["S"]
        information=inv[i]; key=f"{i:02}/{l}/{s}"; cfg=row_label(path)
        assert path["image_id"]==information["image_id"]
        assert path["text"]==TK.decode(path["ids"],skip_special_tokens=True)
        assert path["effective_length"]==len(path["ids"])
        assert MASK not in path["ids"]
        claims=prepare_text(path["text"],annotations[key],len(information["frozen_reference"]))
        q=stats(claims)
        old=legacy[(path["case"],cfg)]
        q.update(case=path["case"],panel_index=i,image_id=path["image_id"],condition=cfg,L=l,B=path["B"],S=s,
                 nominal_commit_per_forward=l//s,actual_nfe=path["nfe"],effective_length=path["effective_length"],
                 frozen_fact_denominator=len(information["frozen_reference"]),
                 original_five_anchor_record=old,
                 frozen_coverage=q["supported_frozen_facts"]/len(information["frozen_reference"]),
                 frozen_correct_facts_per100_effective_tokens=100*q["supported_frozen_facts"]/path["effective_length"])
        writes=first_writes(path)
        timed=fact_timing(path,claims,writes)
        q["fact_support_sentences_timed"]=sum(x["mapping"]!= "MISSING_ID_ROUNDTRIP_OR_BOUNDARY" and
                                               any(c.startswith("F") for c in x["codes"]) for x in timed)
        q["fact_support_sentences_total"]=sum(any(c.startswith("F") for c in x["codes"]) for x in timed)
        q["proposition_evidence"]=timed
        q["exact_evidence_phrase_completion"]=exact_claim_times(path,timed,writes)
        q.update(metrics(path["ids"],path["text"]))
        B.append(q)
        E.extend(eos_observations(path,writes))
        cases[(i,l,s)]=(q,path,claims)
    assert len(cases)==120 and len(gen)==120
    pairs=[]
    comps=[("fixed_nominal_four", (64,16),(128,32)),
           ("fixed_nominal_four", (128,32),(256,64)),
           ("fixed_nominal_four", (64,16),(256,64)),
           ("fixed_nominal_32_forwards",(64,32),(128,32)),
           ("fixed_nominal_32_forwards",(128,32),(256,32)),
           ("fixed_nominal_32_forwards",(64,32),(256,32)),
           ("same_capacity_64",(64,16),(64,32)),
           ("same_capacity_256",(256,32),(256,64))]
    for panel in range(24):
        for design,a,b in comps:
            z0=cases[(panel,*a)][0]; z1=cases[(panel,*b)][0]
            a0=set(z0["supported_frozen_ids"]); a1=set(z1["supported_frozen_ids"])
            d=dict(case=z0["case"],image_id=z0["image_id"],panel_index=panel,design=design,
                   A=z0["condition"],B=z1["condition"],added_frozen_facts=sorted(a1-a0),
                   lost_frozen_facts=sorted(a0-a1),retained_frozen_facts=sorted(a1&a0),
                   nominal_quota_a=z0["nominal_commit_per_forward"],nominal_quota_b=z1["nominal_commit_per_forward"],
                   actual_nfe_matched=z0["actual_nfe"]==z1["actual_nfe"])
            for k in ("supported_frozen_facts","semantic_redundancy_fraction","frozen_coverage",
                      "frozen_correct_facts_per100_effective_tokens","effective_length","actual_nfe",
                      "unsupported_mentions","erroneous_mentions","word_r1r2_coverage","formal_r3_pairs"):
                d[k+"_a"],d[k+"_b"]=z0[k],z1[k]
                d[k+"_delta"]=z1[k]-z0[k] if z1[k] is not None and z0[k] is not None else MISSING
            pairs.append(d)
    C=[]
    for x in read(cpath)["cases"]:
        i=x["panel_index"];q,path,claims=cases[(i,256,64)]
        c1=None
        if x["case"] in histories:
            h=histories[x["case"]]
            doc=read(BASE/"E10/evidence/run"/(x["case"]+"_D.json"))
            act=next(z for z in doc["arms"] if z["name"]=="full_span")
            native_frames=path["trace"][h["forward"]:]
            matched=(len(native_frames)==len(h["advance"]) and all(
                f["before"]==g["before"] and f["positions"]==g["positions"] and f["proposed"]==g["proposed"] and f["after"]==g["after"]
                for f,g in zip(native_frames,h["advance"],strict=True)))
            assert (h["original_ids"]==path["raw_ids"] and h["original_text"]==path["text"] and
                    h["image_sha256"]==inv[i]["image_sha256"] and h["prompt"]=="Please describe the image in detail." and
                    matched and act["status"]=="MEASURED"), (x,matched)
            ids=act["final_ids"]
            assert len(ids)==256 and ids[-1]==EOT and MASK not in ids and act["logical_nfe"]==64
            text=TK.decode(ids[:-1],skip_special_tokens=True)
            c1=dict(text=text,claims=prepare_text(text,annotations[f"{i:02}/C1"],len(inv[i]["frozen_reference"])),
                    final_ids=ids[:-1])
        C.extend(edits_for(x["case"],path,claims,c1))
    write_csv("l0_eos_timeline.csv",E)
    write_csv("l0_semantic_capacity.csv",B)
    write_csv("l0_paired_length_comparison.csv",pairs)
    write_csv("l0_oracle_deletion_results.csv",C)
    (HERE/"analysis.json").write_text(compact(dict(semantics=B,eos=[z for z in E if z["forward"]==1 or z["new_eot_positions"]],
                                                  controls=C,paired=pairs)))
    print(len(E),len(B),len(pairs),len(C))


if __name__=="__main__":
    main()
