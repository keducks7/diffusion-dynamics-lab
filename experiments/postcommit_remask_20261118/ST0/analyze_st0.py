"""Read saved native ST0 evidence. Scientific metrics exclude unresolved mappings."""
import bisect
from collections import Counter, defaultdict
import csv
import hashlib
from html import escape
import itertools
import json
import math
import os
from pathlib import Path
import re
from statistics import mean, median
import sys

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE/"E8"))
from analyze_length import lexical_metrics
from freeze_panel import TK

MASK,EOT=126336,126348
MISSING="MISSING"
CONFIGS=(128,256)
PROMPTS=("P1","P2")
EVIDENCE=HERE/"evidence_a800"
ROWS=EVIDENCE/"run"
RESUME=HERE/"evidence_22986_recovery"
HEADROOM=HERE/"evidence_headroom"
HEADROOM_22986=HERE/"evidence_22986_headroom"
GPU0_22986=HERE/"evidence_22986_gpu0"
REGEX_WORD=re.compile(r"[^\W_]+",re.UNICODE)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic(path,content):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(content)
    tmp.replace(path)


def csv_out(filename,records,empty_fields):
    fields=list(dict.fromkeys(k for row in records for k in row)) if records else empty_fields
    path=HERE/filename
    tmp=path.with_suffix(".tmp")
    with tmp.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        for row in records:
            w.writerow({k:json.dumps(v,ensure_ascii=False,allow_nan=False) if isinstance(v,(dict,list,tuple)) else v
                        for k,v in row.items()})
    tmp.replace(path)


def key(i,length,prompt):
    return f"{i:02}_L{length}_{prompt}"


def parse_rows(path):
    if not path.exists():
        return {}
    out={}
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            row=json.loads(line)
            assert row["path"] not in out
            out[row["path"]]=row
    return out


def replay(r):
    frames=r["trace"]
    assert r["gate"]=="PASS_NATIVE_COMMIT_CHAIN" and len(frames)==r["nfe"]<=r["S"]
    state=[MASK]*r["L"]
    writes={}; boundaries=[]; later=[]
    natural=[]
    for step,f in enumerate(frames,1):
        assert f["forward"]==step and f["before"]==state
        assert len(f["positions"])+len(f["outside_window_unchanged"])==r["L"]//r["S"]
        fresh=0
        for i,t in zip(f["positions"],f["proposed"],strict=True):
            assert state[i] in (t,MASK)
            if state[i]!=t:
                assert state[i]==MASK and i not in writes
                writes[i]=step
                fresh+=1
                if t==EOT:
                    boundaries.append([step,i])
            state[i]=t
        assert state==f["after"]
        later.extend([step,j] for j in f["eot_top1_positions"] if step>1 and j<r["L"]-1)
        natural.append(fresh)
    assert state==r["raw_ids"]
    cut=min((j for f,j in boundaries),default=r["L"])
    assert r["ids"]==state[:cut] and all(j in writes for j in range(cut))
    assert r["final_stop_position"]==(cut if cut<r["L"] else None)
    assert TK.decode(r["ids"],skip_special_tokens=True)==r["text"]
    first=frames[0]["first_forward_eot_probability_rank"]
    assert len(first)==r["L"]
    assert all(0<=p<=1 and isinstance(rank,int) and rank>=1 for p,rank in first)
    top=frames[0]["eot_top1_positions"]
    assert set(top)<={j for j,(p,rank) in enumerate(first) if rank==1}
    for j,s in zip(frames[0]["positions"],frames[0]["confidence"],strict=True):
        if j in top: assert abs(s-first[j][0])<1e-10
    return writes,boundaries,later,natural


def word_boundary(text,a,b):
    word=lambda c:bool(c and REGEX_WORD.fullmatch(c))
    return not ((a>0 and word(text[a-1]) and word(text[a])) or
                (b<len(text) and word(text[b-1]) and word(text[b])))


class Alignment:
    def __init__(self,r):
        self.ids=r["ids"]
        self.text=r["text"]
        enc=TK.encode(self.text,add_special_tokens=False)
        self.offsets=enc.offsets if enc.ids==self.ids and "\ufffd" not in self.text else None
        self.mode="full_roundtrip"
        if self.offsets is None:
            # A prefix-decode witness can locate local original IDs despite
            # independent retokenization elsewhere. The local span still has
            # to match the observed IDs exactly before timing it.
            prefixes=[TK.decode(self.ids[:i],skip_special_tokens=True) for i in range(len(self.ids)+1)]
            verified=(prefixes[-1]==self.text and "\ufffd" not in self.text and
                      all(self.text.startswith(s) for s in prefixes) and
                      all(len(a)<len(b) for a,b in zip(prefixes,prefixes[1:])))
            if verified:
                self.offsets=[(len(a),len(b)) for a,b in zip(prefixes,prefixes[1:])]
                self.mode="local_roundtrip_with_original_prefix_boundaries"
            else:
                self.mode="unresolved"

    def map(self,a,b):
        if self.offsets is None or not word_boundary(self.text,a,b): return ()
        p=tuple(i for i,(lo,hi) in enumerate(self.offsets) if hi>lo and lo<b and hi>a)
        if not p or p!=tuple(range(p[0],p[-1]+1)): return ()
        lo,hi=self.offsets[p[0]][0],self.offsets[p[-1]][1]
        if lo>a or hi<b or self.text[lo:a].strip() or self.text[b:hi].strip(): return ()
        exact=self.text[lo:hi]
        original=self.ids[p[0]:p[-1]+1]
        if TK.encode(exact,add_special_tokens=False).ids!=original:
            return ()
        return p


def annotate(r,annotation,inventory,writes):
    align=Alignment(r)
    txt=r["text"]
    result=[]
    facts={f["fact_id"] for f in inventory["facts"]}
    seen=set()
    for row in annotation.get("claims",[]):
        label=row["fact"]
        s=row["quote"]
        assert label in facts or label.startswith(("V:","U:","E:","M:","A:")),(label, r["image_id"])
        occurrences=list(re.finditer(re.escape(s),txt,flags=re.IGNORECASE))
        n=row.get("occurrence",1)
        assert 1<=n<=len(occurrences),(r["image_id"],r["L"],r["prompt_key"],s,txt)
        a,b=occurrences[n-1].span()
        if not word_boundary(txt,a,b) and label in facts:
            raise AssertionError((r["image_id"],label,txt[a:b],"unresolved word border"))
        assert (a,b,label) not in seen
        seen.add((a,b,label))
        p=align.map(a,b)
        known=bool(p and all(i in writes for i in p))
        kind={"V":"other_supported","U":"unverifiable","E":"contradicted","M":"transition_or_style","A":"unprocessable"}
        result.append(dict(fact=label,char_start=a,char_end=b,quote=txt[a:b],token_indices=p,
                  commit_forward=max(writes[i] for i in p) if known else MISSING,
                  matching=align.mode if known else MISSING,
                  factual_status="frozen_supported" if label in facts else kind[label[0]]))
    result.sort(key=lambda a:(a["char_start"],a["char_end"],a["fact"]))
    copies=defaultdict(list)
    for a in result:
        hist=copies[a["fact"]]
        a["narrative_occurrence"]=len(hist)+1
        a["narrative_repeat"]=(bool(hist) and a["fact"][0] not in ("M","A"))
        hist.append(a)
    return result,copies,align.mode


def threshold(copies,targets,percent,nframes,masks):
    count=math.ceil(len(targets)*percent)
    hits={k:[z["commit_forward"] for z in copies[k]] for k in targets if k in copies}
    if len(hits)<count:
        return dict(status="NOT_REACHED",needed=count,final_target_facts=len(hits))
    proven=[];possible=[]
    for f in hits.values():
        known=[a for a in f if a!=MISSING]
        if known: proven.append(min(known))
        possible.append(1 if MISSING in f else min(known))
    if len(proven)<count:
        return dict(status=MISSING,needed=count,final_target_facts=len(hits),timed_target_facts=len(proven))
    late=sorted(proven)[count-1]
    early=sorted(possible)[count-1]
    if early!=late:
        return dict(status=MISSING,needed=count,possible_lower_bound=early,
                    latest_verified_upper_bound=late,final_target_facts=len(hits),timed_target_facts=len(proven))
    masks_after,body_masks=masks[late]
    return dict(status="REACHED",needed=count,forward=late,remaining_forward=nframes-late,
                total_mask_after=masks_after,body_mask_after=body_masks,retained_at_end=True,
                final_target_facts=len(hits),timed_target_facts=len(proven))


def more_after(frames,copies,required):
    point=frames.get("forward")
    if point is None:
        return MISSING
    latter=Counter(
        distinct_correct_first_attested=0, needed_correct_first_attested=0,
        additional_correct_first_attested=0, observed_redundant_after=0,
        contradicted_mentions_after=0, unverifiable_mentions_after=0,
    )
    unresolved=0
    for label,group in copies.items():
        if label[0] in ("A","M"): continue
        known=sorted(a["commit_forward"] for a in group if a["commit_forward"]!=MISSING)
        lacks=len(group)-len(known)
        unresolved+=lacks
        if not known: continue
        if label.startswith(("F","V")) and known[0]>point and not lacks:
            latter["distinct_correct_first_attested"]+=1
            category="needed_correct_first_attested" if label in required else "additional_correct_first_attested"
            latter[category]+=1
        if label.startswith(("F","V")):
            latter["observed_redundant_after"]+=sum(t>point for t in known[1:])
        if label.startswith("E:"):
            latter["contradicted_mentions_after"]+=sum(t>point for t in known)
        if label.startswith("U:"):
            latter["unverifiable_mentions_after"]+=sum(t>point for t in known)
    return dict(latter,fact_or_assertion_occurrences_unmapped=unresolved)


def last_correct_fact(copies):
    supported = [group for label, group in copies.items() if label.startswith(("F", "V"))]
    if not supported:
        return dict(status="NOT_REACHED", distinct_correct_facts=0)
    lower, upper = [], []
    for group in supported:
        known = [event["commit_forward"] for event in group if event["commit_forward"] != MISSING]
        lower.append(1 if len(known) < len(group) else min(known))
        if known:
            upper.append(min(known))
    late = max(upper) if len(upper) == len(supported) else None
    early = max(lower)
    if late != early:
        return dict(status=MISSING, distinct_correct_facts=len(supported), possible_lower_bound=early,
                    latest_verified_upper_bound=late)
    return dict(status="REACHED", forward=late, distinct_correct_facts=len(supported))


def at_milestone(r, mark, copies, required):
    point = mark.get("forward")
    if point is None:
        return mark
    state = r["trace"][point - 1]["after"]
    mask_positions = [j for j, token in enumerate(state) if token == MASK]
    body_masks = [j for j in mask_positions if j < len(r["ids"])]
    prefix = body_masks[0] if body_masks else len(r["ids"])
    prefix_text = TK.decode(state[:prefix], skip_special_tokens=True)
    is_text_prefix = r["text"].startswith(prefix_text) and "\ufffd" not in prefix_text
    retained = [
        label for label in sorted(required)
        if any(event["token_indices"] and
               event["commit_forward"] != MISSING and event["commit_forward"] <= point and
               event["token_indices"][-1] < prefix and event["char_end"] <= len(prefix_text)
               for event in copies.get(label, ()))
    ] if is_text_prefix else MISSING
    unmapped = [
        label for label in sorted(required)
        if label not in retained and any(event["commit_forward"] == MISSING for event in copies.get(label, ()))
    ] if is_text_prefix else MISSING
    return dict(mark, remaining_forward=r["nfe"] - point, total_mask_after=len(mask_positions),
                body_mask_after=len(body_masks), mask_positions=mask_positions, body_mask_positions=body_masks,
                contiguous_body_prefix_tokens=prefix, decoded_prefix_valid=is_text_prefix,
                target_facts_in_verified_prefix=retained, target_facts_with_unresolved_prefix_mapping=unmapped)


def semantics(r,ann,entry,writes):
    claims,copies,alignment=annotate(r,ann,entry,writes)
    frozen={f["fact_id"]:set(f["required_by"]) for f in entry["facts"]}
    resources={p:{k for k,value in frozen.items() if p in value} for p in PROMPTS}
    observed={k for k in frozen if k in copies}
    extras={k for k in copies if k.startswith("V:")}
    required=resources[r["prompt_key"]]
    extended=resources["P2"]-resources["P1"]
    counts=Counter(a["factual_status"] for a in claims)
    assertion_copies={k:v for k,v in copies.items() if k[0] not in ("A","M")}
    assertion_count=sum(map(len,assertion_copies.values()))
    redundant=sum(len(seq)-1 for seq in assertion_copies.values())
    masks={f["forward"]:(f["after"].count(MASK),f["after"][:len(r["ids"])].count(MASK)) for f in r["trace"]}
    t80=at_milestone(r,threshold(copies,required,.8,r["nfe"],masks),copies,required)
    t100=at_milestone(r,threshold(copies,required,1.,r["nfe"],masks),copies,required)
    tlast=at_milestone(r,last_correct_fact(copies),copies,required)
    tseq=r["nfe"]
    gap100=tseq-t100["forward"] if t100["status"]=="REACHED" else t100["status"]
    post_last=tseq-tlast["forward"] if tlast["status"]=="REACHED" else tlast["status"]
    after={label:more_after(mark,copies,required)
           for label,mark in (("80",t80),("100",t100),("last",tlast))}
    metrics=dict(correct_frozen_facts=len(observed),correct_frozen_ids=sorted(observed),correct_task_facts=len(observed&required),
          task_required_facts=len(required),required_coverage=len(observed&required)/len(required),
          core_facts=len(observed&resources["P1"]),core_denominator=len(resources["P1"]),
          detail_only_facts=len(observed&extended),detail_only_denominator=len(extended),
          extra_correct_frozen_beyond_task=len(observed-required),other_supported_facts=len(extras),
          correct_frozen_facts_per100_tokens=100*len(observed)/len(r["ids"]) if r["ids"] else None,
          semantically_redundant_mentions=redundant,assessable_claim_mentions=assertion_count,
          semantic_redundancy_fraction=redundant/assertion_count if assertion_count else None,
          erroneous_mentions=counts["contradicted"],unverifiable_mentions=counts["unverifiable"],
          unprocessable_fragments=counts["unprocessable"],ordinary_transitions=counts["transition_or_style"],
          visual_fact_annotation_status="ASSISTANT_IMAGE_REVIEWED",time_80=t80,time_100=t100,
          time_last=tlast,t80=t80.get("forward",t80["status"]),t100=t100.get("forward",t100["status"]),
          tlast=tlast.get("forward",tlast["status"]),tseq=tseq,tseq_minus_t100=gap100,
          tseq_minus_t100_ratio=gap100/tseq if isinstance(gap100,int) else gap100,
          post_last_fact_observation_interval=post_last,
          after_80=after["80"],after_100=after["100"],after_last=after["last"],
          timed_supported_occurrences=sum(a["commit_forward"]!=MISSING and a["factual_status"] in ("frozen_supported","other_supported") for a in claims),
          supported_occurrences=counts["frozen_supported"]+counts["other_supported"],global_id_alignment=alignment,
          quality_note=ann["note"])
    rows=[]
    for f in r["trace"]:
        step=f["forward"]
        verified=sum(any(a["commit_forward"]!=MISSING and a["commit_forward"]<=step for a in copies.get(k,[])) for k in required)
        possible=verified+sum(k in copies and not any(
            a["commit_forward"]!=MISSING and a["commit_forward"]<=step for a in copies[k]) and
            any(a["commit_forward"]==MISSING for a in copies[k]) for k in required)
        rows.append(dict(record="coverage",forward=step,coverage_known=verified/len(required),
                  coverage_possible_upper=possible/len(required),total_mask_after=masks[step][0],
                  body_mask_after=masks[step][1],remaining_forward=r["nfe"]-step,
                  timing="offline_back_alignment"))
    for label,mark in (("80",t80),("100",t100),("last",tlast)):
        rows.append(dict(record="milestone",milestone=f"T{label}",**mark,after=after[label]))
    for a in claims: rows.append(dict(record="proposition",**a))
    return metrics,rows,claims


def inspect_paths(plan,panel):
    roots=(ROWS,RESUME/"run",HEADROOM/"run",HEADROOM_22986/"run",GPU0_22986/"run")
    complete=next((read(root/"complete.json") for root in reversed(roots)
                   if (root/"complete.json").exists()),None)
    annotations=parse_rows(HERE/"proposition_annotations.jsonl")
    expected={key(i,l,p) for i,l,p in itertools.product(range(8),CONFIGS,PROMPTS)}
    actual={}
    for root in roots:
        for path in root.glob("*.json"):
            if path.stem not in expected:
                continue
            if path.stem in actual:
                assert sha(actual[path.stem])==sha(path),path
            else:
                actual[path.stem]=path
    assert set(annotations)<=set(actual)
    eot=[]; result=[]; timeline=[]; raw={}; quality={}
    for i,L,p in itertools.product(range(8),CONFIGS,PROMPTS):
        k=key(i,L,p)
        item=panel[i]
        base=dict(path=k,image_id=item["image_id"],panel=i,length=L,steps=L//4,prompt=p)
        if k not in actual:
            result.append(dict(base,status="NOT_RUN_NO_SAVED_RESULT",visual_fact_annotation_status=MISSING))
            continue
        r=read(actual[k])
        assert (r["panel_index"],r["L"],r["B"],r["S"],r["prompt_key"],r["image_id"])==(i,L,L,L//4,p,item["image_id"])
        f1=r["trace"][0]
        assert r["geometry"]["image_sha256"]==item["image_sha256"]
        written,stops,later,natural=replay(r)
        first=f1["first_forward_eot_probability_rank"]
        maxi=max(range(L),key=lambda j:first[j][0])
        for j,(prob,rank) in enumerate(first):
            eot.append(dict(base,forward=1,position=j,eot_probability=prob,eot_rank=rank,
                            argmax_eot_probability=j==maxi,eot_top1=j in f1["eot_top1_positions"],
                            committed_eot_in_f1=[1,j] in stops,postfilter_probability=True))
        lex=lexical_metrics(r["ids"],r["text"])
        b=dict(base,status="MEASURED_NATIVE",effective_length=len(r["ids"]),actual_forward=r["nfe"],tseq=r["nfe"],
               t80=MISSING,t100=MISSING,tlast=MISSING,tseq_minus_t100=MISSING,tseq_minus_t100_ratio=MISSING,
               post_last_fact_observation_interval=MISSING,
               additional_diagnostic_forward=0,first_eot_probability_argmax=maxi,
               max_eot_probability=first[maxi][0],f1_terminal_eot_probability=first[-1][0],
               f1_max_internal_eot_probability=max(z[0] for z in first[:-1]),
               f1_top1_eot_positions=f1["eot_top1_positions"],first_eot_forward=stops[0][0] if stops else "",
               first_eot_position=min(j for t,j in stops if t==stops[0][0]) if stops else "",
               eot_commits=stops,post_f1_internal_eot_top1=later,final_eot_position=r["final_stop_position"],
               natural_commits_per_forward=natural,returned_mask_count=0,raw_window_masks=r["raw_ids"].count(MASK),
               r1=lex["content_r1"],r2=lex["content_r2"],formal_r3=lex["content_sentence_r3"],
               formal_r3_pairs=lex["sentence_pairs"],r1r2_coverage=lex["repeat_word_fraction_r1r2"],
               text=r["text"],full_input_tokens=r["geometry"]["g0"],
               visual_tokens=r["geometry"]["vision_end"]-r["geometry"]["vision_start"],
               prefill_seconds_shared_by_two_lengths=r["visual_prefill_seconds"],generation_wall_seconds=r["seconds"],
               peak_reserved_mib=r["peak_reserved_mib"],visual_fact_annotation_status=MISSING,
               compute_gpu_uuid=r["GPU"],
               host_in_evidence="22986" if actual[k].parent.parent in (RESUME,HEADROOM_22986,GPU0_22986) else "A800-80G",
               prefill_archive_exact_match=r["geometry"].get("archive_embedding_byte_equal","NOT_APPLICABLE"),
               trajectory_sha256=sha(actual[k]))
        if k in annotations:
            s,rows,claim=semantics(r,annotations[k],item,written)
            b.update(s)
            timeline.extend(dict(base,**t) for t in rows)
            quality[k]=claim
        raw[k]=r
        result.append(b)
    if complete:
        assert len(actual)==32 and complete["actual_language_forwards"]==sum(r["nfe"] for r in raw.values())
        assert complete["additional_diagnostic_forwards"]==0
    pairs=[]
    for i,l in itertools.product(range(8),CONFIGS):
        xy=[z for z in result if (z["panel"],z["length"])==(i,l)]
        one,two=xy
        assert len(xy)==2 and one["prompt"]=="P1" and two["prompt"]=="P2"
        data=dict(panel=i,image_id=one["image_id"],length=l,steps=l//4,
                  status="NOT_RUN_PAIR_MISSING" if any(z["status"]!="MEASURED_NATIVE" for z in xy) else "MEASURED")
        cols=("first_eot_probability_argmax","f1_terminal_eot_probability","f1_max_internal_eot_probability",
              "first_eot_position","first_eot_forward","final_eot_position","effective_length","actual_forward",
              "core_facts","detail_only_facts","correct_frozen_facts","correct_frozen_facts_per100_tokens",
              "semantic_redundancy_fraction","formal_r3_pairs","r1r2_coverage")
        for k in cols:
            a,b=one.get(k),two.get(k)
            data[k+"_p1"],data[k+"_p2"]=a if a is not None else MISSING,b if b is not None else MISSING
            data[k+"_p2_minus_p1"]=b-a if isinstance(a,(int,float)) and isinstance(b,(int,float)) else MISSING
        if data["status"]=="MEASURED":
            geometry_keys=("g0","vision_start","vision_end","processed_shapes","image_sha256")
            g1,g2=(raw[z["path"]]["geometry"] for z in xy)
            assert all(g1[k]==g2[k] for k in geometry_keys)
            assert len(g1["raw_input_ids"])==len(g2["raw_input_ids"])
            data["expanded_prompt_tokens_p2_minus_p1"]=g2["g0"]-g1["g0"]
            data["p1_host"], data["p2_host"] = (z["host_in_evidence"] for z in xy)
            data["same_host"] = data["p1_host"]==data["p2_host"]
            data["same_gpu"] = raw[one["path"]]["GPU"]==raw[two["path"]]["GPU"]
            data["pair_quality_status"] = ("REVIEWED" if all(z["path"] in quality for z in xy) else MISSING)
            f1,f2=(raw[z["path"]]["trace"][0]["first_forward_eot_probability_rank"] for z in xy)
            d=[abs(b[0]-a[0]) for a,b in zip(f1,f2,strict=True)]
            data["first_eot_profile_max_abs_delta"]=max(d)
            data["first_eot_profile_mean_abs_delta"]=mean(d)
            data["positions_with_different_eot_rank"]=sum(a[1]!=b[1] for a,b in zip(f1,f2,strict=True))
            data["p1_time_80"],data["p2_time_80"]=one.get("time_80",MISSING),two.get("time_80",MISSING)
            data["p1_time_100"],data["p2_time_100"]=one.get("time_100",MISSING),two.get("time_100",MISSING)
        pairs.append(data)
    return result,eot,timeline,pairs,quality,complete


def table(headers,rows):
    def f(x):
        return str(x).replace("|","\\|").replace("\n"," ") if x is not None else "—"
    return "\n".join(["| "+" | ".join(headers)+" |","| "+" | ".join("---" for _ in headers)+" |"]+
                    ["| "+" | ".join(f(z) for z in r)+" |" for r in rows])


def generate_html(panel,result,quality):
    h=['<!doctype html><html lang="zh"><meta charset="utf-8"><title>ST0 图文审阅</title>',
       '<style>body{font:16px/1.6 system-ui,sans-serif;max-width:1060px;margin:2rem auto;padding:0 1rem}img{max-width:480px;max-height:340px}section{border-top:1px solid #ccd8dc;padding:1rem}pre{white-space:pre-wrap;background:#f0f4f6;padding:.8rem}summary{cursor:pointer;font-weight:600}</style>',
       '<h1>ST0 图像与生成结果</h1><p>冻结事实来自真实图像。输出和证据只有在保存原生路径后填入。</p>']
    for i,p in enumerate(panel):
        src=BASE/"sources/images/images"/p["image"]
        assert sha(src)==p["image_sha256"]
        h.append(f'<section><h2>COCO {p["image_id"]}</h2><img src="{escape(os.path.relpath(src,HERE),quote=True)}" alt="COCO原图"><ol>')
        h.extend(f'<li>{escape(z["description"])} · {"/".join(z["required_by"])}</li>' for z in p["facts"])
        h.append('</ol>')
        for r in result:
            if r["panel"]!=i: continue
            h.append(f'<details><summary>L{r["length"]} {r["prompt"]} · {r["status"]}</summary>')
            if r.get("text") is not None: h.append(f'<pre>{escape(r["text"])}</pre>')
            if r.get("quality_note"): h.append(f'<p>{escape(r["quality_note"])}</p>')
            h.extend(f'<p>{escape(a["fact"])} · {escape(a["quote"])} · 写入完成 {a["commit_forward"]}</p>' for a in quality.get(r["path"],[]))
            h.append('</details>')
        h.append('</section>')
    atomic(HERE/"st0_quality_review.html","\n".join(h+["</html>"]))


def main():
    plan=read(HERE/"plan.json")
    assert sha(HERE/"plan.json")==read(HERE/"seal.json")["plan_sha256"]
    inv=HERE/"st0_prompt_and_fact_inventory.jsonl"
    assert sha(inv)==plan["inventory_sha256"]
    panel=[json.loads(x) for x in inv.read_text().splitlines()]
    assert len(panel)==8
    result,eot,timeline,pairs,quality,complete=inspect_paths(plan,panel)
    csv_out("st0_generation_results.csv",result,["path","status"])
    csv_out("st0_eot_distribution.csv",eot,["path","image_id","length","prompt","forward","position","eot_probability","eot_rank","eot_top1","committed_eot_in_f1"])
    csv_out("st0_fact_completion_timeline.csv",timeline,["path","image_id","length","prompt","record","forward","coverage_known","coverage_possible_upper","status"])
    csv_out("st0_paired_semantic_demand.csv",pairs,["status"])
    generate_html(panel,result,quality)
    from report_st0 import report
    report(plan,panel,result,eot,timeline,pairs,quality,complete)


if __name__=="__main__":
    main()
