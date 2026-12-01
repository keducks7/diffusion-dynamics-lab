"""Evaluate prospective PR0 signals on frozen images and offline native events."""
from collections import Counter, defaultdict
from contextlib import ExitStack
import csv
import gzip
from hashlib import sha256
from itertools import combinations, groupby
import json
import math
import os
from pathlib import Path
import re
from statistics import mean, median
import sys


HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path[:0]=[str(BASE/"E8"),str(BASE),str(BASE/"e3")]
import e1
from tokenizers import Tokenizer
from audit_trajectory import committed_runs
from content_spans import lexical_spans

MASK, EOT = 126336, 126348
TOKENIZER=Path(os.environ.get("PR0_TOKENIZER_PATH",str(e1.TOKENIZER)))
TK=Tokenizer.from_file(str(TOKENIZER))
SPECIAL={MASK,EOT,126080,126081,126346,126347} | {i for i,z in TK.get_added_tokens_decoder().items() if z.special}
KINDS=("R1","R2","R3")
SCORES=("lexical","confidence","prediction_entropy","entropy_change","confidence_fluctuation","temporal_js",
        "visual_mass","visual_entropy","visual_similarity","hidden_similarity","prediction_similarity")
GROUPS={
    "pr0_visual_attention_metrics.csv": ["path","image_id","split","L","S","forward","pos","layer","head_mass","valid_heads",
        "per_head_conditional_entropy","per_head_conditional_top8_mass","visual_mass","visual_entropy","top8_mass"],
    "pr0_prediction_entropy.csv":["path","image_id","split","L","S","forward","pos","prediction","top_ids","top_probs",
        "entropy","margin_logit","margin_probability","delta_entropy","delta_conf","top1_changed","temporal_js",
        "mask_fraction","planned","commit_forward","before","native_top1","active_before_eot","native_commit_confidence"],
    "pr0_hidden_similarity.csv":["path","image_id","split","L","S","forward","pos","peer","distance","layer","hidden_cosine",
        "visual_head_average_cosine","n_stable_heads","distribution_js","mask_state"],
    "pr0_repetition_formation_timeline.csv":["path","image_id","split","L","S","kind","words","first","second",
        "first_native_full_commit","first_native_word_boundary_visible","committed_positions_f1","mask_at_f1","localizable","final_label_status"],
    "pr0_matched_controls.csv":["path","image_id","split","L","S","kind","forward","lead","mask_fraction","mask_interval",
        "query","normal","position_distance","word_class","normal_word_class","token_width","normal_token_width",
        "confidence_gap","same_native_planned_status","feature","repeat_value","control_value","delta","status"],
    "pr0_matched_effects.csv":["kind","time_axis","time_bin","feature","paths","images","rows","image_mean_delta","image_median_delta","positive_images","negative_images"],
    "pr0_early_detection_results.csv":["kind","signal","status","dev_images","test_images","test_paths","positive_images",
        "test_rows","balanced_test_positive_rate","direction","threshold","threshold_f1_dev","AUROC","AUPRC","precision","recall",
        "false_trigger_rate","true_positive_rows","false_positive_rows","false_negative_rows","true_negative_rows",
        "test_common_support_rows","AUROC_score_common","AUROC_confidence_common","AUROC_lexical_common",
        "AUPRC_score_common","AUPRC_confidence_common","AUPRC_lexical_common","common_support_by_image"],
    "pr0_lead_time_analysis.csv":["path","image_id","split","L","S","kind","signal","record","forward","onset","lead","first","second",
        "trigger_already_full","first_alert_screen_positive","risk_tokens_committed","K","true_early_opportunity","quota_available","existing_same_kind_elsewhere","view","first_hit","status"],
    "pr0_cost_report.csv":["path","image_id","split","L","S","native_forward","diagnostic_forward","reserved_mib","wall_seconds",
        "observe_host_seconds","vision_prefill_seconds_once_per_image","hidden_raw_bytes","status"]
}


def read(path):
    return json.loads(path.read_bytes())


def write(path, result):
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(result,allow_nan=False,ensure_ascii=False,indent=2)+"\n")
    temp.replace(path)


def average(xs):
    seq=[x for x in xs if x is not None]
    return mean(seq) if seq else None


def high(xs):
    seq=[x for x in xs if x is not None]
    return max(seq) if seq else None


def signature(e):
    return e["kind"],tuple(e["words"]),tuple(e["first"]),tuple(e["second"])


def detect(ids):
    """Exact run-level word mapping. Soft incomplete runs remain unobserved."""
    found, sentence_groups, term_data = {}, defaultdict(list), {}
    bad=0
    for lo,hi,terminal_ok in committed_runs(ids,SPECIAL):
        members=ids[lo:hi]
        text=TK.decode(members,skip_special_tokens=False)
        enc=TK.encode(text,add_special_tokens=False)
        if enc.ids!=members or "\ufffd" in text:
            bad+=1
            continue
        if not text.strip():
            continue
        def coords(span):
            start,end=span
            return [lo+j for j,(a,b) in enumerate(enc.offsets) if b>a and b>start and a<end]
        def legal(span):
            a,b=span
            return (a>0 or lo==0) and (b<len(text) or terminal_ok)
        def add(kind, words, first, later, units):
            if first and later and first[-1]<later[0]:
                e=dict(kind=kind,words=words,first=first,second=later,units=units)
                found[signature(e)]=e
        for term in re.finditer(e1.WORD,text):
            if legal(term.span()):
                terms=coords(term.span())
                word=term.group().casefold()
                cls="function" if word in e1.FUNCTION else e1.HINT.get(word,"number" if word.isdigit() else "other_word")
                for q in terms:
                    term_data[q]=(cls,len(terms))
        for e in lexical_spans(text):
            if e["kind"] not in ("R1","R2") or not all(map(legal,e["char_spans"])):
                continue
            add(e["kind"],e["words"],coords(e["first_chars"]),coords(e["later_chars"]),list(map(coords,e["char_spans"])))
        for m in e1.SENTENCE.finditer(text):
            if m.start()==0 and lo!=0:
                continue
            end=e1.TERMINAL.match(text,m.end())
            if end is None or (end.group().startswith("...") and set(end.group())=={"."}):
                continue
            terms=list(re.finditer(e1.WORD,m.group()))
            if len(terms)<4:
                continue
            words=tuple(term.group().casefold() for term in terms)
            full=coords((m.start()+terms[0].start(),end.end()))
            units=[coords((m.start()+term.start(),m.start()+term.end())) for term in terms]
            if full:
                sentence_groups[words].append((full,units))
    for words,entries in sentence_groups.items():
        for (first,a),(second,b) in combinations(entries,2):
            if first[-1]<second[0]:
                e=dict(kind="R3",words=words,first=first,second=second,units=a+b)
                found[signature(e)]=e
    return found,bad,term_data


def named_base(path,r):
    return dict(path=path,image_id=r["image_id"],split=r["split"],L=r["L"],S=r["S"])


def put(out,name,base,**kwargs):
    record=base|kwargs
    out[name].writerow({k:json.dumps(v,ensure_ascii=False,allow_nan=False,separators=(",",":"))
                        if isinstance(v,(list,dict,tuple)) else "MISSING" if v is None else v for k,v in record.items()})


def opportunities(frame, before_events, planned_events, predicted_events, before_words):
    """Create candidates without final IDs or labels. K uses already visible whole words."""
    old=frame["before"]
    planned={p for p,t in zip(frame["positions"],frame["proposed"],strict=True) if old[p]==MASK and t not in SPECIAL}
    result={}
    for source, events in (("D1",predicted_events),("D2",planned_events)):
        for sig,e in events.items():
            if sig in before_events:
                continue
            pending=[q for q in e["first"]+e["second"] if old[q]==MASK]
            if not pending:
                continue
            status=[]
            # Both orderings are legal. An already visible reference and a
            # partly written matching copy are required for a positive K.
            for ref,forming in ((e["first"],e["second"]),(e["second"],e["first"])):
                remains=[q for q in forming if old[q]==MASK]
                if not remains or not all(old[q] not in SPECIAL for q in ref):
                    continue
                edit={q for unit in e["units"] if unit and set(unit)<=set(forming) and
                      all(old[q] not in SPECIAL and q in before_words for q in unit) for q in unit}
                status.append((len(edit),sorted(edit)))
            k,edit=max(status, default=(0,[]))
            result[(source,sig)] = dict(k=k,edit=edit,selectable=bool(set(pending)&planned),
                    committed=len(e["first"]+e["second"])-len(pending),pending=pending,event=e)
    return result


def words_type(j, prediction, classes):
    if j in classes:
        return classes[j]
    ids=prediction["top_ids"][:1]
    return ("special" if ids[0] in SPECIAL else "unparsed"),1


def add_features(f, base, words, alarms, out):
    before=f["before"]
    predictions={z["pos"]:z for z in f["predictions"]}
    visual=defaultdict(list)
    pair_scores=defaultdict(list)
    mask_set=set(predictions)
    active_end=before.index(EOT) if EOT in before else len(before)
    step=f["forward"]
    for layer,p,mm,ent,top,good in f["visual_rows"]:
        d=(mean(mm),average(ent))
        visual[p].append(d)
        put(out,"pr0_visual_attention_metrics.csv",base,forward=step,pos=p,layer=layer,head_mass=mm,valid_heads=good,
            per_head_conditional_entropy=ent,per_head_conditional_top8_mass=top,visual_mass=d[0],visual_entropy=d[1],top8_mass=average(top))
    lookup={(p,q):x for p,q,x in f["pair_js"]}
    for layer,p,q,hidden,vis,heads in f["pair_layers"]:
        divergence=lookup.get((p,q))
        d=dict(p=p,q=q,hidden=hidden,visual=vis,js=divergence)
        for i in (p,q):
            if i in mask_set and q<active_end:
                pair_scores[i].append(d)
        put(out,"pr0_hidden_similarity.csv",base,forward=step,pos=p,peer=q,distance=q-p,layer=layer,hidden_cosine=hidden,
            visual_head_average_cosine=vis,n_stable_heads=heads,distribution_js=divergence,
            mask_state="both" if p in mask_set and q in mask_set else "one")
    lex_by_kind=defaultdict(set)
    for source,sig in alarms:
        if source=="D1":
            a=alarms[source,sig]
            lex_by_kind[a["event"]["kind"]].update(a["pending"])
    features={}
    for q,pred in predictions.items():
        if q>=active_end or pred["native_top1"] in SPECIAL:
            continue
        scr=pair_scores[q]
        ts=pred.get("delta_entropy")
        features[q]={
            "lexical": dict.fromkeys((k for k in KINDS if q in lex_by_kind[k]),1),
            "confidence":pred["top_probs"][0],"prediction_entropy":pred["entropy"],
            "entropy_change":ts,"confidence_fluctuation":None if pred.get("delta_conf") is None else abs(pred["delta_conf"]),
            "temporal_js":pred.get("temporal_js"),"visual_mass":average(v[0] for v in visual[q]),
            "visual_entropy":average(v[1] for v in visual[q]),"visual_similarity":high(x["visual"] for x in scr),
            "hidden_similarity":high(x["hidden"] for x in scr),
            "prediction_similarity":high(1-x["js"]/math.log(2) for x in scr if x["js"] is not None),
            "word_class":words_type(q,pred,words)[0],"width":words_type(q,pred,words)[1],
            "planned":q in f["positions"],
        }
    return features, predictions


def match_controls(kind,base,f,features,all_event_pos,onsets,matched,out):
    step=f["forward"]
    normal=[j for j in features if j not in all_event_pos]
    if not normal:
        return
    ratio=f["before"].count(MASK)/len(f["before"])
    for j,d in features.items():
        lead=onsets.get(j)
        if lead is None or lead-step not in (0,1,2,4):
            continue
        candidate=min(normal,key=lambda q: (features[q]["planned"]!=d["planned"],
                         features[q]["word_class"]!=d["word_class"],abs(features[q]["width"]-d["width"]),
                         abs(q-j)>16,abs(features[q]["confidence"]-d["confidence"]),abs(q-j),q))
        c=features[candidate]
        common=(d["planned"]==c["planned"] and d["word_class"]==c["word_class"] and
                d["word_class"]!="unparsed" and d["width"]==c["width"])
        status="MATCHED_HEURISTIC" if common and abs(candidate-j)<=16 and abs(d["confidence"]-c["confidence"])<=.1 else "WEAK_MATCH"
        bin_name=str(min(3,int(ratio*4)))
        for metric in SCORES:
            if metric=="lexical":
                pass
            else:
                a,b=d[metric],c[metric]
                if a is None or b is None:
                    continue
                delta=a-b
                put(out,"pr0_matched_controls.csv",base,kind=kind,forward=step,lead=lead-step,mask_fraction=ratio,
                    mask_interval=bin_name,query=j,normal=candidate,position_distance=abs(candidate-j),
                    word_class=d["word_class"],normal_word_class=c["word_class"],token_width=d["width"],normal_token_width=c["width"],
                    confidence_gap=abs(d["confidence"]-c["confidence"]),same_native_planned_status=d["planned"]==c["planned"],
                    feature=metric,repeat_value=a,control_value=b,delta=delta,status=status)
                for axis,key in (("forwards_to_completion",lead-step),("native_forward",step),
                                 ("current_mask_fraction_quartile",bin_name)):
                    matched[kind,axis,key,metric,status].append((base["image_id"],base["path"],delta))


def observe(path,r,contexts,out,matched):
    base=named_base(path,r)
    frames=r["trace"]
    order={}
    for f in frames:
        for j,y in zip(f["positions"],f["proposed"],strict=True):
            if f["before"][j]==MASK and y!=MASK:
                assert j not in order
                order[j]=f["forward"]
    committed=[detect(f["after"]) for f in frames]
    final,bad,_=committed[-1]
    events={}
    for sig,e in final.items():
        full=max(order[q] for q in e["first"]+e["second"])
        visible=next(f for f,(es,_,_) in enumerate(committed,1) if f>=full and sig in es)
        events[sig]=e|dict(onset=visible,token_completion=full)
    window=defaultdict(dict)
    all_event_pos={q for e in events.values() for q in e["first"]+e["second"]}
    for sig,e in events.items():
        for j in e["first"]+e["second"]:
            window[e["kind"]].setdefault(j,[]).append(e["onset"])
        put(out,"pr0_repetition_formation_timeline.csv",base,kind=e["kind"],words=e["words"],first=e["first"],second=e["second"],
            first_native_full_commit=e["token_completion"],first_native_word_boundary_visible=e["onset"],
            committed_positions_f1=sum(order[q]==1 for q in e["first"]+e["second"]),
            mask_at_f1=len(e["first"]+e["second"]),localizable=True,final_label_status="PARTIAL_COVERAGE" if bad else "COMPLETE_COVERAGE")
    if bad:
        put(out,"pr0_repetition_formation_timeline.csv",base,kind="MISSING",localizable=False,
            final_label_status=f"{bad}_TOKENIZER_RUNS_UNMAPPED")
    saved=[]
    for frame in frames:
        f=frame["forward"]
        x=frame["before"]
        forecast=x.copy()
        for j,y in frame["native_candidates"]:
            if y not in SPECIAL:
                forecast[j]=y
        before,_,visible_words=committed[f-2] if f>1 else ({},0,{})
        proposed,_,_=committed[f-1]
        temporary,_,words=detect(forecast)
        alarms=opportunities(frame,before,proposed,temporary,visible_words)
        features,preds=add_features(frame,base,words,alarms,out)
        active_end=x.index(EOT) if EOT in x else r["L"]
        native_conf=dict(zip(frame["positions"],frame["native_committed_confidence"],strict=True))
        for q,z in preds.items():
            prob=native_conf.get(q)
            put(out,"pr0_prediction_entropy.csv",base,forward=f,mask_fraction=len(preds)/r["L"],planned=q in frame["positions"],
                before=x[q],commit_forward=order.get(q),prediction=z["native_top1"],active_before_eot=q<active_end,
                native_commit_confidence=prob if prob is not None and math.isfinite(prob) else None,**z)
        for (view,sig),a in alarms.items():
            onset=events.get(sig,{}).get("onset")
            feasible=a["k"]>0 and f<r["nfe"] and a["selectable"]
            put(out,"pr0_lead_time_analysis.csv",base,record="online_candidate",kind=a["event"]["kind"],view=view,
                forward=f,onset=onset,lead=None if onset is None else onset-f,first=a["event"]["first"],second=a["event"]["second"],
                trigger_already_full=False,risk_tokens_committed=a["committed"],K=a["k"],
                quota_available="UNVERIFIED" if feasible else "NOT_ELIGIBLE",
                existing_same_kind_elsewhere=any(e["kind"]==a["event"]["kind"] for e in before.values()),
                true_early_opportunity=(bool(feasible and onset is not None and onset>f)))
        # Final coordinates enter only now. Every masked query is an opportunity
        # before labeling, and future tokens never enter a score.
        step_labels={}
        for kind in KINDS:
            nearest={j:min(y for y in fs if y>=f) for j,fs in window[kind].items() if any(y>=f for y in fs)}
            step_labels[kind]=nearest
            if not bad:
                match_controls(kind,base,frame,features,all_event_pos,nearest,matched,out)
        saved.append((f,features,step_labels,alarms,before))
    contexts.append(dict(base=base,steps=saved,events=events,bad=bad,nfe=r["nfe"]))


def observations(contexts,kind):
    rows=[]
    for c in contexts:
        if c["bad"]:
            continue
        for f,features,onsets,*_ in c["steps"]:
            for q,feats in features.items():
                onset=onsets[kind].get(q)
                row=dict(c["base"],forward=f,query=q,label=onset is not None and 0<=onset-f<=4,
                         lexical=feats["lexical"].get(kind,0))
                row.update({k:feats[k] for k in SCORES if k!="lexical"})
                rows.append(row)
    return rows


def curve(data, score, direction):
    groups=Counter(r["image_id"] for r in data)
    if not groups:
        return None
    ranked=sorted(((direction*r[score],bool(r["label"]),1/groups[r["image_id"]]) for r in data),
                  reverse=True)
    p=math.fsum(w for _,y,w in ranked if y)
    n=math.fsum(w for _,y,w in ranked if not y)
    if not p or not n:
        return None
    old_recall=old_fpr=auroc=auprc=tp=fp=0.0
    threshold=best_f1=None
    for value,bucket in groupby(ranked,key=lambda x:x[0]):
        for _,y,w in bucket:
            if y:
                tp+=w
            else:
                fp+=w
        recall,fpr=tp/p,fp/n
        precision=tp/(tp+fp)
        auroc+=(fpr-old_fpr)*(recall+old_recall)/2
        auprc+=(recall-old_recall)*precision
        f1=2*tp/(p+tp+fp)
        if best_f1 is None or f1>best_f1:
            best_f1=f1
            threshold=value
        old_recall,old_fpr=recall,fpr
    return auroc,auprc,threshold,best_f1,p/(p+n)


def thresholds_for(cases, out, finished):
    summary=[]
    thresholds={}
    for kind in KINDS:
        rows=observations(cases,kind)
        for score in SCORES:
            dev=[r for r in rows if r["split"]=="development" and r[score] is not None]
            test=[r for r in rows if r["split"]=="test" and r[score] is not None]
            base=dict(kind=kind,signal=score,dev_images=len({r["image_id"] for r in dev}),
                      test_images=len({r["image_id"] for r in test}),test_paths=len({r["path"] for r in test}),
                      positive_images=len({r["image_id"] for r in test if r["label"]}),test_rows=len(test))
            both=[(d,curve(dev,score,d)) for d in ((1,) if score=="lexical" else (1,-1))]
            better=[(d,perf) for d,perf in both if perf is not None]
            if not finished or not better:
                summary.append(dict(base,status="WAITING_FOR_FULL_PANEL" if not finished else "UNESTIMABLE_DEV"))
                continue
            sign,devperf=max(better,key=lambda x:x[1][0])
            if score=="lexical":
                threshold=1.0
                devf1=None
            else:
                threshold=devperf[2]
                devf1=devperf[3]
            eval=curve(test,score,sign)
            thresholds[kind,score]=(sign,threshold)
            if eval is None:
                summary.append(dict(base,status="UNESTIMABLE_TEST",direction=sign,threshold=threshold,threshold_f1_dev=devf1))
                continue
            tp=fp=tn=fn=0
            wt=defaultdict(float)
            group=Counter(r["image_id"] for r in test)
            for r in test:
                predicted=sign*r[score]>=threshold
                key=f'{int(r["label"])}{int(predicted)}'
                wt[key]+=1/group[r["image_id"]]
                tp+=key=="11"; tn+=key=="00"; fp+=key=="01"; fn+=key=="10"
            result=dict(base,status="MEASURED_HELD_OUT",direction=sign,threshold=threshold,threshold_f1_dev=devf1,
                        balanced_test_positive_rate=eval[4],AUROC=eval[0],AUPRC=eval[1],
                        precision=wt["11"]/(wt["11"]+wt["01"]) if tp+fp else None,
                        recall=wt["11"]/(wt["11"]+wt["10"]),false_trigger_rate=wt["01"]/(wt["01"]+wt["00"]),
                        true_positive_rows=tp,false_positive_rows=fp,false_negative_rows=fn,true_negative_rows=tn)
            # Compare scores again on this exact same support, using the
            # baseline directions selected on development and no test labels.
            common=[r for r in test if r["confidence"] is not None]
            common_curves={}
            common_sign={}
            for k in (score,"confidence","lexical"):
                dd=[(d,curve(dev,k,d)) for d in ((1,) if k=="lexical" else (1,-1))]
                ranks=[x for x in dd if x[1] is not None]
                if ranks:
                    direction=sign if k==score else max(ranks,key=lambda x:x[1][0])[0]
                    common_curves[k]=curve(common,k,direction)
                    common_sign[k]=direction
            result["test_common_support_rows"]=len(common)
            for k,tag in ((score,"score"),("confidence","confidence"),("lexical","lexical")):
                z=common_curves.get(k)
                result[f"AUROC_{tag}_common"]=z[0] if z else None
                result[f"AUPRC_{tag}_common"]=z[1] if z else None
            panels=[]
            for image in sorted({r["image_id"] for r in common}):
                matched=[r for r in common if r["image_id"]==image]
                report=dict(image_id=image,observations=len(matched),positive=sum(r["label"] for r in matched))
                for k,tag in ((score,"score"),("confidence","confidence"),("lexical","lexical")):
                    stats=curve(matched,k,common_sign[k]) if k in common_sign else None
                    report[f"AUROC_{tag}"]=stats[0] if stats else None
                    report[f"AUPRC_{tag}"]=stats[1] if stats else None
                panels.append(report)
            result["common_support_by_image"]=panels
            summary.append(result)
    for row in summary:
        put(out,"pr0_early_detection_results.csv",row)
    return thresholds,summary


def lead_times(cases,thresholds,out):
    counts=defaultdict(lambda:defaultdict(set))
    leads=defaultdict(list)
    for c in cases:
        base=c["base"]
        image=base["image_id"]
        for (kind,signal),(direction,threshold) in thresholds.items():
            group=counts[kind,signal]
            for f,features,onsets,alarms,before in c["steps"]:
                def above(d):
                    score=d["lexical"].get(kind,0) if signal=="lexical" else d[signal]
                    return score is not None and direction*score>=threshold
                shown={j for j,d in features.items() if above(d)}
                if not shown:
                    continue
                positive=any(j in onsets[kind] and 0<=onsets[kind][j]-f<=4 for j in shown)
                existing=any(e["kind"]==kind for e in before.values())
                eligible=[a for a in alarms.values() if a["event"]["kind"]==kind and a["selectable"] and set(a["pending"])&shown]
                elected=max(eligible,key=lambda a:(a["k"],a["committed"]),default=None)
                group["first_alert"].add(image)
                if not positive:
                    group["false_first_alert"].add(image)
                if existing:
                    group["already_repeated_at_first_alert"].add(image)
                put(out,"pr0_lead_time_analysis.csv",base,record="path_first_threshold_alert",kind=kind,signal=signal,
                    forward=f,first_alert_screen_positive=positive,existing_same_kind_elsewhere=existing,
                    K=elected["k"] if elected else None,risk_tokens_committed=elected["committed"] if elected else None,
                    quota_available="UNVERIFIED" if elected else "NO_ONLINE_COMPONENT",
                    status="TRUE_QUERY_SCREEN" if positive else "FALSE_QUERY_SCREEN")
                break
        for sig,e in c["events"].items():
            kind=e["kind"]
            onset=e["onset"]
            coords=set(e["first"]+e["second"])
            for signal in SCORES:
                if (kind,signal) not in thresholds:
                    continue
                sign,thr=thresholds[kind,signal]
                hit=None
                for f,features,_,alarms,before in c["steps"]:
                    if f>onset:
                        break
                    mask=[(j,d) for j,d in features.items() if j in coords]
                    def value(d):
                        return d[signal].get(kind,0) if signal=="lexical" else d[signal]
                    risk={j for j,d in mask if value(d) is not None and sign*value(d)>=thr}
                    if not risk:
                        continue
                    candidates=[a for (view,s),a in alarms.items() if s==sig and set(a["pending"])&risk]
                    k=max((a["k"] for a in candidates if a["selectable"]),default=0)
                    if hit is None:
                        hit=(f,k,len(coords)-len(mask),sig in before)
                    if k>0 and f<onset and f<c["nfe"]:
                        counts[kind,signal]["actionable"].add(image)
                        put(out,"pr0_lead_time_analysis.csv",base,record="confirmed_early_K",kind=kind,signal=signal,
                            forward=f,onset=onset,lead=onset-f,first=e["first"],second=e["second"],trigger_already_full=False,
                            risk_tokens_committed=len(coords)-len(mask),K=k,true_early_opportunity=True,quota_available="UNVERIFIED")
                        break
                group=counts[kind,signal]
                group["positive_images"].add(image)
                if hit:
                    f,k,done,already=hit
                    group["hit"].add(image)
                    if f<onset:
                        group["early"].add(image)
                    leads[kind,signal].append(onset-f)
                put(out,"pr0_lead_time_analysis.csv",base,record="retrospective_event_first_hit",kind=kind,signal=signal,
                    forward=None if not hit else hit[0],onset=onset,lead=None if not hit else onset-hit[0],
                    first=e["first"],second=e["second"],trigger_already_full=None if not hit else hit[3],
                    risk_tokens_committed=None if not hit else hit[2],K=None if not hit else hit[1],
                    first_hit=bool(hit),status="RETROSPECTIVE_MATCH_NOT_AN_ONLINE_COORDINATE" if hit else "NO_HIT")
    return [{"kind":k,"signal":s,**{n:sorted(d) for n,d in x.items()},
             "median_lead_event_rows":median(leads[k,s]) if leads[k,s] else None} for (k,s),x in counts.items()]


def verify(path,r,plan,refs):
    assert r["B"]==r["L"] and r["nfe"]==len(r["trace"])<=r["S"]
    prior=[MASK]*r["L"]
    for i,f in enumerate(r["trace"],1):
        assert f["before"]==prior and i==f["forward"]
        assert [j for j,v in enumerate(prior) if v==MASK]==[z["pos"] for z in f["predictions"]]
        assert set((layer,j) for layer,j,*_ in f["visual_rows"])=={
            (layer,j) for j,v in enumerate(prior) if v==MASK for layer in plan["layers"]}
        for j,y in zip(f["positions"],f["proposed"],strict=True):
            assert prior[j] in (y,MASK)
            prior[j]=y
        assert prior==f["after"]
    assert prior==r["raw_ids"]
    assert r["ids"]==(prior[:prior.index(EOT)] if EOT in prior else prior) and MASK not in r["ids"]
    if path in refs:
        actual=dict(ids=r["ids"],raw_ids=r["raw_ids"],nfe=r["nfe"],
                    trace=[{k:f[k] for k in ("before","after","positions","proposed")} for f in r["trace"]])
        return "EXACT" if actual==refs[path] else "DIFF_PRESERVED_REJECTED"
    return r["reference_validation"]


def run():
    planfile=HERE/"plan.json"
    plan=read(planfile)
    assert sha256(TOKENIZER.read_bytes()).hexdigest()==plan["tokenizer_sha256"]
    assert sha256(planfile.read_bytes()).hexdigest()==read(HERE/"seal.json")["plan_sha256"]
    ref=HERE/"references.json"
    assert sha256(ref.read_bytes()).hexdigest()==plan["source_sha256"]["references"]
    refs=read(ref)
    evidence=HERE/"evidence"
    gate_file=evidence/"instrumentation_equivalence.json"
    state=evidence/"launcher_state.json"
    runtime=read(state) if state.exists() else {}
    gate=read(gate_file) if gate_file.exists() else {}
    recheck_file=evidence/"reference_recheck.json"
    rechecked=read(recheck_file) if recheck_file.exists() else {}
    items={r["panel_index"]:r for r in plan["panel"]}
    paths=sorted(evidence.glob("??_L*_S*.json.gz"))
    contexts=[]
    validations={}
    matched=defaultdict(list)
    native_nfe=0
    by_config=defaultdict(Counter)
    finished=runtime.get("stage")=="complete" and len(paths)==40
    if paths:
        assert gate["trace_exact"] and gate["logit_bytes_exact"]
    with ExitStack() as stack:
        out={}
        for filename,columns in GROUPS.items():
            extra=["matching_quality"] if filename=="pr0_matched_effects.csv" else []
            writer=csv.DictWriter(stack.enter_context((HERE/filename).with_suffix(".tmp").open("w",newline="")),columns+extra)
            writer.writeheader()
            out[filename]=writer
        for file in paths:
            path=file.name.removesuffix(".json.gz")
            with gzip.open(file,"rt") as stream:
                r=json.load(stream)
            status=verify(path,r,plan,refs)
            legacy_diff=status=="DIFF_PRESERVED_REJECTED"
            followup=rechecked.get(path)
            if followup is not None:
                assert legacy_diff and followup["gpu_uuid"]==r["versions"]["gpu_uuid"]
                if followup["accepted"]:
                    assert all(followup[k] for k in ("native_trace_exact","all_mask_top1_exact","native_selected_confidence_exact"))
                    status="CURRENT_HOST_NATIVE_EQUIVALENT_ARCHIVE_DIFF"
            identity=items[r["panel_index"]]
            assert identity["image_id"]==r["image_id"] and identity["split"]==r["split"]
            assert identity["image_sha256"]==r["geometry"]["image_sha256"]
            assert not set(r["geometry"]["visual_separator_positions"])&set(r["geometry"]["visual_valid_positions"])
            by_config[(r["L"],r["S"])]["saved"]+=1
            base=named_base(path,r)
            put(out,"pr0_cost_report.csv",base,native_forward=r["nfe"],diagnostic_forward=0,reserved_mib=r["peak_reserved_mib"],
                wall_seconds=r["seconds"],observe_host_seconds=r["observer_host_seconds"],
                vision_prefill_seconds_once_per_image=r["geometry"]["seconds"],hidden_raw_bytes=r["hidden_file"]["size"],status=status)
            change=None
            if legacy_diff:
                old=refs[path]
                change=dict(reference_nfe=old["nfe"],observed_nfe=r["nfe"],output_ids_equal=old["ids"]==r["ids"],
                    first_different_commit_forward=next((i for i,(a,b) in enumerate(zip(old["trace"],r["trace"]),1)
                        if any(a[k]!=b[k] for k in ("before","after","positions","proposed"))),None))
            validations[path]=dict(status=status,reference_difference=change,current_host_recheck=followup,geometry=r["kernel_geometry"],vision=r["geometry"]["grid_geometry"],
                valid_visual_tokens=len(r["geometry"]["visual_valid_positions"]),separator_positions=r["geometry"]["visual_separator_positions"],
                source_sha256=sha256(file.read_bytes()).hexdigest(),gpu=r["versions"]["gpu_uuid"],hidden_file=r["hidden_file"])
            native_nfe+=r["nfe"]
            if status!="DIFF_PRESERVED_REJECTED":
                by_config[(r["L"],r["S"])]["valid"]+=1
                observe(path,r,contexts,out,matched)
        if gate:
            cost=dict(path=gate["path"],status="NATIVE_UNINSTRUMENTED_KERNEL_EQUIVALENCE_COMPARATOR",
                      native_forward=0,diagnostic_forward=gate["diagnostic_forward"],reserved_mib=gate["plain_peak_reserved_mib"],
                      wall_seconds=gate["plain_seconds"])
            put(out,"pr0_cost_report.csv",cost)
        for path,rec in sorted(rechecked.items()):
            put(out,"pr0_cost_report.csv",dict(path=path,status="CURRENT_HOST_NATIVE_RECHECK_OF_ARCHIVE_DISAGREEMENT",
                native_forward=0,diagnostic_forward=rec["new_validation_forward"],reserved_mib=rec["peak_reserved_mib"],
                wall_seconds=rec["wall_seconds"]))
        for (kind,axis,bin_,score,status),rows in sorted(matched.items()):
            data=defaultdict(list)
            for i,_,v in rows:
                data[i].append(v)
            vals=[mean(v) for v in data.values()]
            put(out,"pr0_matched_effects.csv",dict(kind=kind,time_axis=axis,time_bin=bin_,feature=score,
                 paths=len({p for _,p,_ in rows}),images=len(data),rows=len(rows),image_mean_delta=mean(vals),
                 image_median_delta=median(vals),positive_images=sum(v>0 for v in vals),negative_images=sum(v<0 for v in vals),
                 matching_quality=status))
        thresholds,summary=thresholds_for(contexts,out,finished)
        lead=lead_times([c for c in contexts if c["base"]["split"]=="test" and not c["bad"]],thresholds,out) if finished else []
    for filename in GROUPS:
        (HERE/filename).with_suffix(".tmp").replace(HERE/filename)
    validation=dict(gate=gate,reference_disagreement_rechecks=rechecked,source_image_ids=[i["image_id"] for i in plan["panel"]],paths=validations,
                    capture_native_equivalence="PASS" if gate.get("trace_exact") and gate.get("logit_bytes_exact") else "NOT_RUN")
    write(HERE/"pr0_state_validation.json",validation)
    manifest=dict(frozen=plan["source_sha256"],plan_sha256=read(HERE/"seal.json")["plan_sha256"],
                  archive_audit=plan["archive_audit"],gpu=runtime,paths_saved=len(paths),paths_qualified=len(contexts),
                  native_forward_saved=native_nfe,extra_equivalence_forward=gate.get("diagnostic_forward",0)+
                    sum(rec["new_validation_forward"] for rec in rechecked.values()),current_host_reference_recheck_count=len(rechecked),
                  test_image_ids=plan["split"]["test"],
                  unsaved_failed_diagnostic_forward="MISSING",
                  full_panel=finished,PR0_D="NOT_RUN",lead_summary=lead)
    if finished:
        assert read(evidence/"complete.json")["paths"]==40
    write(HERE/"pr0_manifest.json",manifest)
    from render_pr0 import report
    report(manifest,plan,summary,lead,by_config,contexts)


if __name__=="__main__":
    run()
