"""Freeze a five-image development panel without examining PR5 intervention outputs."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

from archive import HERE,ROOT,MASK,compact_json
sys.path.insert(0,str(ROOT/"PR2"))
from virtual import Detector, EOT


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def state_hash(state):
    return hashlib.sha256(compact_json(state).encode()).hexdigest()


def json_at(path):
    return json.loads(path.read_text())


def arm_plan(case, detector):
    x=case["state"]
    eot=x.index(EOT)
    _,invalid,units,_=detector.run(tuple(x[:eot]))
    available=[(w,tuple(p)) for w,p in units if p and all(i<eot and x[i] not in detector.special for i in p)]
    target=set(case["target"])
    ref=set(case["reference"])
    # Prefer a verified whole component whose entire token span is inside the frozen target.
    choices=[(w,p) for w,p in available if set(p)<=target]
    if case["stage"]=="EARLY_RISK":
        exact=tuple(case["archived_single"])
        selected=next(((w,p) for w,p in choices if p==exact),None)
    else:
        center=(min(target)+max(target))/2
        selected=min(choices,key=lambda wp:(abs(mean_pos(wp[1])-center),len(wp[1]),wp[1]),default=None)
    def valid(positions):
        return bool(positions) and len(set(positions))==len(positions) and all(0<=i<eot and x[i] not in detector.special for i in positions)
    arms={"C0":dict(status="BASELINE",positions=[])}
    if selected is None:
        for k in ("C1","C2","C3","C4"):
            arms[k]=dict(status="NOT_RUN_UNVERIFIED_TARGET_WORD")
    else:
        _,q=selected
        arms["C1"]=dict(status="FROZEN",positions=list(q),word=selected[0])
        local=[(w,p) for w,p in available if not (set(q)&set(p) or ref&set(p))
               and min(abs(i-j) for i in p for j in q)<=4]
        extra=min(local,key=lambda wp:(min(abs(i-j) for i in q for j in wp[1]),wp[1]),default=None)
        if extra is None:
            for k in ("C2","C3","C4"):
                arms[k]=dict(status="NOT_RUN_NO_LEGAL_LOCAL_COMPONENT")
        else:
            word,p=extra
            arms["C2"]=dict(status="FROZEN",positions=sorted(q+p),extra_word=word)
            other=[(w,t) for w,t in available if len(t)==len(p) and not set(t)&(target|ref|set(p)|set(q))]
            left=min(other,key=lambda wp:(abs(mean_pos(wp[1])-mean_pos(p)),wp[1]),default=None)
            # Scope the equally sized independent-dependency comparison to up to 32 positions.
            dep=[(w,t) for w,t in available if len(t)==len(p) and not set(t)&(set(p)|set(q))
                 and min(abs(i-j) for i in t for j in q)<=32]
            arms["C3"]=dict(status="PREREGISTERED_INCOMING_SELECTION_PENDING" if dep else "NOT_RUN_NO_LEGAL_SAME_K_COMPONENT",
                base=list(q),candidate_pool=[dict(word=w,positions=t) for w,t in sorted(dep,key=lambda k:k[1])],
                rule="Max mean Incoming score in native C0 from frozen risk queries, layer 31, self/distance<=4 excluded; ties by token position")
            arms["C4"]=dict(status="NOT_RUN_NO_LEGAL_SAME_K_COMPONENT")
            if left:
                gap=abs(mean_pos(left[1])-mean_pos(p))
                if gap<=32:
                    arms["C4"]=dict(status="FROZEN_WEAK_MATCH",positions=sorted(q+left[1]),extra_word=left[0],distance_error=gap)
    full=sorted(target)
    arms["C5"]=dict(status="FROZEN_ARCHIVED_LEGAL_SPAN",positions=full) if valid(full) and case["stage"]=="MATURE" else dict(status="NOT_RUN_EARLY_TARGET_NOT_YET_FULLY_COMMITTED")
    assert all(valid(r["positions"]) for k,r in arms.items() if k!="C0" and "positions" in r)
    return arms,invalid


def mean_pos(indices):
    return sum(indices)/len(indices)


def main():
    root=ROOT.parents[1]
    p3=ROOT/"PR3"/"plan.json"
    p11=ROOT/"E11"/"plan.json"
    early,mature=json_at(p3),json_at(p11)
    pm=json_at(ROOT/"PR3"/"pr3_manifest.json")
    em=json_at(ROOT/"E11"/"e11_manifest.json")
    assert digest(p3)==pm["frozen_panel_sha256"]
    assert em["status"]=="complete_fixed_scope" and digest(p11)==em["input_plan_sha256"]
    tok=root/"server22938_backup_20261107/payload/models/LLaDA-V/tokenizer.json"
    detector=Detector(tok,early["tokenizer_sha256"])
    cases=[]
    for s in early["B"]:
        if s["case_id"] not in {"B01","B04"}: continue
        native=s["native_suffix"][1]
        x=s["native_suffix"][0]["after"]
        assert native["before"]==x and native["forward"]==s["F"]+1
        # Target still incomplete at the actual archived risk trigger.
        assert any(s["state"][i]==MASK for i in s["forming"])
        target=sorted(s["forming"])
        eot=s["native_ids"]
        final_events=detector.run(tuple(eot))[0]
        assert (s["kind"],tuple(s["words"]),tuple(s["left"]),tuple(s["right"])) in final_events
        cases.append(dict(case_id=s["case_id"],stage="EARLY_RISK",image=s["image"],image_id=s["image_id"],
           native=native,state=x,reference=s["reference"],target=target,signature=s["words"],archived_single=s["remask"],
           source_path=str(p3.relative_to(ROOT)),source_sha256=digest(p3),L=s["L"],S=s["S"],
           geometry=dict(g0=s["geometry"]["g0"],image_sha256=s["image"]["image_sha256"])))
    for s in mature["states"]:
        if s["case"][-3:] not in {"022","059","066"}: continue
        x=s["state"]
        assert state_hash(x)==s["state_sha256"] and s["native"][0]["before"]==x
        assert all(x[i] not in detector.special for i in s["A"]+s["B"] if i not in (s["A"][-1],s["B"][-1]))
        assert set(s["A"]).isdisjoint(s["B"])
        assert detector.tokenizer.decode([x[i] for i in s["A"]]).strip().casefold()==detector.tokenizer.decode([x[i] for i in s["B"]]).strip().casefold()
        cases.append(dict(case_id=s["case"][-3:],stage="MATURE",image_id=s["image_id"],image={k:s[k] for k in
          ("image","image_sha256","prompt","conv_template")},native=s["native"][0],state=x,
          reference=s["A"],target=s["B"],signature=s["words"],source_path=str(p11.relative_to(ROOT)),
          source_sha256=digest(p11),L=s["gen_len"],S=s["limit"],
          geometry=dict(g0=s["expanded_prompt_tokens"],image_sha256=s["image_sha256"])))
    assert {x["case_id"] for x in cases}=={"B01","B04","022","059","066"}
    assert len({x["image_id"] for x in cases})==5
    images=HERE/"images"
    images.mkdir(exist_ok=True)
    for case in cases:
        info=case["image"]
        src=ROOT/"sources"/"images"/"images"/info["image"]
        assert digest(src)==info["image_sha256"]
        shutil.copyfile(src,images/src.name)
        case["state_sha256"]=state_hash(case["state"])
        case["arms"],case["invalid_token_runs"]=arm_plan(case,detector)
        case["forward"]=case["native"]["forward"]
        banned=set(case["target"]+case["reference"])
        nearby=[j for j,v in enumerate(case["state"]) if v==MASK and j<case["state"].index(EOT) and j not in banned]
        case["guidance_only_query"]=sorted(nearby,key=lambda j:(min(abs(j-i) for i in case["target"]),j))[:1]
    (HERE/"pr5_frozen_states.jsonl").write_text("".join(compact_json(c)+"\n" for c in cases))
    plan={k:early[k] for k in ("seed","environment","source_lock","tokenizer_sha256")}
    plan.update(cases=cases,provenance={"PR3":digest(p3),"E11":digest(p11)},temperature=0,bidirectional=True,
                bias=dict(visual_alpha=1,prompt_beta=1,position_policy="Remasked queries only"))
    revision="Regenerate the masked content using visual evidence. Avoid repeating facts already described, while maintaining grammatical coherence and factual correctness."
    ordinary="Continue the description for a general audience. Use complete sentences and keep the wording clear and appropriate for the intended reader."
    for c in cases:
        original=c["image"]["prompt"]
        n0=len(detector.tokenizer.encode(original,add_special_tokens=False).ids)
        counts=[len(detector.tokenizer.encode(original+" "+text,add_special_tokens=False).ids)-n0
                for text in (revision,ordinary)]
        assert counts[0]==counts[1] and counts[0]>0
    plan["prompt_controls"]=dict(revision=revision,ordinary=ordinary,extra_prompt_tokens=counts[0],
                                 insertion="append both instructions inside the same original user message")
    (HERE/"run_plan.json").write_text(json.dumps(plan,ensure_ascii=False,indent=2)+"\n")
    (HERE/"run_plan.sha256").write_text(digest(HERE/"run_plan.json")+"\n")
    for c in cases:
        print(c["case_id"],c["stage"],c["forward"],{a:r["status"] for a,r in c["arms"].items()})


if __name__=="__main__":
    main()
