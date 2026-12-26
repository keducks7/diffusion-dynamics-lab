"""Align the original transient spans with terminal sentences for review."""
from collections import defaultdict
import csv
import gzip
import json
from freeze import HERE, REPORTS, native, table, read_archive

PRIOR_REVIEW = {
    ("477689",93): "PARTIAL_SEMANTIC_PERSISTENCE",
    ("47524",124): "SAME_SCENE_REPHRASED",
    ("240481",83): "SAME_FACT_REPHRASED",
    ("568814",110): "REPETITION_PRESENT_AT_OTHER_POSITION",
}

def main():
    native.initialize()
    source=REPORTS/"EXP34-A"
    with gzip.open(native.ARCHIVE/"C6_history.json.gz","rt") as f:
        legacy={str(n["image_id"]):n for n in json.load(f)}
    archive={r["image_id"]:r for r in table(source/"archive_validation.csv") if r["panel"]=="COCO500"}
    rows=[r for r in table(source/"candidate_outcomes.csv")
          if (r["panel"],r["outcome"])==("COCO500","TRANSIENT_R3")]
    tracked=defaultdict(list)
    with gzip.open(source/"online_candidate_frames.csv.gz","rt",newline="") as f:
        for r in csv.DictReader(f):
            if r["panel"]=="COCO500":
                tracked[r["record_id"]].append(r)
    grouped=defaultdict(list)
    for r in rows:
        grouped[r["image_id"]].append(r)
    result=[]
    for image, specimens in grouped.items():
        n=read_archive(archive[image],legacy)
        final,_=native.endpoint(n)
        for r in specimens:
            positions=set(json.loads(r["positions"]))
            terminal=[(len(set(s.positions)&positions),s) for s in final if set(s.positions)&positions]
            terminal.sort(key=lambda pair:(-pair[0],pair[1].positions[0]))
            observed=tracked[r["record_id"]]
            hit=[f for f in observed if f["virtual_hit"]=="True"]
            matches=next((s for overlap,s in terminal if overlap==len(positions)),None)
            grade=PRIOR_REVIEW.get((image,int(r["first_online"])))
            result.append(dict(image=image,candidate=r["record_id"],original_virtual=r["target_text"],
                               first=r["first_online"],last=r["last_online"],effective_rounds=r["n_hit_frames"],
                               episodes=r["episodes"],initial_confidence=hit[0]["p_mean"],
                               peak_observed_confidence=max(float(f["p_mean"]) for f in hit),
                               initial_entropy=hit[0]["entropy_mean"],max_same_round_writes=max(int(f["actual_count"]) for f in hit),
                               end_alignment=("ONE_SENTENCE_COVERS_TARGET" if matches else "MULTIPLE_OR_PARTIAL"
                                              if terminal else "MISSING"),
                               terminal_sentence=terminal[0][1].text if terminal else "MISSING",
                               terminal_overlap_tokens=terminal[0][0] if terminal else 0,
                               terminal_all_overlap_context=json.dumps([s.text for _,s in terminal],ensure_ascii=False),
                               prior_qualitative_label=grade or "UNREVIEWED_FOR_SEMANTICS",
                               evidence="EXP25-D image-assisted review" if grade else "coordinate overlap only"))
    assert len(result)==77 and len(grouped)==42
    with (HERE/"transient_evolution_review.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,list(result[0]))
        w.writeheader()
        w.writerows(result)
    print(sum(r["prior_qualitative_label"]!="UNREVIEWED_FOR_SEMANTICS" for r in result),"restored prior reviews")

if __name__=="__main__":
    main()
