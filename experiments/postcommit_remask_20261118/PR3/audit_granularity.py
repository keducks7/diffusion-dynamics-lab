"""Read only the archived threshold schedules used to freeze PR3-A."""
from collections import Counter
from freeze import ROOT, BASE, csvout, read
import gzip
import json


def main():
    records=[]
    plan=read(ROOT/"plan.json")
    for a in plan["A"]:
        image,L=a["image"]["image_id"],a["L"]
        p=BASE/f"PR2/gpu_evidence/L{L}/{image}.json.gz"
        with gzip.open(p,"rt") as f:
            earlier=json.load(f)
        frames=earlier["trace"]
        assert len(frames)==a["threshold_nfe"] and earlier["path"]==a["threshold_path"]
        quota=[len(t["positions"]) for t in frames]
        fb=sum(t["fallback"] for t in frames)
        f1=frames[0]
        pmax={x["pos"]:x["p_max"] for x in f1["predictions"]}
        ranking=sorted(pmax,key=lambda j:(-pmax[j],j))
        r=L%a["arms"]["A2"]
        q1=L//a["arms"]["A2"]+bool(r)
        def f1_unique_at_cut(q):
            return pmax[ranking[q-1]]>pmax[ranking[q]] if q<L else True
        records.append(dict(image_id=image,L=L,threshold_path=earlier["path"],reused_nfe=len(frames),
          threshold_one_token_rounds=quota.count(1),threshold_more_than_one_rounds=sum(q>1 for q in quota),
          ratio_one_token_rounds=quota.count(1)/len(quota),fallback_rounds=fb,quota_distribution=Counter(quota),
          threshold_f1_planned=f1["positions"],threshold_qualified=f1["threshold_qualified"],
          A1_planned_steps=a["arms"]["A1"],A2_planned_steps=a["arms"]["A2"],A2_initial_native_quota=q1,
          A2_nominal_schedule=[q1]*r+[L//a["arms"]["A2"]]*(a["arms"]["A2"]-r),
          A1_f1_rank_inference=ranking[:1] if f1_unique_at_cut(1) else None,
          A2_f1_rank_inference=sorted(ranking[:q1]) if f1_unique_at_cut(q1) else None,
          scope="ARCHIVED_THRESHOLDS_AND_CPU_INFERENCE_FROM_SHARED_F1_ONLY"))
    csvout(ROOT/"pr3_archived_granularity_audit.csv",records)
    print("Reused starts and costs, total one-token rule by length:")
    for L in (128,256):
        subset=[x for x in records if x["L"]==L]
        print(L,sum(x["reused_nfe"] for x in subset),sum(x["threshold_one_token_rounds"] for x in subset),
              sum(x["fallback_rounds"] for x in subset),[x["A2_planned_steps"] for x in subset])


if __name__=="__main__":
    main()
