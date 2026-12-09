"""Attach image-grounded factual/linguistic reviews to each exact output."""
import csv
from html import escape
import json
from statistics import mean

from analyze import HERE, SOURCE, read, setup_paths, table

MISSING = "MISSING"


def rows(p, sep=","):
    with p.open(newline="") as f:
        return list(csv.DictReader(f, delimiter=sep))


def attributes(record):
    return [value.strip() for value in record.split(";") if value.strip()]


def review():
    _, paths, _ = setup_paths()
    frozen = {r["image_id"]:r for r in read(HERE / "frozen_visual_facts.json")}
    e8={}
    for line in (SOURCE/"E8/e8_length_generation.jsonl").open():
        r=json.loads(line)
        e8[r["image_id"], r["L"], r["S"]]=r
    historic={(int(r["image_id"]),int(r["L"]),int(r["S"])):r
                for r in rows(SOURCE/"L0/l0_semantic_capacity.csv")}
    annotations = {r["path"]:r for r in rows(HERE/"quality_notes.tsv","|")}
    reviewed_language = {r["path"]:r for r in rows(HERE/"reused_language.tsv","|")}
    records = {}
    for path,p in paths.items():
        item = frozen[p["image_id"]]
        image = item["image_id"]
        references = {r["fact_id"]:r["proposition"] for r in item["frozen_reference"]}
        key = image,p["L"],p["S"]
        if path in annotations:
            row = annotations[path]
            ids = [f"F{int(x):02}" for x in row["facts"].split(",") if x]
            claimed = attributes(row["extra"])
            false = attributes(row["false"])
            uncertain = attributes(row["unverifiable"])
            language, evidence = row["language"], row["evidence"]
            redundancy, repeats = row["redundancy"], None
            status = "ASSISTANT_IMAGE_PAIRED_QUALITATIVE_REVIEW"
        elif key in historic and key in e8 and p["ids"] == e8[key]["ids"] and p["text"] == e8[key]["text"]:
            z = historic[key]
            ids = json.loads(z["supported_frozen_ids"])
            extras = json.loads(z["other_supported_labels"])
            claimed = [str(x) for x in extras]
            false = json.loads(z["unique_contradiction_labels"])
            uncertain = json.loads(z["unique_unverifiable_labels"])
            language, evidence = (reviewed_language[path][k] for k in ("language","evidence"))
            repeats = int(z["repeat_claim_mentions"])
            ratio = float(z["semantic_redundancy_fraction"])
            redundancy = "NONE" if repeats==0 else "MATERIAL" if ratio>=.2 else "LOCAL"
            status = "EXACT_IDS_AND_TEXT_REUSED_L0_FACT_REVIEW_PLUS_LANGUAGE_INSPECTION"
        else:
            records[path]=dict(quality_status="PENDING_OR_MISSING")
            continue
        assert len(ids)==len(set(ids)) and set(ids)<=set(references)
        records[path] = dict(quality_status=status,supported_frozen_ids=ids,
            frozen_visual_facts_denominator=len(references), frozen_correct_facts=len(ids),
            coverage=len(ids)/len(references), additional_verified_correct=claimed,
            independent_correct_facts=len(ids)+len(claimed),
            false_facts=false, false_unique_facts=len(false), unverifiable=uncertain, unverifiable_unique_facts=len(uncertain),
            semantic_redundancy=redundancy, exact_repeat_claim_mentions_archived=repeats,
            language_quality=language, quality_evidence=evidence)
    table("pr2_quality_review.csv",[{"path":key, "image_id":paths[key]["image_id"],**r} for key,r in records.items()])
    combined=rows(HERE/"pr2_fixed_threshold_comparison.csv")
    table("pr2_fixed_threshold_comparison.csv", [dict(r,**records[r["path"]]) for r in combined])
    table("pr2_fixed_threshold_pairs.csv", [
       compare(fix,thr,records) for fix in combined for thr in combined
       if thr["policy"]=="threshold" and fix["policy"]=="fixed" and
       (fix["image_id"],fix["L"])==(thr["image_id"],thr["L"])])
    render(paths,records,frozen)
    return records


def compare(fix, thr, records):
    x,y = records[fix["path"]], records[thr["path"]]
    available = x["quality_status"] != "PENDING_OR_MISSING" and y["quality_status"] != "PENDING_OR_MISSING"
    r=dict(image_id=fix["image_id"],L=fix["L"],fixed_S=fix["S"],fixed_path=fix["path"],threshold_path=thr["path"],
        fixed_nfe=int(fix["nfe"]),threshold_nfe=int(thr["nfe"]), nfe_increase=int(thr["nfe"])-int(fix["nfe"]),
        nfe_ratio=int(thr["nfe"])/int(fix["nfe"]),quality_pair_available=available)
    for k in ("R1_positive","R1_FUNCTION_positive","R2_positive","R3_positive","length","actual_p_below_0_90"):
        r[f"fixed_{k}"],r[f"threshold_{k}"] = fix[k],thr[k]
    if available:
        for k in ("frozen_correct_facts","independent_correct_facts","coverage","false_unique_facts","unverifiable_unique_facts","language_quality","semantic_redundancy"):
            r[f"fixed_{k}"],r[f"threshold_{k}"] = x[k],y[k]
    return r


def render(paths,records,frozen):
    out=['<!doctype html><meta charset="utf-8"><title>PR2 图文质量审阅</title>',
        '<style>body{font:16px/1.5 system-ui;margin:32px auto;max-width:1100px;padding:0 20px}img{max-width:530px;max-height:420px}article{background:#f5f7fa;border-radius:6px;margin:8px 0;padding:4px 16px}pre{white-space:pre-wrap;font:inherit}</style>',
        '<h1>PR2 图文质量审阅</h1><p>同图固定事实清单。助手对照原图进行定性核查。归档复用要求最终 IDs 和文本都一致。语言流畅度与画面事实独立记录。冗余级别为 NONE、LOCAL、MATERIAL，分别表示无明显复述、局部复述和多条核心命题复述。无法独立确认的描述单列。</p>']
    for i,item in frozen.items():
        src=item["image"].rsplit("/",1)[-1]
        facts={r["fact_id"]:r["proposition"] for r in item["frozen_reference"]}
        out.extend([f'<h2>COCO {i}</h2><a href="images/{escape(src)}"><img src="images/{escape(src)}" alt="COCO {i}"></a>',
          "<ul>"+"".join(f"<li>{k} {escape(v)}</li>" for k,v in facts.items())+"</ul>"])
        for key,path in sorted(paths.items()):
            if path["image_id"] != i:
                continue
            r = records[key]
            out.append(f'<article><h3>{escape(key)} · {path["nfe"]} Forward</h3><pre>{escape(path["text"])}</pre>')
            if r["quality_status"] != "PENDING_OR_MISSING":
                for label,val in (("审阅来源",r["quality_status"]),("覆盖事实",", ".join(r["supported_frozen_ids"])),
                                  ("额外正确",", ".join(r["additional_verified_correct"])),
                                  ("错误",", ".join(r["false_facts"])),("无法核实",", ".join(r["unverifiable"])),
                                  ("冗余与语言",r["semantic_redundancy"]+" / "+r["language_quality"]),("说明",r["quality_evidence"])):
                    out.append(f"<p><strong>{label}</strong> {escape(val or '无')}</p>")
            else:
                out.append("<p>待审阅</p>")
            out.append("</article>")
    (HERE/"pr2_quality_review.html").write_text("\n".join(out))


if __name__=="__main__":
    r=review()
    print(len(r),sum(z["quality_status"]!="PENDING_OR_MISSING" for z in r.values()))
