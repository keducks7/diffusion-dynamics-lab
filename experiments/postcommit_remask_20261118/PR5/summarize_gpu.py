"""Summarize auditable fixed-state outcomes without imputing unreviewed candidates."""
import gzip
import html
import json
from pathlib import Path
from statistics import mean

from archive import HERE, output


def read(path):
    with gzip.open(path,"rt") as f:
        return json.load(f)


def mass(record):
    level={}
    for attention in record.get("attention",[]):
        for region in ("VISION","USER_PROMPT"):
            a=[v for block in attention["attention_mass_on_remasked_queries"]
                 for head in block.get(region,[]) for v in head]
            if a:
                level[f'{region}_{attention["layer"]}']=mean(a)
    return level


def candidates(case, arm, record, main_positions, notes):
    rows=[]
    for p in record.get("positions",[]):
        top=p["top10"]
        rows.append(dict(case_id=case["case_id"],image_id=case["image_id"],stage=case["stage"],arm=arm,
            record="TARGET" if p["pos"] in main_positions else "OTHER_QUERY",
            status=record["status"],position=p["pos"],old_id=p["old_id"],old_p=p["old_p"],
            old_rank=p["old_rank"],entropy=p["entropy"],top_ids=json.dumps(top),top_p=json.dumps(p["top10_p"]),
            top_tokens=json.dumps(p["candidate_tokens"],ensure_ascii=False),top1_is_old=top[0]==p["old_id"],
            masked_before_forward=p["mask"],quality=notes.get((case["case_id"],arm),"PENDING_IMAGE_TEXT_REVIEW")))
    if not rows:
        rows.append(dict(case_id=case["case_id"],image_id=case["image_id"],stage=case["stage"],arm=arm,status=record["status"]))
    return rows


def incoming_baseline(c, b):
    assert b["native_observer_equal"] and b["archived_commitment_equal"] and b["state_sha256"]==c["state_sha256"]
    labels=b["labels"]
    for frame in b["frames"]:
        for group, (sm,den,top,cov) in frame["incoming"].items():
            for head,(a,n,t,w) in enumerate(zip(sm,den,top,cov)):
                for region in sorted(set(labels)):
                    keys=[j for j,r in enumerate(labels) if r==region and n[j]]
                    if not keys: continue
                    yield dict(case_id=c["case_id"],image_id=c["image_id"],forward=c["forward"],stage=c["stage"],
                        layer=frame["layer"],head=head,group=group,region=region,key_count=len(keys),
                        mean_per_available_key=mean(a[j]/n[j] for j in keys),
                        hits_per_key=mean(t[j]/n[j] for j in keys),
                        query_coverage_ge_005=mean(w[j]/n[j] for j in keys),
                        highest_mean_key=max(keys,key=lambda j:a[j]/n[j]),
                        max_per_key=max(a[j]/n[j] for j in keys))


def publish():
    source=HERE/"gpu_evidence"/"worker_results"
    manifest=json.loads((HERE/"run_plan.json").read_text())
    notes={}
    note_file=HERE/"candidate_review_notes.json"
    if note_file.exists():
        notes={(n["case"],n["arm"]):n["assessment"] for n in json.loads(note_file.read_text())}
    crows,drows,brows,cost,sections=[],[],[],[],[]
    h=html.escape
    for c in manifest["cases"]:
        tag=c["case_id"]
        if not (source/f"{tag}_B.json.gz").is_file():continue
        baseline=read(source/f"{tag}_B.json.gz")
        brows.extend(baseline["region_summary"] if "region_summary" in baseline else incoming_baseline(c,baseline))
        cs=read(source/f"{tag}_C.json.gz") if (source/f"{tag}_C.json.gz").is_file() else {}
        ds=read(source/f"{tag}_D.json.gz") if (source/f"{tag}_D.json.gz").is_file() else {}
        for arm,item in c["arms"].items():
            if arm not in cs and item["status"].startswith("NOT_RUN"):
                cs[arm]={"status":item["status"]}
        main=set(c["arms"]["C1"].get("positions",[]))
        source_image="images/"+c["image"]["image"]
        summary=[]
        for arm,item in cs.items():
            crows.extend(candidates(c,arm,item,main,notes))
            if "virtual_text" in item:
                summary.append(f'<details><summary>{h(arm)} · {h(notes.get((tag,arm),"候选待审阅"))}</summary><p>{h(item["virtual_text"])}</p></details>')
        for origin, entries in ds.items():
            if "status" in entries:
                drows.append(dict(case_id=tag,scope=origin,arm="GUIDANCE_ONLY",status=entries["status"]))
                continue
            if origin in cs:
                entries["D0"]=cs[origin]
            for arm,item in sorted(entries.items()):
                full=origin+"_"+arm
                items=candidates(c,full,item,main,notes)
                reg=mass(item)
                drows.extend(dict(r,scope=origin,**reg) for r in items)
                if "virtual_text" in item:
                    summary.append(f'<details><summary>{h(full)} · {h(notes.get((tag,full),"候选待审阅"))}</summary><p>{h(item["virtual_text"])}</p></details>')
        sections.append(f'<section><h2>{h(tag)} · COCO {c["image_id"]}</h2><img src="{h(source_image)}" alt="原图"><p>{h(" ".join(c["signature"]))}</p>'+''.join(summary)+'</section>')
    if brows:output("pr5_attention_sink_gpu_regions.csv",brows)
    if crows:output("pr5_context_remask_comparison.csv",crows)
    if drows:output("pr5_guidance_attention_comparison.csv",drows)
    if (source/"case_cost.json").is_file():
        done=json.loads((source/"case_cost.json").read_text())
        cost=[dict(stage="ARCHIVE",case_id="",new_model_forwards=0)]
        cost.extend(dict(stage="FIXED_STATE",case_id=k,new_model_forwards=sum(v["calls"].values()),**v)
                    for k,v in done.items())
        output("pr5_cost_report.csv",cost)
    if sections:
        (HERE/"pr5_candidate_quality_review.html").write_text(
            '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>PR5 原图与候选审阅</title>'
            '<style>body{font:16px/1.6 system-ui;max-width:66rem;margin:2rem auto;padding:0 1rem}img{max-width:min(32rem,100%);max-height:28rem}details{margin:.65rem 0}p{white-space:pre-wrap}</style>'
            '<h1>PR5 原图与固定状态候选</h1><p>每条文本是当轮虚拟 Top-1 拼接，实测阶段尚无完整续推。</p>'
            +''.join(sections)+'</html>')
    print(dict(native_keys=len(brows),remask_rows=len(crows),guide_rows=len(drows),cost_cases=len(cost)-1))


if __name__=="__main__":
    publish()
