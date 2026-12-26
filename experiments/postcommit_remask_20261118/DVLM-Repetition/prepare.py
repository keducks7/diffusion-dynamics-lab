"""Freeze source images and audit existing native artifacts, without model inference."""
import argparse
import csv
from pathlib import Path
import random
import re
import shutil
import subprocess

from records import HERE, MATRIX, PROMPT, PROTOCOL, REPO, fingerprint, read, rows, save, sha, table, validate_path


def seals(path):
    return {name.strip().lstrip("*").removeprefix("./"): digest
            for digest,name in (line.split(maxsplit=1) for line in path.read_text().splitlines() if line.strip())}


def old_paths(archive):
    comparison=[]
    missing=[]
    reusable={}
    for phase in ("PR2","PR3"):
        root=archive/phase/"gpu_evidence"
        name="evidence.sha256" if phase=="PR2" else "final_outputs.sha256"
        if not (root/name).is_file():
            missing.append(dict(source=phase,status="MISSING_ARCHIVE"))
            continue
        for rel,digest in seals(root/name).items():
            if not re.fullmatch(r"L(128|256)/\d+(_A1)?\.json\.gz",rel):
                continue
            src=root/rel
            if sha(src)!=digest:
                raise ValueError(f"Archived source has changed: {src}")
            r=validate_path(read(src))
            prov=dict(source=phase,image_id=r["image_id"],L=r["L"],B=r["B"],S=r["S"],tau=r.get("tau"),
                      archive=str(src.relative_to(archive)),sha256=digest,nfe=r["nfe"])
            if phase=="PR2" and (r.get("tau")!=.9 or not r["f1"]["pass"]):
                raise ValueError("PR2 is not the locked tau=.90 path")
            reusable[phase,r["image_id"],r["L"]]=(r,prov)
            fs=r["trace"]
            missing.append(dict(**prov,full_logit_trajectory="MISSING",
                without_virtual_frames=sum(not f.get("virtual") for f in fs),
                with_full_entropy_frames=sum(bool(f.get("predictions")) and
                  all(p.get("entropy") is not None for p in f["predictions"]) for f in fs),
                attention_per_head="MISSING",temporal_js="MISSING unless archived explicitly"))
    for phase,i,L in reusable:
        if phase!="PR2" or ("PR3",i,L) not in reusable:
            continue
        a,b=[reusable[p,i,L][0] for p in ("PR2","PR3")]
        matches=lambda r:[(f["before"],f["after"]) for f in r["trace"]]
        comparison.append(dict(image_id=i,L=L,ids_equal=a["ids"]==b["ids"],nfe_threshold=a["nfe"],
                               nfe_top1=b["nfe"],trajectory_equal=matches(a)==matches(b)))
    return reusable,missing,comparison


def source_pool(path):
    spec=read(path)
    files=spec["files"] if isinstance(spec,dict) else spec
    pool={}
    for entry in files:
        entry={"image":entry} if isinstance(entry,str) else entry
        name=entry.get("image",entry.get("file"))
        if not name or Path(name).name!=name or Path(name).suffix.lower() not in (".jpg",".jpeg",".png"):
            raise ValueError(f"Invalid file basename {name!r}")
        digits=re.search(r"(\d+)$",Path(name).stem)
        if "image_id" not in entry and not digits:
            raise ValueError(f"Missing COCO image_id for {name}")
        ident=int(entry["image_id"] if "image_id" in entry else digits[1])
        if ident in pool:
            raise ValueError(f"Duplicate ID: {ident}")
        pool[ident]=dict(image_id=ident,image=name,image_sha256=entry.get("image_sha256"),
                         prompt=PROMPT,conv_template="llava_llada")
    return pool


def prepare(args):
    archive=args.archive.resolve()
    out=args.out.resolve()
    if out==archive or out.is_relative_to(archive):
        raise ValueError("Use an independent run directory")
    images=args.images.resolve()
    e8=read(archive/"E8/panel.json")
    assert e8["prompt"]==PROMPT
    old,missing,comparison=old_paths(archive)
    frozen=read(archive/"BC0/bc0_frozen_panel.json")
    assert len(frozen)==72
    seals_e8={(r["image_id"],r["L"],r["S"]):r for r in frozen}
    native_path=archive/"E8/e8_length_generation.jsonl"
    seen=set()
    for p in rows(native_path):
        key=(p["image_id"],p["L"],p["S"])
        if key not in seals_e8:
            continue
        f=seals_e8[key]
        assert p["ids"]==f["native_ids"] and fingerprint(p["trace"])==f["trace_sha256"]
        assert p["geometry"]["image_sha256"]==f["image_sha256"]
        validate_path(p)
        seen.add(key)
        missing.append(dict(source="E8_BC0",image_id=p["image_id"],L=p["L"],B=p["B"],S=p["S"],nfe=p["nfe"],
            attention_per_head="MISSING",with_full_entropy_frames=0,
            without_virtual_frames=len(p["trace"]),full_logit_trajectory="MISSING"))
    assert len(seen)==72
    excluded={r["image_id"] for r in e8["panel"]}|{i for _,i,_ in old}
    for src in args.exclude:
        vals=read(src)
        if not isinstance(vals,list) or not all(type(v) is int for v in vals):
            raise ValueError("Each exclusion file must be a JSON list of integer COCO IDs")
        excluded.update(vals)
    pool=source_pool(args.image_pool)
    eligible=sorted(set(pool)-excluded)
    if len(eligible)<100:
        raise ValueError(f"Only {len(eligible)} eligible images. Supply a larger predeclared pool such as the random COCO500 seed42 list.")
    seed=PROTOCOL["main_cohort"]["selection_seed"]
    panel=[pool[i] for i in random.Random(seed).sample(eligible,100)]
    prior_image_digests={r["image_sha256"] for r in e8["panel"]}
    from PIL import Image
    for r in panel:
        with Image.open(images/r["image"]) as im:
            im.verify()
        computed=sha(images/r["image"])
        if r["image_sha256"] not in (None,computed) or computed in prior_image_digests:
            raise ValueError(f"Image hash or independent image check failed: {r['image']}")
        r["image_sha256"]=computed
    if len({p["image_sha256"] for p in panel})!=100:
        raise ValueError("Image bytes repeated")
    out.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(HERE/"protocol.json",out/"protocol.json")
    tasks=[]
    for config,(L,B,S,tau) in MATRIX.items():
        for r in panel:
            key=f'{config}__{r["image_id"]}'
            tasks.append(dict(path=key,config=config,L=L,B=B,S=S,tau=tau,image=r,reused=False))
    lock=read(REPO/"configs/lladav_research_weights.json")
    save(out/"model_revision.json",dict(revisions=lock["revisions"],environment=e8["environment"],
         source_lock=e8["source_lock"],tokenizer_sha256=e8["tokenizer_sha256"]))
    save(out/"manifest.json",dict(cohort="main100",archive=str(archive),images=str(images),panel_count=len(panel),
         panel=panel,tasks=tasks,protocol_sha256=sha(out/"protocol.json"),selection_seed=seed,
         image_pool_sha256=sha(args.image_pool),eligible_pool_size=len(eligible),excluded_image_ids=sorted(excluded),
         archive_plan_sha256=sha(archive/"E8/panel.json"),model_revision_sha256=sha(out/"model_revision.json"),
         code_commit=subprocess.check_output(["git","-C",str(REPO),"rev-parse","HEAD"],text=True).strip(),
         code_sha256={p.name:sha(p) for p in HERE.glob("*.py")}, required_added_paths=len(tasks)))
    save(out/"stage_status.json",dict(exp0="ARCHIVE_AUDITED",planned=len(tasks),reused=0,exp1="PENDING_USER_RUN",
                                    exp2="PENDING_OBSERVER_GATE",exp3="PENDING_METRICS"))
    table(out/"exp0_top1_parity.csv",comparison)
    table(out/"exp0_missing_metrics.csv",missing)
    save(out/"exp0_reusable_manifest.json",dict(historical_only=[v[1] for v in old.values()],main_formal=[],
         bc0=dict(paths=72,archive=str(native_path.relative_to(archive)),sha256=sha(native_path))))
    names={"E0":"../../reports/E0_FINAL_SUMMARY.md","PR1":"PR1/pr1_report.md","PR2":"PR2/pr2_report.md",
           "PR3":"PR3/pr3_report.md","PR6-R":"PR6-R/pr6_final_report.md","PR7-M":"PR7-M/pr7m_report.md",
           "E9-R":"E9-R/e9r_report.md","E11":"E11/e11_report.md","P5-V":"sources/p5v/analysis.json","BC0":"BC0/bc0_report.md",
           "E3":"e3/e3_manifest.json"}
    audit=["# EXP0 · 历史审计","","| 来源 | 状态 | 归档 SHA256 |","| --- | --- | --- |"]
    for stage,name in names.items():
        p=archive/name
        audit.append(f"| {stage} | {'有归档' if p.is_file() else 'MISSING'} | {sha(p) if p.is_file() else 'MISSING'} |")
    audit+=["","PR2 历史正式阈值为全窗口 τ0.90。按合法位置原生 Top-1 绝对概率筛选，空集时提交一个最高置信位置，并列取最小位置。",
            f"PR2–PR3 同图同长度有 {len(comparison)} 对，端点 IDs 一致 {sum(r['ids_equal'] for r in comparison)} 对，逐轮状态一致 {sum(r['trajectory_equal'] for r in comparison)} 对。",
            "BC0 旧 72 条的窗口/步数与正式四组不同。它们保留为独立历史证据，不混入 100 图分母。",
            "历史预测熵只复用完整词表计算的标量。重建 Attention 与缺少 logits 的分布变化标记缺测。",
            "P5-V/E3 仅在图像、原始状态、目标坐标和几何完全一致时可复用到新的视觉反事实。"]
    tpath=archive/"PR2/pr2_threshold_generation_results.csv"
    baseline=[]
    if tpath.is_file():
        with tpath.open(newline="",encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                if row.get("policy","threshold")!="threshold":
                    continue
                baseline.append({k:row.get(k) for k in ("image_id","L","nfe","length",
                         "R1_positive","R2_positive","R3_positive","fallback_rounds","semantic_redundancy")})
    table(out/"exp0_historical_threshold_outcomes.csv",baseline)
    (out/"exp0_history_audit.md").write_text("\n".join(audit)+"\n",encoding="utf-8")
    (out/"exp0_execution_plan.md").write_text("# 执行计划\n\n同一固定100图，四种配置分别保存、审阅和建模。先做各组 smoke，再由用户运行。旧24图只作历史参考。\n",encoding="utf-8")
    print(f"{len(panel)} images, {len(tasks)} formal paths in {len(MATRIX)} separate groups")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for arg in ("archive","out","image-pool","images"):
        p.add_argument("--"+arg,type=Path,required=True)
    p.add_argument("--exclude",type=Path,nargs="*",default=[])
    prepare(p.parse_args())
