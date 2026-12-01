"""Build portable PR0 tables while retaining exact full evidence at its source."""
import csv
import hashlib
import json
from pathlib import Path
import time

ROOT=Path(__file__).resolve().parent
EXPORT=ROOT/"export"
FULL_VISUAL="pr0_visual_attention_metrics.csv"
HEAD_COLUMNS={"head_mass","valid_heads","per_head_conditional_entropy","per_head_conditional_top8_mass"}


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for buffer in iter(lambda: f.read(2**20),b""):
            h.update(buffer)
    return h.hexdigest()


def main():
    while not (ROOT/"complete.txt").exists():
        if "Traceback" in (ROOT/"analysis.log").read_text():
            raise RuntimeError("PR0 analysis failed; keep the export incomplete")
        time.sleep(8)
    EXPORT.mkdir(exist_ok=False)
    sources={name:d for d,name in (line.split() for line in (ROOT/"deliverable_sha256.txt").read_text().splitlines())}
    for name in sources:
        if name not in (FULL_VISUAL,"pr0_manifest.json","pr0_report.md"):
            (EXPORT/name).symlink_to(ROOT/name)
    rows=0
    with (ROOT/FULL_VISUAL).open() as f, (EXPORT/FULL_VISUAL).open("x",newline="") as g:
        reader=csv.DictReader(f)
        fields=[f for f in reader.fieldnames if f not in HEAD_COLUMNS]
        fields.extend(("head_count","stable_head_count"))
        writer=csv.DictWriter(g,fieldnames=fields,extrasaction="ignore")
        writer.writeheader()
        for row in reader:
            valid=json.loads(row["valid_heads"])
            row["head_count"]=len(valid)
            row["stable_head_count"]=sum(valid)
            writer.writerow(row)
            rows+=1
    m=json.loads((ROOT/"pr0_manifest.json").read_text())
    m["artifact_sources"]=dict(remote_analysis=str(ROOT),remote_capture=str(ROOT.parent/"run"),
        full_headwise_metrics=str(ROOT/FULL_VISUAL),full_headwise_csv_sha256=sources[FULL_VISUAL],
        portable_visual_attention_rows=rows,table_export="All masked queries and layers. Head-level arrays remain in the full evidence; per-head means and head counts are exported.",
        original_report_sha256=sources["pr0_report.md"])
    (EXPORT/"pr0_manifest.json").write_text(json.dumps(m,ensure_ascii=False,allow_nan=False,indent=2)+"\n")
    s=(ROOT/"pr0_report.md").read_text()
    s+="\n## 读数归档\n\n"
    s+=f"便携版视觉 Attention 表保留全部 {rows:,} 条 MASK Query × 层记录、逐 Head 计算后的总量/条件熵/Top-8 均值，以及有效 Head 数。逐 Head 数组和原始隐藏状态可按清单定位到 22986 的完整证据。 [归档清单](pr0_manifest.json)\n"
    (EXPORT/"pr0_report.md").write_text(s)
    checks=[]
    for name in sources:
        h=digest(EXPORT/name) if not (EXPORT/name).is_symlink() else sources[name]
        checks.append(f"{h}  {name}")
    (EXPORT/"deliverable_sha256.txt").write_text("\n".join(checks)+"\n")
    for name in ("source_sha256.txt","complete.txt","analysis.log"):
        (EXPORT/name).symlink_to(ROOT/name)


if __name__=="__main__":
    main()
