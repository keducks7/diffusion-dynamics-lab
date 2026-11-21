"""Freeze all official testmini IDs, images and upstream zero-shot CoT prompts."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--revision", required=True, help="Exact HF dataset commit, never an unpinned branch")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if len(args.revision) != 40 or any(c not in "0123456789abcdef" for c in args.revision):
        raise ValueError("Pass a 40-character dataset revision")
    from datasets import load_dataset
    from lmms_eval.tasks.mathvista import utils as official
    dataset = load_dataset("AI4Math/MathVista", split="testmini", revision=args.revision)
    assert len(dataset) == 1000
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    (out/"images").mkdir()
    rows = []
    for index, source in enumerate(dataset):
        doc = {k: v for k, v in source.items() if k not in ("image", "decoded_image")}
        pid = str(source["pid"])
        assert pid.isdecimal()
        image = official.mathvista_doc_to_visual(source)[0]
        path = out/"images"/f"{pid}.png"
        image.save(path)
        doc.update(index=index, pid=pid, image_path=str(path.resolve()),
                   image_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                   frozen_prompt=official.mathvista_doc_to_text(source, dict(
                       shot_type="reason-first", shot=0, use_caption=False, use_ocr=False)))
        rows.append(doc)
    assert len({r["pid"] for r in rows}) == 1000
    docs = out/"docs.jsonl"
    docs.write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in rows))
    official_dir = Path(official.__file__).parent
    hashes = {}
    (out/"official_source").mkdir()
    for name in ("utils.py", "mathvista_evals.py", "mathvista.yaml"):
        p = official_dir/name
        hashes[name] = hashlib.sha256(p.read_bytes()).hexdigest()
        shutil.copy2(p, out/"official_source"/name)
    (out/"manifest.json").write_text(json.dumps(dict(dataset="AI4Math/MathVista", revision=args.revision,
        split="testmini", n=1000, ids=[r["pid"] for r in rows],
        docs_sha256=hashlib.sha256(docs.read_bytes()).hexdigest(), official_source_sha256=hashes), indent=2))


if __name__ == "__main__":
    main()
