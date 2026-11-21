"""Freeze ScienceQA image questions or the official LLaVA-Bench source files."""
import argparse
import hashlib
import json
import random
import shutil
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_rows(path):
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def freeze_llava(source):
    questions = source_rows(source/"questions.jsonl")
    references = {str(r["question_id"]): r for r in source_rows(source/"answers_gpt4.jsonl")}
    contexts = {r["image"]: r for r in source_rows(source/"context.jsonl")}
    assert len(questions) == len({str(r["question_id"]) for r in questions}) == 60
    assert len({r["image"] for r in questions}) == 24
    for index, r in enumerate(questions):
        pid = str(r["question_id"])
        assert pid in references and r["image"] in contexts
        yield dict(pid=pid, index=index, task="llavabench", question=r["text"],
                   frozen_prompt=r["text"], prompt_suffix="", category=r["category"],
                   image_id=r["image"], image_source=str(source/"images"/r["image"]),
                   reference_answer=references[pid]["text"], answer=references[pid]["text"],
                   judge_context=contexts[r["image"]], choices=[], metadata=dict(category=r["category"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["scienceqa", "llavabench"], required=True)
    ap.add_argument("--revision", required=True, help="Exact40-character source commit")
    ap.add_argument("--source-root", help="Pinned LLaVA-Bench snapshot with official JSONLs and images/")
    ap.add_argument("--parquet", help="Optional pinned ScienceQA test parquet; avoids fetching unused train data")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if len(args.revision) != 40 or any(c not in "0123456789abcdef" for c in args.revision):
        raise ValueError("Use an exact source revision")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    (out/"images").mkdir()
    rows = []
    source_hashes = {}
    if args.task == "llavabench":
        if not args.source_root:
            raise ValueError("Provide the pinned official source snapshot")
        source = Path(args.source_root)
        from huggingface_hub import snapshot_download
        # local_files_only verifies that the supplied snapshot is actually the
        # requested revision; no independent metadata label on arbitrary files.
        pinned = Path(snapshot_download("liuhaotian/llava-bench-in-the-wild", repo_type="dataset",
                                      revision=args.revision, local_files_only=True))
        for name in ("questions.jsonl", "answers_gpt4.jsonl", "context.jsonl"):
            assert sha(source/name) == sha(pinned/name)
            source_hashes[name] = sha(source/name)
        copied = {}
        for row in freeze_llava(source):
            src = Path(row.pop("image_source"))
            assert sha(src) == sha(pinned/"images"/src.name)
            if src.name not in copied:
                dest = out/"images"/src.name
                shutil.copy2(src, dest)
                copied[src.name] = (str(dest.resolve()), sha(dest))
            row["image_path"], row["image_sha256"] = copied[src.name]
            rows.append(row)
    else:
        from datasets import load_dataset
        from lmms_eval.tasks.scienceqa import utils as official
        if args.parquet:
            from huggingface_hub import hf_hub_download
            pinned = Path(hf_hub_download("lmms-lab/ScienceQA", repo_type="dataset",
                filename="ScienceQA-FULL/test-00000-of-00001.parquet", revision=args.revision, local_files_only=True))
            assert sha(Path(args.parquet)) == sha(pinned)
            source_hashes["test_parquet"] = sha(pinned)
            dataset = load_dataset("parquet", data_files={"test": str(pinned)}, split="test")
        else:
            dataset = load_dataset("lmms-lab/ScienceQA", "ScienceQA-FULL", split="test", revision=args.revision)
        eligible = [i for i, r in enumerate(dataset) if r["image"] is not None]
        chosen = sorted(random.Random(0).sample(eligible, 500))
        source_hashes["official_prompt_source"] = sha(Path(official.__file__))
        for i in chosen:
            source = dataset[i]
            pid = str(source.get("id", i))
            assert pid.isdecimal()
            path = out/"images"/f"{pid}.png"
            source["image"].convert("RGB").save(path)
            prompt = official.sqa_doc_to_text(source, dict(format="default", pre_prompt="",
                post_prompt="\nExplain your reasoning, then end with a separate line 'Answer: X', where X is the option letter."))
            rows.append(dict(pid=pid, index=i, task="scienceqa", question=source["question"],
                choices=source["choices"], answer=official.sqa_doc_to_target(source),
                answer_index=source["answer"], hint=source.get("hint", ""),
                frozen_prompt=prompt, prompt_suffix=" /think", category="visual_science_reasoning",
                image_id=sha(path), image_path=str(path.resolve()), image_sha256=sha(path), metadata={}))
    assert len(rows) == len({r["pid"] for r in rows}) == (500 if args.task == "scienceqa" else 60)
    docs = out/"docs.jsonl"
    docs.write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in rows))
    (out/"manifest.json").write_text(json.dumps(dict(task=args.task, revision=args.revision,
        n=len(rows), unique_images=len({r["image_id"] for r in rows}), ids=[r["pid"] for r in rows],
        docs_sha256=sha(docs), source_sha256=source_hashes, evaluation_deferred=True), indent=2))


if __name__ == "__main__":
    main()
