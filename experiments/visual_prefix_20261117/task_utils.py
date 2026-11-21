"""Frozen official prompts; accuracy extraction is deferred, without model reruns."""
import json
import os
from pathlib import Path
from PIL import Image


def doc_to_visual(doc):
    return [Image.open(doc["image_path"]).convert("RGB")]


def doc_to_text(doc):
    return doc["frozen_prompt"]


def process_results(doc, results):
    return {"generation_records": {"pid": str(doc["pid"]), "response": results[0]}}


def aggregate(results, args):
    # No misleading accuracy=0 when the official extractor has not been run.
    p = Path(os.environ["VISUAL_PREFIX_OUT"])/"framework_generation_records.json"
    p.write_text(json.dumps(results, ensure_ascii=False, indent=2))
    return len(results)
