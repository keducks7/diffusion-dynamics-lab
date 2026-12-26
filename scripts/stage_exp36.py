"""Prepare the historical EXP36 directory layout on a single offline host."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

REPO = Path(__file__).resolve().parents[1]
REPORTS = REPO / "reports"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def link(path, source):
    source = source.resolve(strict=True)
    if path.exists() or path.is_symlink():
        if path.resolve() != source:
            raise FileExistsError(f"Existing path points elsewhere: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.symlink_to(source)


def prepare(root):
    root = root.resolve()
    if root == REPO or REPO in root.parents:
        raise ValueError("Choose a working directory outside the Git checkout.")
    data = root / "EXP36"
    panel = json.loads((data / "panel.json").read_text())
    frozen = json.loads((REPORTS / "EXP36/input_sha256.json").read_text())
    for name, expected in frozen.items():
        if digest(root / name) != expected:
            raise ValueError(f"Input SHA mismatch: {name}")
    archive = root / "EXP25-B/evidence/native_archive"
    coco = root / "EXP24/EXP-B-Frozen-COCO500"
    for image in panel["images"]:
        i = image["image_id"]
        if digest(coco / "images" / f"COCO_val2014_{i:012d}.jpg") != image["image_sha"]:
            raise ValueError(f"Image SHA mismatch: {i}")
        if not image["historic"] and digest(archive / "paths/C6" / f"{i}.json.gz") != image["archive_sha"]:
            raise ValueError(f"Trajectory SHA mismatch: {i}")

    link(root / "checkout", REPO)
    link(root / "EXP24/images", coco / "images")
    link(root / "EXP24/sample_manifest.json", coco / "sample_manifest.json")
    link(root / "EXP24/paths", archive / "paths")
    link(root / "EXP24/C6_history.json.gz", archive / "C6_history.json.gz")
    for filename, source in [
        ("gpu_worker.py", "EXP27/gpu_worker.py"),
        ("spatial_grid.py", "EXP26/spatial_grid.py"),
        ("spatial_probe.py", "EXP26/spatial_probe.py"),
    ]:
        link(root / "exp25to28_run" / filename, REPORTS / source)
    # The workers locate their sealed inputs relative to __file__. Copying the
    # code here preserves that convention without touching the source checkout.
    for group in ("EXP12", "EXP24", "EXP25-B", "EXP34-B", "EXP35", "EXP36"):
        dest = root / group
        dest.mkdir(exist_ok=True)
        for src in (REPORTS / group).iterdir():
            if src.suffix not in {".py", ".sh"} and src.name != "heads_frozen.json":
                continue
            path = dest / src.name
            if path.exists() or path.is_symlink():
                if digest(path) != digest(src):
                    raise FileExistsError(f"Conflicting local file: {path}")
            else:
                shutil.copy2(src, path)
    (root / "gpu_locks").mkdir(exist_ok=True)
    print(f"Verified {len(panel['images'])} images and the frozen EXP36 inputs at {root}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path, help="Directory containing the private replay inputs")
    prepare(parser.parse_args().workspace)
