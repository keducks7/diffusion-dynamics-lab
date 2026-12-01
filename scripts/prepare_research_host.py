#!/usr/bin/env python3
"""Verify pinned LLaDA-V files and prepare an isolated CPU-checked launch profile."""
import argparse
from hashlib import sha256 as _sha256
import json
import os
from pathlib import Path
from shlex import quote
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
LANGUAGE = "LLaDA-V"
VISION = "siglip2-so400m-patch14-384"


def sha256(path):
    digest = _sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def check_cpu(view, vision):
    import inspect

    import torch
    import torchvision
    import transformers
    from tokenizers import __version__ as tokenizers_version
    from transformers import AutoConfig, AutoTokenizer
    from llava.model.builder import load_pretrained_model
    from llava.model.language_model import llava_llada, modeling_llada
    from llava.model.multimodal_encoder.siglip_encoder import SigLipVisionTower

    versions = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "torchvision": torchvision.__version__,
        "transformers": transformers.__version__,
        "tokenizers": tokenizers_version,
    }
    if sys.version_info[:2] != (3, 10) or (
        versions["torch"], versions["cuda_build"], versions["transformers"], versions["tokenizers"]
    ) != ("2.4.1+cu121", "12.1", "4.39.3", "0.15.2"):
        raise RuntimeError(f"Unexpected runtime versions: {versions}")
    if torch.cuda.device_count() != 0:
        raise RuntimeError("The CPU check requires an empty CUDA_VISIBLE_DEVICES")

    config = AutoConfig.from_pretrained(view, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(view, local_files_only=True)
    special = {name: tokenizer.convert_ids_to_tokens(index) for name, index in (
        ("mask_126336", 126336), ("eot_126348", 126348), ("eos_126081", 126081)
    )}
    if tokenizer.convert_tokens_to_ids("<|eot_id|>") != 126348 or len(tokenizer) != 126349:
        raise RuntimeError("Unexpected LLaDA-V tokenizer")
    if Path(config.mm_vision_tower) != vision or not (vision / "preprocessor_config.json").is_file():
        raise RuntimeError("The model view is missing the verified local vision tower")

    sources = {}
    for module, expected in (
        (modeling_llada, "2809538f1c01d977f6819bbebc847d1b2a217c37b68fcbf034a184e903f48f3b"),
        (llava_llada, "f7b61e5f741637b455efc8f411431a007043e2b7a70b59ca2a4e169d46f66384"),
    ):
        source = Path(inspect.getfile(module)).resolve()
        actual = sha256(source)
        if actual != expected or not source.is_relative_to(REPO / "runtime/lladav/train"):
            raise RuntimeError(f"Unexpected LLaDA-V runtime source: {source}")
        sources[module.__name__] = {"path": str(source), "sha256": actual}

    # Exercise imports for the latest experiments without constructing model weights.
    import ebr_runtime
    import lens
    import replay
    import replay_r2
    import worker_capture

    modules = (load_pretrained_model, SigLipVisionTower, ebr_runtime, lens, replay, replay_r2, worker_capture)
    print(json.dumps({
        "versions": versions, "runtime_sources": sources, "tokenizer_length": len(tokenizer),
        "special_tokens": special, "vision_tower": str(vision), "model_type": config.model_type,
        "imports": [module.__name__ for module in modules],
        "generation_forwards": 0, "gpu_validation_performed": False,
    }))


def prepare(args):
    root = args.root.resolve(strict=True)
    output = args.output.absolute()
    paths = [REPO, output.resolve(), args.language_model.resolve(), args.vision_model.resolve()]
    paths.extend(path.resolve() for path in args.packages)
    if not all(path.is_relative_to(root) for path in paths):
        raise ValueError("Keep the checkout, model directories, packages, and output inside --root")
    revision = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    if subprocess.check_output(["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no"], text=True):
        raise ValueError("The checkout has modified tracked files")

    lock = REPO / "configs/lladav_research_weights.json"
    model_inputs = {LANGUAGE: args.language_model.resolve(strict=True), VISION: args.vision_model.resolve(strict=True)}
    spec = json.loads(lock.read_text())
    output.mkdir(parents=True, exist_ok=False)
    view = output / "paper_model"
    view.mkdir()
    verified = []
    for row in spec["files"]:
        name, model = row["name"], row["model"]
        if Path(name).name != name:
            raise ValueError(f"Unexpected model filename: {name}")
        source = model_inputs[model] / name
        resolved = source.resolve(strict=True)
        if not resolved.is_relative_to(root) or resolved.stat().st_size != row["size"] or sha256(resolved) != row["sha256"]:
            raise ValueError(f"Model file differs from the pinned manifest: {source}")
        verified.append({**row, "path": str(source), "resolved": str(resolved)})
        if model == LANGUAGE and name != "config.json":
            (view / name).symlink_to(resolved)

    vision = model_inputs[VISION]
    model_config = json.loads((model_inputs[LANGUAGE] / "config.json").read_text())
    model_config["mm_vision_tower"] = str(vision)
    config = view / "config.json"
    write_json(config, model_config)
    write_json(output / "weight_verification.json", {
        "verified": verified, "revisions": spec["revisions"], "manifest_sha256": sha256(lock),
        "model_view": str(view), "model_view_config_sha256": sha256(config),
    })

    study = REPO / "experiments/postcommit_remask_20261118"
    env = {
        "PYTHONPATH": os.pathsep.join(map(str, (*args.packages, REPO, study / "shared", study / "E8",
            study / "PR1", study, study / "e3", study / "sources/p5v", REPO / "runtime/lladav/train",
            REPO / "eval", REPO / "experiments/p4", REPO / "experiments/p5l"))),
        "DIFFUSION_LAB_LLADAV_TRAIN": str(REPO / "runtime/lladav/train"),
        "DYNAMICS_MODEL_VIEW": str(view),
        "PR0_TOKENIZER_PATH": str(view / "tokenizer.json"),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_OFFLINE": "1",
        "LLADA_CONF_GEN_ONLY": "1",
        "WANDB_MODE": "disabled",
    }
    for name in ("TMPDIR", "HF_HOME", "HF_MODULES_CACHE", "TORCH_HOME", "XDG_CACHE_HOME"):
        path = output / "cache" / name.lower()
        path.mkdir(parents=True)
        env[name] = str(path)
    # Keep the venv entry path. Resolving its executable symlink would bypass the venv.
    executable = args.python.absolute()
    profile = output / "python_lladav.sh"
    exports = "\n".join(f"export {key}={quote(value)}" for key, value in env.items())
    profile.write_text(f'#!/bin/sh\nunset PYTHONHOME\n{exports}\nexec {quote(str(executable))} -B "$@"\n')
    profile.chmod(0o755)
    with (output / "cpu_probe.log").open("w") as diagnostics:
        probe = subprocess.run(
            [str(profile), str(Path(__file__).resolve()), "--cpu-probe", str(view), str(vision)],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, check=True, text=True,
            stdout=subprocess.PIPE, stderr=diagnostics,
        )
    cpu = json.loads(probe.stdout.splitlines()[-1])
    receipt = {
        "status": "CPU_READY", "commit": revision, "python": str(executable),
        "packages": list(map(str, args.packages)), "verified_model_files": len(verified),
        "model_revisions": spec["revisions"], "profile": str(profile), "checkout": str(REPO), **cpu,
    }
    write_json(output / "cpu_ready.json", receipt)
    print(json.dumps(receipt))


def main():
    if sys.argv[1:2] == ["--cpu-probe"]:
        check_cpu(*map(Path, sys.argv[2:]))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New directory for the model view and report")
    parser.add_argument("--python", type=Path, required=True, help="Existing LLaDA-V Python 3.10 interpreter")
    parser.add_argument("--packages", type=Path, action="append", default=[], help="Optional dependency overlay")
    parser.add_argument("--language-model", type=Path, required=True)
    parser.add_argument("--vision-model", type=Path, required=True)
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
