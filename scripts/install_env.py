#!/usr/bin/env python3
"""Install the lab's inference profiles into separate Python 3.10 environments."""

import argparse
from dataclasses import dataclass
import fcntl
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
LMMS_URL = "https://github.com/EvolvingLMMs-Lab/lmms-eval.git"
LMMS_REVISION = "514082ea326d903f7dfed9ec04bdbc70b7018015"  # v0.3.3


@dataclass(frozen=True)
class Profile:
    directory: str
    torch: str
    torchvision: str
    cuda_wheel: str
    transformers: str
    hub: str
    files: tuple[str, ...]


PROFILES = {
    "lladav": Profile("lladav", "2.4.1", "0.19.1", "cu121", "4.39.3", "0.36.2", ("lladav",)),
    "visual": Profile("visual_prefix", "2.4.1", "0.19.1", "cu121", "4.39.3", "0.27.1", ("lladav", "visual")),
    "mini21": Profile("mini21", "2.8.0", "0.23.0", "cu128", "5.0.0", "1.33.0", ("mini",)),
    "mini20": Profile("mini20", "2.8.0", "0.23.0", "cu128", "4.57.1", "0.36.2", ("mini",)),
}

# The check deliberately imports the same model and harness entry points as the
# runners, without constructing a model, initializing CUDA, or making API calls.
CHECK = """
import json
import sys
from importlib.metadata import version
from pathlib import Path

import torch
import torchvision
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
import accelerate
import safetensors
import sentencepiece
import tokenizers

profile, expected_torch, expected_tv, expected_tf, expected_hub, cuda, repo = sys.argv[1:]
for name, wanted in [('torch', expected_torch), ('torchvision', expected_tv),
                     ('transformers', expected_tf), ('huggingface-hub', expected_hub)]:
    actual = version(name)
    assert actual == wanted, f'{name}: {actual} != {wanted}'
assert torch.version.cuda == (cuda or None), (torch.version.cuda, cuda)
if profile in ('lladav', 'visual'):
    from llava.model.builder import load_pretrained_model
    from llava.model.language_model.llava_llada import LlavaLLaDAModelLM
    import repeat_metrics
    assert Path(repeat_metrics.__file__).resolve() == Path(repo) / 'eval/repeat_metrics.py'
    assert Path(sys.modules['llava'].__file__).resolve().is_relative_to(
        Path(repo) / 'runtime/lladav/train'
    )
if profile == 'visual':
    from lmms_eval import evaluator
    from lmms_eval.tasks import TaskManager
    from lmms_eval.tasks.scienceqa.utils import sqa_doc_to_text
    from lmms_eval.tasks.mathvista.utils import mathvista_doc_to_text

print(json.dumps(dict(python=sys.version.split()[0], torch=version('torch'),
    torchvision=version('torchvision'), transformers=version('transformers'),
    huggingface_hub=version('huggingface-hub'), cuda_build=torch.version.cuda)))
"""


def run(*args, capture=False, quiet=False):
    if not quiet:
        display = [str(arg) for arg in args]
        if "--index-url" in display:
            index = display.index("--index-url") + 1
            display[index] = urlsplit(display[index]).hostname or "<package index>"
        print("+", shlex.join(display), flush=True)
    return subprocess.check_output(args, text=True).strip() if capture else subprocess.run(args, check=True)


def has_nvidia():
    smi = shutil.which("nvidia-smi")
    if not smi:
        return False
    try:
        return subprocess.run([smi, "-L"], stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL, timeout=5).returncode == 0
    except subprocess.TimeoutExpired:
        return False


def get_backend(device, system, machine):
    linux_x86 = system == "Linux" and machine == "x86_64"
    if not linux_x86 and not (system == "Darwin" and machine == "arm64"):
        raise ValueError("Supported platforms: Linux x86_64 and macOS Apple Silicon.")
    if device == "auto":
        return "cuda" if linux_x86 and has_nvidia() else "cpu"
    if device == "cuda" and not linux_x86:
        raise ValueError("The pinned CUDA wheel set requires Linux x86_64.")
    return device


def wheel_plan(profile, device, system):
    wheel = profile.cuda_wheel if device == "cuda" else "cpu"
    if system == "Darwin":
        return None, "", ""
    cuda = {"cu121": "12.1", "cu128": "12.8"}.get(wheel, "")
    return f"https://download.pytorch.org/whl/{wheel}", "+" + wheel, cuda


def clean_subprocess_environment():
    # An active parent venv or an unrelated pip target should not redirect
    # installations. Leave proxy settings and certificate configuration intact.
    for key in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV", "PIP_TARGET", "PIP_PREFIX",
                "PIP_USER", "PIP_EXTRA_INDEX_URL", "PIP_FIND_LINKS", "PIP_CONSTRAINT",
                "PIP_BUILD_CONSTRAINT", "PIP_REQUIRE_VIRTUALENV", "PIP_NO_INDEX"):
        os.environ.pop(key, None)
    os.environ.update(PYTHONNOUSERSITE="1", PIP_CONFIG_FILE=os.devnull,
                      PIP_DISABLE_PIP_VERSION_CHECK="1", PIP_NO_INPUT="1",
                      CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1", WANDB_MODE="disabled")


def resolve_python(explicit):
    command = explicit or (sys.executable if sys.version_info[:2] == (3, 10)
                           else shutil.which("python3.10"))
    if not command or not shutil.which(command):
        raise ValueError("Python 3.10 with venv is required. Pass its path with --python.")
    version = run(command, "-I", "-c",
                  "import sys, venv, ensurepip; print(sys.version.split()[0])",
                  capture=True, quiet=True)
    if not version.startswith("3.10."):
        raise ValueError(f"Expected Python 3.10, got {version} from {command}.")
    return str(Path(shutil.which(command)).absolute())


def write_atomic(path, data):
    partial = path.with_name(path.name + ".tmp")
    partial.write_text(data, encoding="utf-8")
    partial.replace(path)


def install_framework(venv):
    checkout = venv / "sources/lmms-eval"
    checkout.mkdir(parents=True, exist_ok=True)
    if not (checkout / ".git").exists():
        run("git", "init", "-q", str(checkout))
    head = subprocess.run(["git", "-C", str(checkout), "rev-parse", "--verify", "HEAD"],
                          text=True, capture_output=True)
    if head.returncode:
        run("git", "-C", str(checkout), "fetch", "--depth", "1", LMMS_URL, LMMS_REVISION)
        run("git", "-C", str(checkout), "checkout", "-q", "--detach", "FETCH_HEAD")
    if run("git", "-C", str(checkout), "rev-parse", "HEAD", capture=True) != LMMS_REVISION:
        raise ValueError(f"Unexpected lmms-eval checkout at {checkout}. Use another --env-root.")
    if run("git", "-C", str(checkout), "status", "--porcelain", "--untracked-files=no", capture=True):
        raise ValueError(f"lmms-eval source has local changes at {checkout}. Use another --env-root.")
    return checkout


def install(name, profile, index, suffix, cuda, pypi, env_root, base_python):
    venv = env_root / profile.directory
    python = venv / "bin/python"
    marker = venv / ".diffusion-lab-profile.json"
    identity = dict(profile=name, torch=profile.torch + suffix, python=base_python)
    with (env_root / f".install-{profile.directory}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if venv.exists() or venv.is_symlink():
            if venv.is_symlink() or not marker.is_file() or json.loads(marker.read_text()) != identity:
                raise ValueError(f"{venv} is an existing or incompatible environment. Use another --env-root.")
        else:
            venv.mkdir()
            write_atomic(marker, json.dumps(identity, indent=2) + "\n")

        receipt = venv / "install.json"
        receipt.unlink(missing_ok=True)
        if not python.is_file():
            run(base_python, "-I", "-m", "venv", str(venv))
        # Repair a venv interrupted between creating bin/python and installing pip.
        if subprocess.run([python, "-I", "-m", "pip", "--version"],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode:
            run(str(python), "-I", "-m", "ensurepip", "--upgrade")
        pip = (str(python), "-I", "-m", "pip")
        install_base = (*pip, "install", "--retries", "2", "--timeout", "30")
        run(*install_base, "--index-url", pypi, "pip==25.3")
        pip_install = (*install_base, "--resume-retries", "3")
        torch_specs = (f"torch=={profile.torch}{suffix}", f"torchvision=={profile.torchvision}{suffix}")
        requirement_files = [str(ROOT / f"requirements/{group}.txt") for group in profile.files]
        if index:
            run(*pip_install, "--index-url", index, *torch_specs)
        reqs = [arg for path in requirement_files for arg in ("-r", path)]
        run(*pip_install, "--index-url", pypi, *torch_specs,
            f"huggingface-hub=={profile.hub}", f"transformers=={profile.transformers}", *reqs)

        paths = []
        if name in ("lladav", "visual"):
            paths += [ROOT / "runtime/lladav/train", ROOT / "eval"]
        if name == "visual":
            paths.append(install_framework(venv))
        if paths:
            site = Path(run(str(python), "-I", "-c", "import site; print(site.getsitepackages()[0])",
                            capture=True))
            write_atomic(site / "diffusion_dynamics_lab.pth", "".join(f"{p}\n" for p in paths))

        run(*pip, "check")
        info = json.loads(run(str(python), "-I", "-c", CHECK, name, profile.torch + suffix,
                              profile.torchvision + suffix, profile.transformers, profile.hub,
                              cuda, str(ROOT), capture=True, quiet=True).splitlines()[-1])
        freeze = run(*pip, "freeze", capture=True)
        write_atomic(venv / "pip-freeze.txt", freeze + "\n")
        info.update(profile=name, interpreter=str(python), torch_wheel_host=urlsplit(index or pypi).hostname,
                    lmms_eval_revision=LMMS_REVISION if name == "visual" else None,
                    verification="dependency and import checks; no model loading or GPU calls")
        write_atomic(receipt, json.dumps(info, indent=2) + "\n")
        print(f"Ready: {python}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", nargs="?", choices=[*PROFILES, "all"], default="lladav")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--python", help="Python 3.10 executable (default: python3.10 on PATH)")
    parser.add_argument("--env-root", type=Path, default=ROOT / ".envs")
    parser.add_argument("--pypi-index", default=os.environ.get("PIP_INDEX_URL") or "https://pypi.org/simple")
    parser.add_argument("--dry-run", action="store_true", help="Show selected wheel sets without installing")
    args = parser.parse_args()
    try:
        system = platform.system()
        device = get_backend(args.device, system, platform.machine())
        env_root = args.env_root.expanduser().resolve()
        selected = list(PROFILES) if args.profile == "all" else [args.profile]
        plans = [(name, PROFILES[name], *wheel_plan(PROFILES[name], device, system)) for name in selected]
        for name, profile, index, suffix, _ in plans:
            print(f"{name}: {env_root / profile.directory} | torch {profile.torch}{suffix} | "
                  f"transformers {profile.transformers} | {index or 'PyPI'}", flush=True)
        if args.dry_run:
            return
        if "visual" in selected and not shutil.which("git"):
            raise ValueError("Git is required to fetch the pinned lmms-eval source for the visual profile.")
        clean_subprocess_environment()
        base_python = resolve_python(args.python)
        env_root.mkdir(parents=True, exist_ok=True)
        for name, profile, index, suffix, cuda in plans:
            install(name, profile, index, suffix, cuda, args.pypi_index, env_root, base_python)
    except subprocess.CalledProcessError as exc:
        parser.exit(1, f"Installation command failed (exit {exc.returncode}). See the output above.\n")
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Installation failed: {exc}\n")


if __name__ == "__main__":
    main()
