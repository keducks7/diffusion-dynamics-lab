"""Create an isolated harness environment, sharing fixed model packages read-only."""
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

R = Path("/root/likeda")
W = R/"visual_prefix_20261117"
env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONHOME=str(R/"portable_python310"),
           PIP_CACHE_DIR=str(W/"cache/pip"), TMPDIR=str(W/"cache/tmp"),
           PYTHONPYCACHEPREFIX=str(W/"cache/pycache"), HF_HOME=str(W/"cache/huggingface"))
for path in (W/"cache/pip", W/"cache/tmp", W/"cache/pycache", W/"deps"):
    path.mkdir(parents=True, exist_ok=True)
venv = R/".envs/visual_prefix"
if not venv.exists():
    subprocess.run([str(R/"portable_python310/bin/python3.10"), "-m", "venv", "--without-pip", str(venv)], env=env, check=True)
site = venv/"lib/python3.10/site-packages"
site.mkdir(parents=True, exist_ok=True)
(site/"model_and_harness.pth").write_text(
    f"import sys; sys.path.insert(0, {str(W/'deps')!r}); sys.path.insert(0, {str(W/'framework/lmms-eval-0.3.3')!r}); sys.path.append({str(R/'.envs/lladav_packages')!r})\n")
python = str(venv/"bin/python")
pip = [python, "-m", "pip", "install", "--disable-pip-version-check", "--retries", "2", "--timeout", "30",
       "--index-url", "https://pypi.org/simple"]
framework = W/"framework/lmms-eval-0.3.3"
if not framework.exists():
    with zipfile.ZipFile(W/"lmms_eval_v033.zip") as archive:
        archive.extractall(W/"framework")
assert (framework/"lmms_eval/evaluator.py").exists()
subprocess.run(pip+[
    "datasets==3.6.0", "pandas==2.2.3", "evaluate==0.4.3", "loguru==0.7.3",
    "sqlitedict==2.1.0", "sacrebleu==2.4.3", "tenacity==9.0.0", "pytablewriter==1.2.1",
    "hf-transfer==0.1.9", "rich==13.9.4", "wandb==0.19.2", "huggingface-hub==0.27.1", "openai==1.59.9"
], env=env, check=True)
subprocess.run([python, "-c", "import torch,transformers; assert torch.__version__.startswith('2.4.1'); assert transformers.__version__=='4.39.3'; print(torch.__version__,transformers.__version__)"], env=env, check=True)
(W/"environment_installed.json").write_text(json.dumps(dict(python=python, model_environment_unchanged=True,
    torch="2.4.1", transformers="4.39.3", framework="lmms-eval==0.3.3", GPU_model_calls=0), indent=2))
