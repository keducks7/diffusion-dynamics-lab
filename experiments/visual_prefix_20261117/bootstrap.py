"""Finish CPU preparation and leave model work to the unique GPU2 queue."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

W = Path("/root/likeda/visual_prefix_20261117")
try:
    while not (W/"environment_installed.json").exists():
        start = json.loads((W/"environment_setup_v4_start.json").read_text())
        p = Path(f"/proc/{start['pid']}/cmdline")
        if not p.exists() or "setup_environment.py" not in p.read_bytes().decode(errors="replace"):
            raise RuntimeError("CPU package setup stopped; inspect preserved log")
        time.sleep(5)
    subprocess.run([sys.executable, str(W/"cpu_framework_check.py")], check=True)
    subprocess.run([sys.executable, str(W/"prepare_inputs.py")], check=True)
except Exception as exc:
    (W/"bootstrap_error.json").write_text(json.dumps(dict(error=repr(exc), traceback=traceback.format_exc()), indent=2))
    raise
