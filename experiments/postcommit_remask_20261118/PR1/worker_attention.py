"""PR1 fixed budget orchestration, with separate Logit Lens and SDPA evidence."""
from pathlib import Path
import hashlib
import json
import os
import traceback

import torch
from replay import replay

BASE=Path(__file__).resolve().parent
OUT=BASE/"run"


@torch.inference_mode()
def main():
    OUT.mkdir(exist_ok=False)
    f=BASE/"frozen_panel.json"
    def sha(f):
        return hashlib.sha256(f.read_bytes()).hexdigest()
    plan=json.loads(f.read_text())
    jobs=json.loads((BASE/"lens_jobs.json").read_text())
    assert sha(f)==jobs["plan_sha256"]==json.loads((BASE/"frozen_panel_seal.json").read_text())["sha256"]
    files=json.loads((BASE/"hidden_receipt.json").read_text())
    assert sha(BASE/"hidden_subset.npz")==files["sha256"]
    assert len(plan["states"])<=24 and len(plan["images"])<=6
    torch.set_num_threads(2)
    gpu=dict(uuid=os.environ["CUDA_VISIBLE_DEVICES"],device=torch.cuda.get_device_name())
    archive=BASE.parent/"postcommit_remask_pr1_20261130/run/lens.json"
    assert sha(archive)=="4ff5bf6606690810ca0e31d59a22995cd2400ecf7abfe16288a2c341ae46599b"
    assert json.loads(archive.read_bytes())["audit"]["status"]=="COMPLETE"
    (OUT/"lens.json").write_bytes(archive.read_bytes())
    replay(BASE,OUT,plan)
    (OUT/"complete.json").write_text(json.dumps(dict(
        attention=json.loads((OUT/"attention_complete.json").read_bytes()),gpu=gpu,remasking=False,
        new_full_generation_paths=0),indent=2)+"\n")

if __name__=="__main__":
    try:
        main()
    except Exception as e:
        if OUT.exists():
            (OUT/"failed.json").write_text(json.dumps(dict(reason=repr(e),traceback=traceback.format_exc()),indent=2)+"\n")
        raise
