from pathlib import Path
from hashlib import sha256
import json
import torch
from replay_r2 import replay

BASE=Path(__file__).resolve().parent
OUT=BASE/"run"

@torch.inference_mode()
def main():
    OUT.mkdir(exist_ok=False)
    f=BASE/"r2_full_panel.json"
    plan=json.loads(f.read_bytes())
    assert sha256(f.read_bytes()).hexdigest()==json.loads((BASE/"r2_full_panel_seal.json").read_text())["sha256"]
    assert len(plan["cases"])==2 and len(plan["states"])==8
    old=BASE.parent/"postcommit_remask_pr1_20261130_attention_retry"
    assert json.loads((old/"launcher_state.json").read_bytes())["stage"]=="complete"
    torch.set_num_threads(2)
    replay(BASE,OUT,plan,old/"run")
    (OUT/"complete.json").write_text((OUT/"attention_complete.json").read_text())

if __name__=="__main__":
    main()
