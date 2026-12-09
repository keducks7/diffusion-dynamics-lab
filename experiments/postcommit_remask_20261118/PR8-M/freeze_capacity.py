from hashlib import sha256
import json
from pathlib import Path
import re

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
priors=["sources/images/images100.json","sources/coco500/L128_Vanilla.jsonl","e1_coco500_taxonomy.csv",
        "e1_cases.jsonl","E8/panel.json","L0/l0_visual_fact_inventory.jsonl","PR0/plan.json",
        "PR7-M/pr7m_frozen_image_panel.json","ST0/selection.json"]
facts=json.loads((HERE/"image_facts.json").read_text())
arch={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in priors}
images=[]
for i,f in facts.items():
    for p in priors:
        assert not re.search(r"(?<![0-9])0*"+i+r"(?![0-9])",(ROOT/p).read_text()),(p,i)
    name=f"{int(i):012d}.jpg"
    images.append(dict(image_id=int(i),image=name,image_sha256=sha256((HERE/"images"/name).read_bytes()).hexdigest(),
                       source="https://s3.amazonaws.com/images.cocodataset.org/val2017/"+name,
                       annotator="assistant, image-only before any PR8-M inference",**f,
                       prompt="Please describe the image in detail.",conv_template="llava_llada"))
old=json.loads((ROOT/"PR6/run_plan.json").read_text())
plan={k:old[k] for k in ("environment","source_lock","tokenizer_sha256","seed")}
plan.update(images=images,exclusion_archives_sha256=arch,
            selection_rule="Four clear images, one indoor kitchen, bathroom, domestic animals, outdoor sports; exclude prior COCO IDs. Freeze image-only facts before inference.",
            configs={"A2":[128,32],"A3":[256,64],"A5":[128,128],"A6":[256,256],"A1":[64,16],"A4":[64,64]},
            initial_priority=["A2","A3","A5","A6"],initial_paths=16,configured_paths=24)
target=HERE/"pr8m_independent_panel.json"
target.write_text(json.dumps(plan,ensure_ascii=False,indent=2)+"\n")
target.with_suffix(".sha256").write_text(sha256(target.read_bytes()).hexdigest()+"\n")
