"""Explicitly gated, three-image fixed-state sensitivity without decoding."""
import argparse
from pathlib import Path
import sys
import tempfile
import time

import torch
from PIL import Image

from generate import Admission, measurement, setup
from observe import js_log
from records import MASK, STUDY, append, fingerprint, read, save, sha, validate_path

sys.path.insert(0,str(STUDY/"PR3"))
from worker import BEngine
import runtime_e8


def same_geometry(a,b):
    keys=("size","processed_shapes","g0","vision_start","vision_end","raw_input_ids","full_prompt")
    return all(a[k]==b[k] for k in keys)


@torch.inference_mode()
def run(args):
    manifest=read(args.out/"manifest.json")
    request=read(args.spec)
    gate=read(args.gate)
    if gate.get("status") not in ("SUPPORTED","PARTIALLY_SUPPORTED") or gate.get("allow_fixed_state_probe") is not True:
        raise ValueError("Checked visual evidence and an explicit probe gate are required")
    evidence=Path(gate["evidence"])
    if not evidence.is_file() or sha(evidence)!=gate["evidence_sha256"]:
        raise ValueError("Visual gate evidence SHA mismatch")
    if request.get("frozen_before_probe") is not True or request.get("gate_sha256")!=sha(args.gate):
        raise ValueError("Probe states must be frozen against the visual gate")
    cases=request["cases"]
    if not 1<=len(cases)<=8 or len({(c["path"],c["forward"]) for c in cases})!=len(cases):
        raise ValueError("Freeze 1–8 unique states")
    tasks={t["path"]:t for t in manifest["tasks"]}
    out=args.destination
    out.mkdir(parents=True,exist_ok=False)
    with (out/"execution_log.jsonl").open("x",encoding="utf-8") as log,Admission(args.lock_root,log):
        tok,m,processor=setup(args,args.out,manifest)
        for index,c in enumerate(cases):
            task=tasks[c["path"]]
            donor=next((x for x in manifest["panel"] if x["image_id"]==c["donor_image_id"]),None)
            if donor is None or donor["image_id"]==task["image"]["image_id"]:
                raise ValueError("Donor must be a different pre-frozen image")
            origin=args.out/"groups"/task["config"]/"measured"/f'{task["path"]}.json.gz'
            if sha(origin)!=c["native_sha256"]:
                raise ValueError("Archived measured path changed")
            r=validate_path(read(origin))
            step=c["forward"]
            if not 1<=step<=len(r["trace"]):
                raise ValueError("Invalid frozen Forward")
            frame=r["trace"][step-1]
            state=frame["before"]
            if fingerprint(state)!=c["state_sha256"]:
                raise ValueError("Frozen input mismatch")
            q=c["positions"]
            if not q or len(set(q))!=len(q) or any(type(i) is not int or not 0<=i<len(state) or state[i]!=MASK for i in q):
                raise ValueError("Frozen queries must be distinct observed MASK positions")
            truth=c.get("reviewed_fact_candidate_ids",{})
            embeds,geo=runtime_e8.prefill(m,tok,processor,task["image"])
            if r["geometry"]["prompt_embedding_sha256"]!=geo["prompt_embedding_sha256"]:
                raise ValueError("Real multimodal embedding changed")
            if Path(task["image"]["image"]).name!=task["image"]["image"]:
                raise ValueError("Invalid original image")
            if not same_image_size(runtime_e8.IMAGES/donor["image"],geo["size"]):
                raise ValueError("Donor has a different original image size")
            mismatch,g_m=runtime_e8.prefill(m,tok,processor,task["image"],image_name=donor["image"],image_sha=donor["image_sha256"])
            with tempfile.TemporaryDirectory(dir=out) as tmp:
                base=Path(tmp)
                blank=base/"blank.png"
                Image.new("RGB",geo["size"]).save(blank)
                root=runtime_e8.IMAGES
                runtime_e8.IMAGES=base
                try:
                    neutral,g_b=runtime_e8.prefill(m,tok,processor,task["image"],image_name=blank.name,image_sha=sha(blank))
                finally:
                    runtime_e8.IMAGES=root
            if not same_geometry(geo,g_b) or not same_geometry(geo,g_m):
                raise ValueError("Changed visual/text position geometry")
            torch.cuda.reset_peak_memory_stats()
            start=time.perf_counter()
            baseline=BEngine(m,embeds).predict(state,"REAL")
            expected=frame["virtual"]
            if expected is None or any(int(baseline[0][i])!=expected[i] for i in q):
                raise ValueError("Reference Top-1 at the frozen state disagrees with the native forward")
            results=[]
            for name,condition in (("BLANK",neutral),("MISMATCH",mismatch)):
                alternative=BEngine(m,condition).predict(state,name)
                js=js_log(baseline[2][q],alternative[2][q]).clamp_min(0).tolist()
                for j,shift in zip(q,js,strict=True):
                    old=expected[j]
                    fact=truth.get(str(j))
                    results.append(dict(condition=name,position=j,distribution_js=shift,
                       real_top1=old,other_top1=int(alternative[0][j]),flip=int(alternative[0][j])!=old,
                       original_candidate_probability=float(baseline[1][j,old]),
                       other_candidate_probability=float(alternative[1][j,old]),
                       independently_reviewed_fact_token=fact,
                       fact_p_real=float(baseline[1][j,fact]) if fact is not None else None,
                       fact_p_other=float(alternative[1][j,fact]) if fact is not None else None))
            torch.cuda.synchronize()
            save(out/f"case_{index:02d}.json",dict(**c,measured_language_forwards=3,visual_prefills=3,
                   actual_fw_wall_seconds=time.perf_counter()-start,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                   conditions=results,donor_image_sha256=donor["image_sha256"],gpu=measurement()["uuid"]))
    save(out/"complete.json",dict(cases=len(cases),actual_language_forwards=3*len(cases),
                                 gate_sha256=sha(args.gate),spec_sha256=sha(args.spec)))


def same_image_size(path,size):
    with Image.open(path) as image:
        return image.size==tuple(size)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("out","destination","weight-receipt","lock-root","spec","gate"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--images",type=Path)
    run(p.parse_args())
