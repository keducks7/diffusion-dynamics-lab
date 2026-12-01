"""Subset the immutable PR0 hidden archive on its original CPU host."""
from hashlib import sha256
from pathlib import Path
import json
import sys
import numpy as np

if len(sys.argv) != 3:
    raise SystemExit("usage: collect_hidden.py PR0_RUN_DIR OUTPUT_DIR < lens_jobs.json")
src=Path(sys.argv[1])
out=Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
jobs=json.load(sys.stdin)
layers=[8,16,24,31]
arrays={}
hashes={}
def file_digest(stream, kind):
    h=sha256()
    for chunk in iter(lambda:stream.read(2**20),b""):
        h.update(chunk)
    return h

for name,summary in jobs["all_f1"].items():
    f=src/summary["hidden_file"]
    request=jobs["jobs"].get(name)
    with f.open("rb") as stream:
        if request:
            assert file_digest(stream,"sha256").hexdigest()==request["hidden_sha256"]
            stream.seek(0)
        max_f=max(map(int,request["frames"])) if request else 1
        for t in range(1,max_f+1):
            frame=request["frames"].get(str(t)) if request else None
            for layer in layers:
                v=np.load(stream,allow_pickle=False)
                assert v.ndim==2 and v.dtype==np.float16
                if frame:
                    assert len(v)==len(frame["mask_positions"])
                    idx={q:i for i,q in enumerate(frame["mask_positions"])}
                    arrays[f"{name}_F{t:02}_L{layer}"]=v[[idx[q] for q in frame["selected"]]]
                if t==1 and layer==31:
                    assert len(v)==summary["L"]
                    hashes[name]=sha256(v.tobytes()).hexdigest()
f=out/"hidden_subset.npz"
with f.with_suffix(".tmp").open("wb") as g:
    np.savez(g,**arrays)
f.with_suffix(".tmp").replace(f)
with f.open("rb") as stream:
    check=file_digest(stream,"sha256").hexdigest()
(out/"hidden_receipt.json").write_text(json.dumps(dict(sha256=check,arrays=len(arrays),f1_layer31_sha256=hashes),indent=2)+"\n")
