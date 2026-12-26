"""Pre-register matched text and region counterfactuals from the accepted archives."""
import json
from collections import Counter
from freeze import HERE, REPORTS, native, table, read_archive, sha_state

# The two visual cases have independently frozen image-supported regions.
# 374505 R02 gives an early witness of the same fact. On 283168 the
# cup/contents scope has no strict pre-write online match, so use phase contrast.
WANTED = {
    "COCO500:374505:R02": ("first_writable_online", "first_write"),
    "COCO500:283168:R06": ("first_write", "virtual_first"),
    "COCO500:456566:R02": ("first_writable_online", "first_write"),
}

def main():
    native.initialize()
    path = REPORTS / "EXP34-A/archive_validation.csv"
    inputs = {r["image_id"]:r for r in table(path) if r["panel"]=="COCO500"}
    roi = {x["image_id"]:x["occlusion"] for x in json.loads(
        (REPORTS/"EXP26/evidence/panel26.json").read_text())["panel"] if "occlusion" in x}
    out = []
    for event in table(HERE/"event_stage_audit.csv"):
        name = event["event"]
        if name not in WANTED:
            continue
        image = event["image"]
        n = read_archive(inputs[image],{})
        fs = list(native.read_frames(n))
        final,_ = native.endpoint(n)
        counts = Counter(s.signature for s in final)
        repeats = {j for s in final if counts[s.signature]>1 for j in s.positions}
        reference = json.loads(event["reference_pos"])
        span = json.loads(event["target_pos"])
        steps = sorted({int(event[anchor]) for anchor in WANTED[name] if event[anchor]})
        for t in steps:
            f = fs[t-1]
            scope = [j for j in span if f.before[j]==native.MASK]
            assert scope and all(f.before[j] not in (native.MASK,native.EOT) for j in reference)
            qualified = []
            for s in final:
                if counts[s.signature]!=1 or len(s.positions)<len(reference):
                    continue
                for k in range(len(s.positions)-len(reference)+1):
                    candidate=list(s.positions[k:k+len(reference)])
                    if candidate[-1]-candidate[0]+1!=len(reference):
                        continue
                    if set(candidate)&(repeats|set(reference)|set(span)):
                        continue
                    if all(f.before[j] not in (native.MASK,native.EOT) for j in candidate):
                        qualified.append((candidate,s.text))
            ordinary,note = min(qualified,default=([],None),key=lambda x:abs(x[0][0]-reference[0]))
            here_roi = roi.get(int(image))
            if here_roi:
                sizes=[(d["box"][2]-d["box"][0],d["box"][3]-d["box"][1]) for d in here_roi.values()]
                assert sizes[0]==sizes[1]
            out.append(dict(image_id=int(image),event=name,step=t,scope=scope,reference=reference,
                positions=span,probe_token_ids=[n["ids"][j] for j in scope],
                state_sha=sha_state(f.before),ordinary=ordinary,ordinary_text=note,occlusion=here_roi,
                trace_sha=inputs[image]["verified_sha"],image_sha=n["image_sha256"],
                ordinary_status="EQUAL_LENGTH_NON_R3_COMMITTED_UNREVIEWED" if ordinary else "NOT_RUN_NO_ORDINARY"))
    (HERE/"counterfactual_plan.json").write_text(json.dumps(out,indent=2)+"\n")

if __name__=="__main__":
    main()
