"""Freeze archived hidden rows and pick online fixed-offset neighbors."""
from collections import defaultdict
from common import HERE, PR0, SPECIAL, read, rows, save, digest

panel=read(HERE/"frozen_panel.json")
states=read(HERE/"states.json.gz")
jobs=defaultdict(dict)
pairs=[]
key="10_L128_S16"
for item in panel["states"].values():
    path,f=item["path"],item["forward"]
    options=dict(item["frame"]["native_candidates"])
    want=jobs[path].setdefault(f,set())
    for e in item["entries"]:
        for view in e["views"]:
            q=view["q"]
            want.add(q)
            p=view.get("peer")
            if p is not None and p in options:
                want.add(p)
                pairs.append(dict(state_id=item["state_id"],path=path,forward=f,case_id=e["case_id"],kind=e["kind"],
                   view=view["view"],side=view["side"],q=q,peer=p,selection="FINAL_ALIGNED_PAIR" if view["side"]=="repeat" else "NORMAL_SPAN_PAIR"))
            neighbors=[j for j,v in options.items() if 0<abs(q-j)<=16 and v not in SPECIAL]
            if neighbors:
                for group,peers in (("FIXED_NEAREST_MASK",neighbors),
                                    ("CURRENT_EQUAL_TOP1",[j for j in neighbors if options[j]==options[q]])):
                    if peers:
                        p=min(peers,key=lambda j:(abs(q-j),j))
                        want.add(p)
                        pairs.append(dict(state_id=item["state_id"],path=path,forward=f,case_id=e["case_id"],kind=e["kind"],
                            view="online_fixed_query",side=view["side"],q=q,peer=p,selection=group))
jobs[key][1]=set(range(states[key]["L"]))
wanted={}
for d in rows(PR0/"pr0_prediction_entropy.csv"):
    p=d["path"];f=int(d["forward"]);q=int(d["pos"])
    if q in jobs[p].get(f,()):
        wanted.setdefault(p,{}).setdefault(str(f),{})[str(q)]={k:d[k] for k in ("native_top1","top_ids","top_probs","entropy","margin_logit")}
for p,fs in jobs.items():
    for f,qs in fs.items():
        assert set(map(str,qs))==set(wanted[p][str(f)])
hidden_jobs={}
for p,fs in jobs.items():
    if not fs:
        continue
    r=states[p]
    hidden_jobs[p]=dict(frames={str(f):dict(mask_positions=[q for q,v in r["trace"][f-1]["native_candidates"]],
                  selected=sorted(qs),final_ids={str(q):r["raw_ids"][q] for q in qs},references=wanted[p][str(f)])
                  for f,qs in fs.items()},hidden_file=r["hidden_file"]["name"],hidden_sha256=r["hidden_sha256"],
                  geom=r["geometry"]["g0"],L=r["L"],nfe=r["nfe"],image_id=r["image_id"])
eq=read(PR0/"evidence/instrumentation_equivalence.json")
assert eq["path"]==key and eq["logit_bytes_exact"]
all_f1={p:dict(L=r["L"],image_id=r["image_id"],source_prefill_sha=r["geometry"]["prompt_embedding_sha256"],
               hidden_file=r["hidden_file"]["name"]) for p,r in states.items()}
save("lens_jobs.json",dict(jobs=hidden_jobs,pairs=pairs,layer31_gate=dict(path=key,forward=1,
                    expected_logit_sha256=eq["observed_logit_sha256"][0]),all_f1=all_f1,
                    plan_sha256=digest(HERE/"frozen_panel.json")))
