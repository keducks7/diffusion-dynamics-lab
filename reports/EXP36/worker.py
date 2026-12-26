"""Persistent visual score bias with unchanged C6 writes and a Native actual-NFE cap."""
import argparse
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import time
from types import SimpleNamespace

ROOT=Path.cwd()
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("exp35_backend",ROOT/"EXP35/worker.py")
backend=importlib.util.module_from_spec(spec)
spec.loader.exec_module(backend)
Admission,BEngine,EOT,MASK,torch=(getattr(backend,k) for k in ("Admission","BEngine","EOT","MASK","torch"))
ARMS={"C":"GLOBAL","D":"VISUAL","E":"RAW_RANDOM_VISUAL"}
LENGTH,B=256,32


def load_z(path):
    with gzip.open(path,"rt") as stream:
        return list(map(json.loads,stream))


def pack_attention(amps):
    if not amps:
        return None
    rows=[s for x in amps for s in x["stats"]]
    assert rows
    average=lambda k:sum(row[k] for row in rows)/len(rows)
    return dict(layers=len(amps),heads=len(rows),visual_mass_before=average(0),visual_mass_after=average(4),
                ref_mass_before=average(1),ref_mass_after=average(5),delta_norm=sum(a["actual_delta"] for a in amps))


def archive_prediction(frame, target, scope):
    """Reuse only information genuinely archived at this identical MASK state."""
    p=dict(frame["p"]) if "t" in frame else dict(zip(frame["mask"],frame["p"],strict=True))
    e=dict(frame["entropy"]) if "t" in frame else dict(zip(frame["mask"],frame["entropy"],strict=True))
    return [dict(position=j,old_id=target[j],old_p=p.get(j) if frame["virtual"][j]==target[j] else None,
                 old_rank=1 if frame["virtual"][j]==target[j] else None,entropy=e.get(j),margin=None,
                 top5=[frame["virtual"][j]],top5_p=[p.get(j)],native_archive_top1_only=True) for j in scope]


def check_witness(rec, witness):
    assert rec["writes"]==witness["writes"] and rec["fallback"]==witness["fallback"]
    left={r["position"]:r for r in rec["predictions"]}
    right={r["position"]:r for r in witness["candidates"]}
    assert set(rec["guided_queries"])==set(right)
    assert all(left[j]["top5"][0]==r["top5"][0] for j,r in right.items())
    err=max(abs(left[j]["old_p"]-r["old_p"]) for j,r in right.items())
    assert err<=1e-5,err
    return err


def rollout(engine,reader,tok,n,c,arm,archive,shared,witness):
    t=c["trigger"]
    cap=n["nfe"]
    fr=backend.source_history(n)[t-1]
    x=fr["before"].copy()
    assert backend.state_sha(x)==c["trigger_state_sha"]
    backend.apply(x,fr["writes"])
    assert backend.state_sha(x)==c["next_sha"] and t+1==c["next_step"]
    assert all(x[j]==MASK for j in c["span"])
    assert all(x[j] not in (MASK,EOT) for j in c["reference"])
    block=c["next_block"]*B
    assert set(c["span"])&set(backend.state_positions(x,block))
    init=x.copy()
    old=dict(zip(c["span"],c["predicted_ids"],strict=True))
    rows=[]
    physical=0
    seconds=0.
    first_alt=None
    total_alt=0
    guided=0
    guide_stop=None
    for lo in range(block,LENGTH,B):
        used=c["already_used_next_block"] if lo==block else 0
        if lo!=block and guide_stop is None:
            guide_stop="TARGET_BLOCK_CLOSED"
        while used<B and t+len(rows)<cap:
            eligible=backend.state_positions(x,lo)
            if not eligible:
                break
            target_mask=[j for j in old if x[j]==MASK]
            watch=[j for j in eligible if j in old] if lo==block else []
            phase="GUIDED" if watch else "NATIVE_SUFFIX"
            step=t+len(rows)+1
            key=(lo,tuple(x))
            base=archive.get(key)
            skey=(key,tuple(old.items()))
            cached=shared.get(skey)
            if not watch and base is not None:
                pred=archive_prediction(base,old,target_mask)
                row=dict(writes=base["writes"],fallback=base["fallback"],predictions=pred,
                         source="EXACT_NATIVE_REUSE",archive_step=backend.fstep(base))
            elif not watch and cached is not None:
                row=dict(cached,source="EXACT_SHARED_REUSE")
            else:
                torch.cuda.synchronize()
                start=time.perf_counter()
                if watch:
                    with reader.patch(ARMS[arm],x,watch,c["reference"]) as amps:
                        lp=backend.predict(engine,x)
                    guided+=1
                    attn=pack_attention(amps)
                    assert attn and attn["heads"]==(1024 if arm=="C" else 5)
                else:
                    lp=backend.predict(engine,x)
                    attn=None
                writes,fall,_,_=backend.plan(x,eligible,lp)
                pred=backend.candidate_stats(lp,target_mask,old)
                torch.cuda.synchronize()
                dt=time.perf_counter()-start
                physical+=1
                seconds+=dt
                row=dict(writes=writes,fallback=fall,predictions=pred,source="FORWARD",seconds=dt,
                         attention=attn)
                if not watch:
                    shared[skey]=dict(writes=writes,fallback=fall,predictions=pred)
                del lp
            writes=row["writes"]
            assert writes and len({j for j,_ in writes})==len(writes)
            assert all(j in eligible for j,_ in writes)
            row.update(step=step,block=lo//B,state_sha=backend.state_sha(x),phase=phase,
                       guided_queries=watch,eligible=eligible,target_masks_before=target_mask,
                       target_writes=[[j,v] for j,v in writes if j in old])
            alt=[[j,v] for j,v in row["target_writes"] if v!=old[j]]
            row["alternative_writes"]=alt
            own={j for j,v in alt if j in watch}
            row["guided_alternative_writes"]=sorted(own)
            if own:
                total_alt+=len(own)
                if first_alt is None:
                    first_alt=step
            if not rows:
                assert step==c["next_step"] and phase=="GUIDED"
                row["EXP35_first_forward_parity_error"]=check_witness(row,witness)
            rows.append(row)
            backend.apply(x,writes)
            used+=1
            if watch and not any(x[j]==MASK for j in old):
                guide_stop="TARGET_SUBMITTED"
        stop=x.index(EOT) if EOT in x else LENGTH
        if MASK not in x[:stop] or backend.state_positions(x,lo) or t+len(rows)>=cap:
            break
    assert all(x[j]==v for j,v in enumerate(init) if v!=MASK)
    assert guided and t+len(rows)<=cap
    assert [r["step"] for r in rows if r["guided_queries"]]==list(range(t+1,t+1+guided))
    if guide_stop is None:
        guide_stop=("NATIVE_NFE_CAP" if t+len(rows)>=cap else
                    "ACTIVE_BLOCK_SLOT_LIMIT" if backend.state_positions(x,block) else "TARGET_BLOCK_CLOSED")
    stop=x.index(EOT) if EOT in x else LENGTH
    missing=x[:stop].count(MASK)
    status="INCOMPLETE_MASK" if missing else "EARLY_EOT" if stop<len(n["ids"]) else "COMPLETE"
    return dict(case=c["case_id"],image_id=c["image_id"],arm=arm,capped_native_nfe=cap,trigger=t,
                intervention_step=c["next_step"],guide_block=c["next_block"],guided_forwards=guided,
                guide_stop=guide_stop,first_guided_alt_step=first_alt,guided_alt_writes=total_alt,
                initial_state_sha=c["next_sha"],exact_native_ids=x==n["raw_ids"],logical_total_nfe=t+len(rows),
                physical_forward=physical,physical_seconds=seconds,reused_forwards=len(rows)-physical,
                peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,stop=stop,masks=missing,
                ids=x[:stop],raw_ids=x,text=tok.decode(x[:stop],skip_special_tokens=True),
                target_ids=[x[j] for j in old],target_text=tok.decode([x[j] for j in old if x[j] not in (MASK,EOT)],skip_special_tokens=True),
                original_candidate_ids=list(old.values()),status=status,trace=rows)


def write_report(path,result):
    tmp=path.with_name("."+path.name)
    with gzip.open(tmp,"wt",compresslevel=3) as f:
        json.dump(result,f,separators=(",",":"),ensure_ascii=False,allow_nan=False)
    tmp.replace(path)


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--smoke-only",action="store_true")
    a=cli.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    (a.out/"images").mkdir(exist_ok=True)
    panel=backend.load(HERE/"panel.json")
    heads=backend.load(HERE/"heads_frozen.json")["specs"]
    w={(r["case"],r["arm"]):r for r in load_z(HERE/"first_forward_witness.jsonl.gz")}
    mapping={r["image_id"]:r for r in backend.load(ROOT/"EXP24/sample_manifest.json")["panel"]}
    legacy={n["image_id"]:n for n in backend.load(ROOT/"EXP24/C6_history.json.gz")}
    images={n["image_id"]:n for n in panel["images"]}
    cases={c["case_id"]:c for n in panel["images"] for c in n["cases"]}
    pilots=set(panel["smoke"])
    setup_args=SimpleNamespace(images=ROOT/"EXP24/images",weight_receipt=ROOT/"profile/weight_verification.json")
    with (a.out/"admission.jsonl").open("a") as log:
        admission=Admission(ROOT/"gpu_locks",log)
        admission.policy={**admission.policy,"minimum_free_mib":31000}
        with admission,torch.inference_mode():
            tok,model,proc=backend.setup(setup_args,ROOT/"run100",backend.load(ROOT/"run100/manifest.json"))
            order=[[(images[cases[k]["image_id"]],[cases[k]]) for k in panel["smoke"]],
                   [(image,[c for c in image["cases"] if c["case_id"] not in pilots]) for image in panel["images"]]]
            for phase,groups in enumerate(order):
                for im,entries in groups:
                    i=im["image_id"]
                    remaining=[c for c in entries if not (a.out/f'{c["case_id"]}.json.gz').exists()]
                    if not remaining:
                        continue
                    if im["historic"]:
                        n=legacy[i]
                        assert n["original_sha256"]==im["archive_sha"]
                    else:
                        src=ROOT/"EXP24/paths/C6"/f"{i}.json.gz"
                        blob=src.read_bytes()
                        assert hashlib.sha256(blob).hexdigest()==im["archive_sha"]
                        n=json.loads(gzip.decompress(blob))
                    assert n["image_sha256"]==im["image_sha"] and n["nfe"]==im["native_nfe"]
                    assert (n["L"],n["B"],n["S"],n["tau"])==(256,32,None,.90)
                    start=time.perf_counter()
                    embed,geo=backend.runtime_e8.prefill(model,tok,proc,mapping[i])
                    torch.cuda.synchronize()
                    expected_geometry=n["geometry"]
                    if geo!=expected_geometry:
                        differed=sorted(k for k in geo.keys() | expected_geometry.keys()
                                        if geo.get(k)!=expected_geometry.get(k))
                        failure=dict(image=i,differing_fields=differed,
                                     expected=expected_geometry.get("prompt_embedding_sha256"),
                                     actual=geo.get("prompt_embedding_sha256"),
                                     prefill_seconds=time.perf_counter()-start)
                        (a.out/"prefill_mismatch.json").write_text(json.dumps(failure,indent=2)+"\n")
                        raise ValueError(f"Original prefill mismatch: {failure}")
                    budget_path=a.out/"images"/f"{i}.jsonl"
                    with budget_path.open("a") as stream:
                        stream.write(json.dumps(dict(phase=phase,image=i,seconds=time.perf_counter()-start,
                                                     prefill_sha=geo["prompt_embedding_sha256"]))+"\n")
                    eng=backend.BEngine(model,embed)
                    reader=backend.RegionalAttention(model,embed,geo,heads)
                    frs=backend.source_history(n)
                    archives={(backend.fblock(f),tuple(f["before"])):f for f in frs}
                    assert len(archives)==len(frs)
                    shared={}
                    for c in remaining:
                        torch.cuda.reset_peak_memory_stats()
                        results=[rollout(eng,reader,tok,n,c,k,archives,shared,w[c["case_id"],k]) for k in ARMS]
                        write_report(a.out/f'{c["case_id"]}.json.gz',results)
                        print(c["case_id"],[(r["arm"],r["guided_forwards"],r["physical_forward"],r["status"])
                                            for r in results],flush=True)
                    del reader,eng,embed
                if phase==0:
                    smoke=[r for c in pilots for r in backend.load(a.out/f"{c}.json.gz")]
                    assert len(smoke)==6 and max(r["guided_forwards"] for r in smoke)>1
                    (a.out/"smoke_passed.json").write_text(json.dumps(dict(cases=sorted(pilots),branches=6))+"\n")
                    print("SMOKE_ACCEPTED",flush=True)
                    if a.smoke_only:
                        return
    assert len(list(a.out.glob("*.json.gz")))==115
    (a.out/"finished.json").write_text('{"images":36,"cases":115,"branches":345}\n')

if __name__=="__main__":
    main()
