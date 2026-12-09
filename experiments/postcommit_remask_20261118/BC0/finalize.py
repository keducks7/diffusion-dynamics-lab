"""Verify BC0 outputs and seal the archive plus a bounded live replay specification."""
import json
import subprocess

from analyze import HERE, BASE, case_key, digest, l0, save


def main():
    manifest = l0.read(HERE/"bc0_manifest.json")
    panel = l0.read(HERE/"bc0_frozen_panel.json")
    cases = l0.read_csv(HERE/"bc0_a_paths.csv")
    controls = l0.read_csv(HERE/"bc0_c_controls.csv")
    states = l0.read_csv(HERE/"bc0_b_states.csv")
    assert len(panel) == len({case_key(r) for r in panel}) == len(cases) == 72
    assert {case_key(r) for r in cases} == {case_key(r) for r in panel}
    assert all(digest(r["native_ids"])==r["native_ids_sha256"] for r in panel)
    assert all(l0.sha(BASE/p)==expected for p,expected in manifest["sources"].items())
    assert len({r["image_id"] for r in cases})==24
    indexed = {(case_key(r),r["arm"]):r for r in controls}
    assert len(indexed)==len(controls)
    candidates=[r for r in cases if r["boundary_char"]]
    for path in candidates:
        k=case_key(path)
        native,oracle,control = [indexed[k,a] for a in ("C0","C1","C2_oracle_length")]
        assert oracle["text"]==control["text"]==native["text"][:int(path["boundary_char"])]
        assert oracle["facts"]==native["facts"] and oracle["nfe_saved"]=="0"
    # This specification is not a deployment. Freeze all early prefix-ready cases
    # before a live re-run, including the one with no eligible boundary token.
    targets=[]
    for path in candidates:
        if path["archive_forward_gap"] in ("","0"):
            continue
        step=int(path["prefix_ready_forward"])+1
        at=next(s for s in states if case_key(s)==case_key(path) and int(s["forward"])==step)
        expected=json.loads(at["before"])
        targets.append(dict(image_id=int(path["image_id"]),L=int(path["L"]),B=int(path["B"]),S=int(path["S"]),
                            position=int(at["position"]),forward=step,native_input_state_sha256=digest(expected),
                            input_generation_ids=expected, native_post_ids=json.loads(at["after"]),
                            native_trace_sha256=path["trace_sha256"],prefix_masks=int(at["prefix_masks"]),
                            image_sha256=path["image_sha256"], model_native_eot_rank=at["eot_rank"],
                            native_candidates_have_top1_support=at["eot_top1"]=="True",
                            c4_mask_position_eligible=at["candidate_eligible"]=="True",
                            c4_status="NOT_RUN_PENDING_SMOKE" if at["candidate_eligible"]=="True" else "NOT_FEASIBLE_ALREADY_COMMITTED"))
    targets.sort(key=case_key)
    assert len(targets)==3 and sum(r["c4_mask_position_eligible"] for r in targets)==2
    eligible=[r for r in targets if r["c4_mask_position_eligible"]]
    save("bc0_live_replay_spec.json",dict(status="FROZEN_NOT_DEPLOYED", selection="all mapped paths with prefix-ready before actual end",
        smoke=eligible[0]["image_id"], targets=targets,
        native_equivalence=["native vs logging: full returned IDs, actual NFE, true internal EOT accept and stopping state",
                            "match archived generated-window states, exact candidates, actual steps, effective prefix and output geometry",
                            "retain original post-filter EOT probabilities, full-vocab rank/entropy/gap and top-1"],
        c3="Only at original editable legal candidate position with post-filter EOT Top-1 and selected by the original quota.",
        c4="Clone exact input state. On the corresponding native step explicitly accept EOT at the chosen eligible position, preserve prompt and KV policy, apply native earlier-stop rules, preserve tail state. Log any changed commits and actual Forward. Never treat forced logits as native EOT support.",
        paired_controls="same source exact-length prefix, original native full path, same-image original shorter window; separate source and replay diagnostics",
        success_requires="Matched original IDs and stopping, no retained MASK, preserved important factual content and sentence completeness; record repeated, contradicted, and uncertain propositions independently."))
    repo = BASE.parents[2]/"diffusion-dynamics-lab"
    cp = subprocess.run(["git","-C",str(repo),"rev-parse","HEAD"],text=True,capture_output=True,check=True)
    pr7 = l0.read_csv(HERE/"bc0_a_pr7_top1_archive.csv")
    pr9 = l0.read_csv(HERE/"bc0_pr9_frozen_archive.csv")
    manifest.update(native_source_checkout=cp.stdout.strip(),
        e8_seed=0,e8_selection_seed=20261128,
        seed_note="E8-run manual_seed=0; inherited P2 paths preserve the archive and are not newly seeded.",
        e8_path_seed_scope="E8 GPU observed 48 paths; P2 24 reuse paths",
        process=dict(model_forward_new=0, current_workers_started=0, analysis="CPU"),
        verified_top1_artifact_hashes={r["native_source"]:r["source_sha256"] for r in pr7},
        pr9_b0_hashes={r["case"]:r["source_sha256"] for r in pr9},
        stage_status=l0.read(HERE/"bc0_stage_status.json"),
        oracle_candidate_normalized_token_position={
          f"L{L}_S{S}":[round(int(r["boundary_reencoded_tokens"])/len(l0.TK.encode(r["text"],add_special_tokens=False).ids),5)
                        for r in candidates if (r["L"],r["S"])==(str(L),str(S))]
          for L,S in [(128,32),(256,32),(256,64)]},
        artifact_sha256={p.name:l0.sha(p) for p in sorted(HERE.iterdir()) if p.is_file() and p.name!="bc0_manifest.json"})
    save("bc0_manifest.json",manifest)
    assert all(l0.sha(HERE/p)==h for p,h in manifest["artifact_sha256"].items())
    print(f'{len(panel)} native traces, {len(candidates)} oracle pairs, {len(states)} fixed-state archive rows; {len(manifest["artifact_sha256"])} files sealed')


if __name__=="__main__":
    main()
