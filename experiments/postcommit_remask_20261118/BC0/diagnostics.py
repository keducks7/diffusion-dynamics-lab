"""Matched archive controls, provenance witnesses and figures for BC0."""
from collections import Counter
from pathlib import Path
from statistics import median
from html import escape
import gzip
import json

from analyze import (BASE, EOT, HERE, MASK, MISSING, OUTPUT, case_key, csv_out,
                     digest, eot_state, l0, save)


def archived_controls(rows, cases, state_rows):
    """Match at same absolute position, config and Forward among still-masked controls."""
    index = {case_key(r): r for r in rows}
    case_index = {case_key(r): r for r in cases}
    paired = []
    for target in state_rows:
        if "OTHER" == target["role"] or target["eot_probability"] == MISSING:
            continue
        pos, step = int(target["position"]), int(target["forward"])
        for key, path in index.items():
            if key == case_key(target) or key[1:] != case_key(target)[1:]:
                continue
            if case_index[key]["boundary_char"] or int(case_index[key]["later_half_new_supported"]) < 1:
                continue
            if step > path["nfe"] or path["trace"][step-1]["before"][pos] != MASK:
                continue
            obs = eot_state(path,path["trace"][step-1],pos,None,"MATCHED")
            if obs["eot_probability"] == MISSING:
                continue
            delta = abs(int(target["active_body_masks"])-obs["active_body_masks"])
            if delta > max(4, int(path["L"])//20):
                continue
            paired.append(dict(target_image=target["image_id"], control_image=key[0], L=path["L"], S=path["S"],
                forward=step, role=target["role"], position=pos, remaining_forward_delta=int(target["remaining_forwards"])-obs["remaining_forwards"],
                masks_delta=delta, target_p=float(target["eot_probability"]), control_p=obs["eot_probability"],
                target_rank=int(target["eot_rank"]), control_rank=obs["eot_rank"]))
    csv_out("bc0_b_matched_controls.csv",paired)
    return paired


def archive_inheritance(rows):
    idx = {case_key(r):r for r in rows}
    top = []
    for r in l0.read_csv(BASE/"PR7-M/pr7m_top1_capacity_results.csv"):
        i,L = int(r["image_id"]),int(r["L"])
        p = (BASE/f"PR7-M/gpu_evidence/worker_results/{i}_L64_Top1.json.gz" if L==64 else
             BASE/f"PR3/gpu_evidence/L{L}/{i}_A1.json.gz")
        a = json.load(gzip.open(p,"rt"))
        assert a["image_id"] == i and a["L"] == a["B"] == a["S"] == L
        assert len(a["trace"]) == a["nfe"] == int(r["actual_nfe"]) and len(a["ids"]) == int(r["effective_length"])
        assert a["raw_ids"].index(EOT)==len(a["ids"]) and a["ids"]==a["raw_ids"][:len(a["ids"])]
        first = a["trace"][0]
        assert first["before"][-1]==MASK and first["after"][-1]==EOT
        top.append(dict(**r, native_ids=a["ids"], native_ids_digest=digest(a["ids"]), source_sha256=l0.sha(p),
                        native_source=str(p.relative_to(BASE)), text=a["text"],
                        evaluation_scope="INHERITED_GRADE_AND_WITNESSES; no cross-length complete reannotation"))
    csv_out("bc0_a_pr7_top1_archive.csv",top)
    reviews = {(r["case"],r["arm"]):r for r in l0.lines(BASE/"PR9-M/pr9m_semantic_propositions.jsonl")}
    pr9 = []
    for state in l0.lines(BASE/"PR9-M/pr9m_frozen_states.jsonl"):
        p = BASE/f'PR9-M/evidence/results/{state["case"]}/B0.json.gz'
        b = json.load(gzip.open(p,"rt"))
        review = reviews[b["case"],"B0"]
        assert review["text"] == b["text"]
        L = len(b["trace"][0]["before"])
        reference = idx.get((review["image_id"],L,b["trajectory_nfe"]))
        same_ids = reference is not None and reference["ids"]==b["ids"]
        same_suffix = False
        if reference is not None:
            origin = {f["forward"]:f for f in reference["trace"]}
            same_suffix = all(f["forward"] in origin and origin[f["forward"]]["before"]==f["before"] and
                              origin[f["forward"]]["after"]==f["after"] for f in b["trace"])
        pr9.append(dict(case=b["case"],image_id=review["image_id"],L=L,nfe=b["trajectory_nfe"],
                        first_saved_forward=b["trace"][0]["forward"],fixed_state_sha256=digest(state),
                        original_state=state,native_ids_sha256=digest(b["ids"]),source_sha256=l0.sha(p),
                        same_e8_ids=same_ids,same_e8_suffix_states=same_suffix,
                        quality_scope="PR9 targeted labels, not exhaustive BC0 propositions",quality=review["quality"],text=b["text"]))
    csv_out("bc0_pr9_frozen_archive.csv",pr9)
    return top,pr9


def svg_chart(name, title, note, series, labels, axis):
    scale = max((v for _, values in series for v in values if v is not None), default=1) or 1
    x = lambda i: 75 + 590*i/(len(labels)-1)
    y = lambda v: 258-185*v/scale
    colors = ("#18647d","#ad4133","#486723","#78519b")
    page = [f'<svg xmlns="http://www.w3.org/2000/svg" width="725" height="347" viewBox="0 0 725 347" role="img"><title>{escape(title)}</title>',
            '<rect width="725" height="347" fill="white"/>',
            f'<text x="30" y="28" font-size="19">{escape(title)}</text>',
            f'<text x="30" y="49" font-size="13">{escape(note)}</text>']
    for tick in range(5):
        value=scale*tick/4
        page.append(f'<path stroke="#ddd" d="M75,{y(value):.1f} H665"/><text text-anchor="end" x="67" y="{y(value)+4:.1f}" font-size="12">{value:.2g}</text>')
    for i,lab in enumerate(labels):
        page.append(f'<text x="{x(i):.1f}" y="275" text-anchor="middle" font-size="12">{escape(lab)}</text>')
    page.append(f'<text x="365" y="296" text-anchor="middle" font-size="13">{escape(axis)}</text>')
    for j,(key,values) in enumerate(series):
        color = colors[j]
        coords = [(x(i),y(v)) for i,v in enumerate(values) if v is not None]
        if coords:
            points = " ".join(f"{a:.2f},{b:.2f}" for a,b in coords)
            page.append(f'<polyline fill="none" points="{points}" stroke="{color}" stroke-width="2.5"/>')
            for a,b in coords:
                page.append(f'<circle cx="{a:.2f}" cy="{b:.2f}" r="3" fill="{color}"/>')
        page.append(f'<text x="{65+j*160}" y="325" fill="{color}" font-size="12">{escape(key)}</text>')
    (HERE/name).write_text("\n".join(page+["</svg>"]))


def figures(curves, states):
    configs = [(128,32),(256,32),(256,64)]
    for title, name, method, suffix in (
        ("累积支持事实","bc0_a_facts.svg",lambda w:sum(int(r["cumulative_unique"]) for r in w)/len(w),"每输出平均独立命题数"),
        ("新增支持事实密度","bc0_a_novelty.svg",lambda w:100*sum(int(r["marginal_new"]) for r in w)/sum(int(r["window_tokens"]) for r in w),"每 100 个重编码 Token 的新增命题"),
        ("支持事实复述占比","bc0_a_repetition.svg",lambda w:100*sum(int(r["window_repeats"]) for r in w)/sum(int(r["window_assessable"]) for r in w),"重复支持命题 / 可判定视觉命题提及，%"),
    ):
        series=[(f"L{L}/S{S}",[method([r for r in curves if (int(r["L"]),int(r["S"]),int(r["quarter"]))==(L,S,q)])
                                for q in range(1,5)]) for L,S in configs]
        svg_chart(name,title,suffix,series,["25%","50%","75%","100%"],"最终输出空间位置")
    for key,title,name in (("eot_probability","内部候选 EOT 概率","bc0_b_eot_p.svg"),
                           ("eot_rank","内部候选 EOT 排名","bc0_b_eot_rank.svg")):
        series=[]
        for ident in (27438,45920,64710):
            r=[r for r in states if int(r["image_id"])==ident and r["S"]=="64"]
            ready=int(r[0]["boundary_ready_forward"])
            lookup={int(s["forward"]):float(s[key]) for s in r if s[key]!=MISSING}
            series.append((str(ident),[lookup.get(ready+delta) for delta in range(-8,2)]))
        svg_chart(name,title,"空缺表示该步未观测到同位置分布",series,[str(x) for x in range(-8,2)],"相对前缀最后写入轮次")


def main():
    rows = [r for r in l0.lines(OUTPUT) if (r["L"],r["S"]) in {(128,32),(256,32),(256,64)}]
    cases = l0.read_csv(HERE/"bc0_a_paths.csv")
    states = l0.read_csv(HERE/"bc0_b_states.csv")
    pairs=archived_controls(rows,cases,states)
    top,pr9=archive_inheritance(rows)
    figures(l0.read_csv(HERE/"bc0_a_curves.csv"),states)
    natural = [r for r in rows if r["eos_pos"] < r["L"]-1]
    assert len(natural)==1
    row=natural[0]
    p=row["eos_pos"]
    first = next(f for f in row["trace"] if f["after"][p] == EOT)
    assert first["before"][p] == MASK and first["after"][:p].count(MASK)==1 and row["nfe"]==first["forward"]+1
    save("bc0_b_native_internal_eot.json",dict(image_id=row["image_id"], config=[row[k] for k in ("L","B","S")],
         status="ARCHIVED_NATIVE_NATURAL_WITNESS_NOT_C3_OR_C4", raw_window=row["raw_ids"],
         actual_forward=row["nfe"], nominal_forward=row["S"], first_internal_frame=eot_state(row,first,p,None,"ACTUAL"),
         final_frame=row["trace"][-1], raw_tail_mask=row["raw_ids"][p+1:].count(MASK), generated_prefix_tokens=p))
    target={(r["target_image"],r["L"],r["S"],r["forward"],r["position"]):r["target_p"] for r in pairs}
    summary=dict(pairs=len(pairs), target_rows=len(target),target_images=len({r["target_image"] for r in pairs}),
                 control_images=len({r["control_image"] for r in pairs}),
                 median_target_control_diff=median(r["target_p"]-r["control_p"] for r in pairs) if pairs else None,
                 inherited_top1_paths=len(top),inherited_pr9_states=len(pr9),
                 pr9_e8_exact_suffix_and_final=sum(r["same_e8_ids"] and r["same_e8_suffix_states"] for r in pr9))
    save("bc0_archive_diagnostics.json",summary)
    print(summary)


if __name__=="__main__":
    main()
