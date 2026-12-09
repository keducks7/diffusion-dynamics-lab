"""Read-only BC0 analysis of the sealed E8/L0 and PR7/PR9 archives."""
import csv
from collections import Counter, defaultdict
from html import escape
import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path[:0] = [str(BASE / ".deps"), str(BASE / "L0")]
import analyze_l0 as l0

MASK, EOT, TK = l0.MASK, l0.EOT, l0.TK
MISSING = "MISSING"
OUTPUT = BASE / "E8/e8_length_generation.jsonl"
LABELS = BASE / "L0/l0_semantic_capacity.csv"
INVENTORY = BASE / "L0/l0_visual_fact_inventory.jsonl"
PANEL = BASE / "E8/panel.json"
PROMPT = "Please describe the image in detail."
CONFIGS = {(128, 32), (256, 32), (256, 64)}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def csv_out(name, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (HERE / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                             for k, v in row.items()})


def save(name, value):
    (HERE / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def freeze(name, value):
    path = HERE / name
    if path.is_file():
        assert json.loads(path.read_text()) == value, name
    else:
        save(name, value)


def encode(text):
    return TK.encode(text, add_special_tokens=False)


def case_key(row):
    return int(row["image_id"]), int(row["L"]), int(row["S"])


def labels(items, seen=None):
    seen = set() if seen is None else set(seen)
    counts = Counter()
    for item in items:
        for code in item["codes"]:
            if code.startswith(("F", "V")):
                tag = "REPEATED_SUPPORTED" if code in seen else "NEW_SUPPORTED"
                seen.add(code)
            else:
                tag = {"U": "UNCERTAIN", "E": "UNSUPPORTED", "A?": "UNCERTAIN", "M": "NON_VISUAL"}.get(code)
                if tag is None:
                    tag = {"U": "UNCERTAIN", "E": "UNSUPPORTED"}[code[0]]
            counts[tag] += 1
            yield item, code, tag, set(seen)


def summarize(items, seen=None):
    counters = Counter()
    facts = set()
    for _, code, tag, _ in labels(items, seen):
        counters[tag] += 1
        if tag in ("NEW_SUPPORTED", "REPEATED_SUPPORTED"):
            facts.add(code)
    supported = counters["NEW_SUPPORTED"] + counters["REPEATED_SUPPORTED"]
    assessable = supported + counters["UNSUPPORTED"]
    return dict(unique_supported=len(facts), facts=sorted(facts),
                repeated_supported=counters["REPEATED_SUPPORTED"], supported_mentions=supported,
                assessable_mentions=assessable,
                supported_repeat_rate=counters["REPEATED_SUPPORTED"] / supported if supported else None,
                semantic_repetition_rate=counters["REPEATED_SUPPORTED"] / assessable if assessable else None,
                contradicted=counters["UNSUPPORTED"], uncertain=counters["UNCERTAIN"],
                non_visual=counters["NON_VISUAL"], new_supported=counters["NEW_SUPPORTED"])


def prefix_position(row, end):
    text = row["text"][:end]
    ids = encode(text).ids
    if ids == row["ids"][:len(ids)] and TK.decode(ids, skip_special_tokens=True) == text:
        return len(ids)
    return None


def boundary(row, items):
    text = row["text"]
    full = summarize(items)
    if not full["facts"]:
        return None
    closes = {end for _, _, end in l0.terminal_words(text)[0]}
    for idx, item in enumerate(items):
        end = item["char_end"]
        if end not in closes or len(encode(text[end:]).ids) < 16:
            continue
        left = summarize(items[:idx+1])
        right = summarize(items[idx+1:], left["facts"])
        if right["new_supported"] or right["repeated_supported"] < 2:
            continue
        if right["repeated_supported"] <= right["uncertain"] + right["contradicted"]:
            continue
        return dict(char=end, token_position=prefix_position(row, end),
                    prefix_reencoded_tokens=len(encode(text[:end]).ids), sentence=idx+1,
                    prefix=left, suffix=right)
    return None


def audit_trace(row):
    prev = [MASK] * row["L"]
    writes = {}
    for f, step in zip(row["trace"], range(1, row["nfe"]+1), strict=True):
        assert f["before"] == prev and f["forward"] == step
        new = prev.copy()
        for pos, token in zip(f["positions"], f["proposed"], strict=True):
            assert 0 <= pos < row["L"] and prev[pos] in (MASK, token)
            if new[pos] == MASK and token != MASK:
                writes[pos] = step
            new[pos] = token
        assert new == f["after"]
        prev = new
    assert prev == row["raw_ids"]
    stop = prev.index(EOT)
    assert prev[:stop] == row["ids"] and MASK not in row["ids"]
    assert writes[row["L"]-1] == 1
    return writes


def eot_state(row, f, pos, ready, role):
    before, after = f["before"], f["after"]
    stop = before.index(EOT) if EOT in before else row["L"]
    distribution = {j: (p, rank) for j, p, rank in f.get("eos_stats", [])}
    prob, rank = distribution.get(pos, (MISSING, MISSING))
    selected = pos in f["positions"]
    actual = before[pos] == MASK and after[pos] == EOT
    if actual and prob == MISSING:
        scores = f.get("commit_confidence", f.get("confidence", []))
        prob, rank = scores[f["positions"].index(pos)], 1
    top1 = rank == 1 if rank != MISSING else MISSING
    if "predicted_eos_top1" in f and pos in distribution:
        top1 = pos in f["predicted_eos_top1"]
    body_mask = before[:stop].count(MASK)
    return dict(image_id=row["image_id"], L=row["L"], S=row["S"], forward=f["forward"],
                role=role, boundary_ready_forward=ready, position=pos, normalized_position=pos/(row["L"]-1),
                remaining_forwards=row["nfe"]-f["forward"], eot_probability=prob, eot_rank=rank,
                eot_logit=MISSING, eot_top1=top1, eot_top5=rank<=5 if rank!=MISSING else MISSING,
                eot_top10=rank<=10 if rank!=MISSING else MISSING, eot_top1_logit_gap=MISSING,
                entropy=MISSING, ordinary_top1_probability=MISSING,
                acceptance_rule="native top-k by confidence, no fixed threshold",
                candidate_is_mask=before[pos]==MASK, candidate_eligible=before[pos]==MASK and pos<stop,
                native_selected=selected, eot_actually_written=actual, prefix_masks=before[:pos].count(MASK),
                active_body_masks=body_mask, total_masks=before.count(MASK), raw_eot_stop_before=stop,
                block=0, block_size=row["B"], block_complete_before=before.count(MASK)==0,
                eot_prefix_complete_before=body_mask==0,
                suffix_mask_fraction=before[pos+1:].count(MASK)/len(before[pos+1:]) if pos+1<len(before) else None,
                suffix_nonmask=sum(x!=MASK for x in before[pos+1:]), cache=False,
                before=before, after=after, native_positions=f["positions"], native_proposed=f["proposed"])


def main():
    panel = l0.read(PANEL)
    assert panel["prompt"] == PROMPT
    rows = sorted((r for r in l0.lines(OUTPUT) if (r["L"],r["S"]) in CONFIGS), key=case_key)
    table = {case_key(r):r for r in rows}
    assert len(table) == len(rows) == 72
    meta = {r["image_id"]:r for r in panel["panel"]}
    annotations = {case_key(r):json.loads(r["proposition_evidence"]) for r in l0.read_csv(LABELS)}
    assert len(meta) == 24
    cases, curves, inventory, eot, controls, state_files, decisions = [], [], [], [], [], [], []
    cut_table = {}
    for row in rows:
        key = case_key(row)
        ident, length, steps = key
        ann = annotations[key]
        image = BASE / "sources/images/images" / row["image"]
        assert meta[ident]["image_sha256"] == row["geometry"]["image_sha256"] == l0.sha(image)
        assert all(row["text"][s["char_start"]:s["char_end"]] == s["text"] for s in ann)
        writes = audit_trace(row)
        scope = dict(zip(("image_id", "L", "S"), key))
        full = summarize(ann)
        cut = boundary(row, ann)
        cut_table[key] = cut
        candidates = [s for s in ann if s["char_end"] in {b for _,_,b in l0.terminal_words(row["text"])[0]}]
        halfway = len(row["text"])/2
        late_new = sum(tag=="NEW_SUPPORTED" and item["char_end"]>halfway
                       for item, _, tag, _ in labels(ann))
        ready = None
        if cut and cut["token_position"] is not None:
            ready = max(writes[j] for j in range(cut["token_position"]))
        case = dict(**scope, path=row["case"], B=row["B"], text=row["text"],
                    actual_nfe=row["nfe"], native_generation_seconds=row["seconds"],
                    returned_tokens=len(row["ids"]), ref_facts=full["facts"],
                    image_sha256=l0.sha(image), native_ids_sha256=digest(row["ids"]),
                    native_raw_ids_sha256=digest(row["raw_ids"]), trace_sha256=digest(row["trace"]),
                    image=row["image"], native_source=row["source"], full_roundtrip=encode(row["text"]).ids==row["ids"],
                    boundary_char=cut["char"] if cut else None, native_boundary_position=cut["token_position"] if cut else None,
                    boundary_reencoded_tokens=cut["prefix_reencoded_tokens"] if cut else None,
                    prefix_ready_forward=ready, archive_forward_gap=row["nfe"]-ready if ready is not None else None,
                    later_half_new_supported=late_new, complete_sentence_boundaries=len(candidates),
                    raw_adjacent_token_pairs=sum(a==b for a,b in zip(row["ids"],row["ids"][1:])),
                    **full, **l0.metrics(row["ids"],row["text"]))
        cases.append(case)
        first = {}
        for item, code, tag, seen in labels(ann):
            first.setdefault(code, item["sentence"])
            inventory.append(dict(**scope, sentence=item["sentence"], proposition=code, status=tag,
                                  standalone_sentence_text=item["text"], chars=[item["char_start"], item["char_end"]],
                                  first_narrative_sentence=first[code], current_distinct_supported=len(seen),
                                  native_tokens=item.get("token_indices", MISSING),
                                  sentence_completion_forward_upper_bound=item["supporting_sentence_complete_by_forward"]))
        previous = 0
        rendered_tokens = len(encode(row["text"]).ids)
        for q in range(1,5):
            budget = (rendered_tokens*q+3)//4
            grouped = [s for s in ann if len(encode(row["text"][:s["char_end"]]).ids) <= budget]
            summary = summarize(grouped)
            curves.append(dict(**scope, quarter=q, reencoded_tokens=budget, window_tokens=budget-previous,
                               complete_annotated_spans=len(grouped), cumulative_unique=summary["unique_supported"],
                               cumulative_repeat=summary["repeated_supported"],
                               cumulative_assessable=summary["assessable_mentions"]))
            previous = budget
        if cut and ready is not None:
            pos = cut["token_position"]
            roles = defaultdict(list)
            for step, role in [(1,"F1"),(ready-2,"PRE"),(ready,"NEAR"),(ready+2,"POST"),(row["nfe"],"FINAL")]:
                if 1 <= step <= row["nfe"]:
                    roles[step].append(role)
            for f in row["trace"]:
                eot.append(eot_state(row,f,pos,ready,"+".join(roles[f["forward"]]) or "OTHER"))
            state_files.append(dict(**scope, native_position=pos, phase_roles=roles, frozen_relative_to_archive=True,
                                    image=row["image"], prompt=PROMPT, state_trace_sha256=digest(row["trace"])))
        if cut:
            left = row["text"][:cut["char"]]
            cut_metrics = l0.metrics(encode(left).ids,left)
            for arm in ("C0","C1","C2_oracle_length"):
                treatment = arm != "C0"
                stats = cut["prefix"] if treatment else full
                controls.append(dict(**scope,arm=arm,offline=treatment,new_forward=0,
                                     source_nfe=row["nfe"],actual_arm_nfe=MISSING if treatment else row["nfe"],
                                     nfe_saved=0,status="ARCHIVED_OFFLINE_PREFIX" if treatment else "ARCHIVED_NATIVE",
                                     text=left if treatment else row["text"], tokens=len(encode(left).ids) if treatment else len(row["ids"]),
                                     length_basis="re-encoded" if treatment else "archived native",
                                     ref_coverage=1.0,important_fact_loss_in_archive=0,
                                     same_prefix_as_C1=arm=="C2_oracle_length",**stats,
                                     **(cut_metrics if treatment else l0.metrics(row["ids"],row["text"]))))
        decisions.append(dict(**scope, C0="ARCHIVED_TRACE_AUDITED",
                              C1="MEASURED_OFFLINE" if cut else "NO_BOUNDARY",
                              C2_identity="MEASURED_OFFLINE" if cut else "NO_BOUNDARY",
                              C3="NOT_RUN_REPLAY_GATE" if cut else "NO_BOUNDARY",
                              C4="NOT_RUN_REPLAY_GATE" if cut else "NO_BOUNDARY",
                              C5="ARCHIVED_SHORT_COMPARATOR" if length==256 else "SHORT_REFERENCE"))
    for row in rows:
        ident,length,steps = case_key(row)
        if length != 256:
            continue
        short=table[ident,128,32]
        assert len(short["ids"]) <= len(row["ids"]) or row["eos_pos"] < short["eos_pos"]
        for arm, path, ids in (("C2_short_length", row, row["ids"][:len(short["ids"])]),
                               ("C5", short, short["ids"])):
            text = TK.decode(ids,skip_special_tokens=True)
            ann = annotations[case_key(path)]
            measurable = path["text"].startswith(text)
            selected = [s for s in ann if s["char_end"]<=len(text)] if measurable else []
            stats = summarize(selected) if measurable else {}
            f_ref = set(summarize(annotations[case_key(row)])["facts"])
            f_ref = {x for x in f_ref if x.startswith("F")}
            kept = f_ref.intersection(stats.get("facts", []))
            controls.append(dict(image_id=ident,L=length,S=steps,arm=arm,offline=arm!="C5",
              status="MEASURED" if measurable else "MISSING_DECODE_TEXT_ALIGNMENT",
              source_nfe=path["nfe"],actual_arm_nfe=path["nfe"] if arm=="C5" else MISSING,
              nfe_saved=0 if arm!="C5" else MISSING,new_forward=0,text=text,tokens=len(ids),
              length_basis="archived native",ref_coverage=len(kept)/len(f_ref) if f_ref and measurable else None,
              ref_coverage_scope="shared frozen F labels only; boundary-straddling propositions excluded",
              ref_facts_lost=sorted(f_ref-kept) if measurable else MISSING,
              cuts_annotated_span=any(s["char_start"]<len(text)<s["char_end"] for s in ann) if measurable else MISSING,
              **stats,**l0.metrics(ids,text)))
    freeze("bc0_frozen_panel.json", [dict(image_id=r["image_id"],image_sha256=r["image_sha256"],prompt=PROMPT,
             L=r["L"],B=r["B"],S=r["S"],native_ids=table[case_key(r)]["ids"],
             native_ids_sha256=r["native_ids_sha256"],seed=MISSING,temperature=0,
             actual_nfe=r["actual_nfe"],source=str(OUTPUT.relative_to(BASE)), trace_sha256=r["trace_sha256"]) for r in cases])
    freeze("bc0_frozen_states.json", state_files)
    for r in curves:
        q=r["quarter"]
        baseline=next(x for x in curves if case_key(x)==case_key(r) and x["quarter"]==q-1) if q>1 else {}
        r["marginal_new"]=r["cumulative_unique"]-baseline.get("cumulative_unique",0)
        r["novelty_per_token"]=r["marginal_new"]/r["window_tokens"]
        r["window_repeats"]=r["cumulative_repeat"]-baseline.get("cumulative_repeat",0)
        r["window_assessable"]=r["cumulative_assessable"]-baseline.get("cumulative_assessable",0)
    csv_out("bc0_a_paths.csv",cases)
    csv_out("bc0_a_curves.csv",curves)
    csv_out("bc0_a_propositions.csv",inventory)
    csv_out("bc0_b_states.csv",eot)
    csv_out("bc0_c_controls.csv",controls)
    csv_out("bc0_c_status.csv",decisions)
    provenance = [OUTPUT,LABELS,INVENTORY,PANEL,BASE/"E8/e8_manifest.json",BASE/"PR7-M/pr7m_fixed_granularity_results.csv",
                  BASE/"PR7-M/pr7m_top1_capacity_results.csv",BASE/"PR7-M/pr7m_semantic_propositions.jsonl",
                  BASE/"PR9-M/pr9m_frozen_states.jsonl",BASE/"PR9-M/pr9m_semantic_propositions.jsonl",
                  BASE/"PR9-M/pr9m_eot_boundary_audit.csv",BASE/"L0/l0_eos_timeline.csv"]
    save("bc0_manifest.json",dict(paths=72, independent_images=24, paired_conditions=3, new_gpu_forward=0,
        prompt=PROMPT,model=l0.read(BASE/"E8/e8_manifest.json")["model"],
        analysis_runtime=dict(python=sys.version, platform=sys.platform),seed_note="Historical generation seed not recovered; temperature=0.",
        sources={str(p.relative_to(BASE)):l0.sha(p) for p in provenance},
        implementation_sha256=l0.sha(Path(__file__)),protocol_sha256=l0.sha(HERE/"protocol.json"),
        panel_sha256=l0.sha(HERE/"bc0_frozen_panel.json"),states_sha256=l0.sha(HERE/"bc0_frozen_states.json")))
    page = ["<!doctype html><meta charset=utf-8><title>BC0</title>",
            "<style>body{max-width:1050px;margin:2rem auto;font:17px system-ui}article{border-top:1px solid #777;padding:1rem}img{width:320px}mark{background:#ffe2a9}</style><h1>BC0 图文复核</h1>",
            "<p>橙色为离线候选边界之后的文本。未标橙色的案例也保留。此面板继承 L0 的命题审阅，阶段判断使用原图。</p>"]
    for case in cases:
        ident,L,S=case_key(case)
        cut=cut_table[ident,L,S]
        text=case["text"]
        view=escape(text[:cut["char"]])+"<mark>"+escape(text[cut["char"]:])+"</mark>" if cut else escape(text)
        path=os.path.relpath(BASE/"sources/images/images"/case["image"],HERE)
        page.append(f'<article><h2>{ident} · L{L}/S{S}</h2><img loading="lazy" src="{escape(path)}"><p>{view}</p>'
                    f'<p>独立支持事实 {case["unique_supported"]}，支持事实复述 {case["repeated_supported"]}。'
                    f'边界 {case["boundary_char"]}，前缀清空轮次 {case["prefix_ready_forward"]}。</p></article>')
    (HERE/"bc0_case_review.html").write_text("\n".join(page))


if __name__=="__main__":
    main()
