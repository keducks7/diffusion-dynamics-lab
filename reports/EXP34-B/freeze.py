"""Freeze the complete C6 state inventory and descriptive comparison positions."""
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent
sys.path.insert(0, str(REPORTS / "EXP25-B"))
import replay as native


def table(p):
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(name, rows):
    with (HERE / name).open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def sha_state(state):
    return hashlib.sha256(json.dumps(state, separators=(",", ":")).encode()).hexdigest()


def read_archive(row, legacy):
    i = row["image_id"]
    if i in legacy:
        n = legacy[i]
        assert n["original_sha256"] == row["verified_sha"]
        return n
    path = native.ARCHIVE / "paths/C6" / f"{i}.json.gz"
    data = path.read_bytes()
    assert hashlib.sha256(data).hexdigest() == row["verified_sha"]
    return json.loads(gzip.decompress(data))


def note_control(f, target, pool):
    """Same input/round. Match on MASK status, writable flag and confidence."""
    own = set(target)
    remaining = {j for j in pool if f.before[j] == native.MASK and j in f.probability} - own
    result = []
    for j in sorted(own):
        eligible = [p for p in remaining if (p in f.eligible) == (j in f.eligible)]
        if not eligible or j not in f.probability:
            continue
        p = min(eligible, key=lambda p: (abs(f.probability[p] - f.probability[j]),
                                        abs(p - j), pool[p] != "AUDITED_SUPPORTED", p))
        result.append([j, p, abs(f.probability[p] - f.probability[j]), pool[p]])
        remaining.remove(p)
    return result


def main():
    native.initialize()
    history_file = native.ARCHIVE / "C6_history.json.gz"
    with gzip.open(history_file, "rt") as f:
        legacy = {str(r["image_id"]): r for r in json.load(f)}
    source = REPORTS / "EXP34-A"
    paths = {r["image_id"]: r for r in table(source / "archive_validation.csv") if r["panel"] == "COCO500"}
    events, transient = defaultdict(list), defaultdict(list)
    for r in table(source / "retrospective_events.csv"):
        if r["panel"] == "COCO500":
            events[r["image_id"]].append(r)
    for r in table(source / "candidate_outcomes.csv"):
        if r["panel"] == "COCO500" and r["outcome"] == "TRANSIENT_R3":
            transient[r["image_id"]].append(r)
    exact = defaultdict(dict)
    for r in native.read_jsonl(native.HERE / "online_candidates.jsonl.gz"):
        if r["config"] == "C6":
            exact[str(r["image_id"])][(tuple(r["positions"]), tuple(r["signature"]))] = r
    supported, excluded = defaultdict(set), defaultdict(set)
    for file in ("normal", "pure_semantic", "mixed_facts"):
        dst = supported if file == "normal" else excluded
        for r in native.read_jsonl(REPORTS / "EXP25-A/sample_bank" / f"{file}.jsonl"):
            for n in r["per_trajectory"]:
                if n["config"] == "C6":
                    dst[str(r["image_id"])].update(n["target"]["token_positions"] or [])
    coverage, event_audit, panel = [], [], []
    for i in sorted(set(events) | set(transient), key=int):
        n = read_archive(paths[i], legacy)
        frames = list(native.read_frames(n))
        sentences, alignment = native.endpoint(n)
        assert alignment == "VERIFIED_BYTE_OFFSETS"
        repeats = Counter(s.signature for s in sentences)
        normal_pool = {p: ("AUDITED_SUPPORTED" if p in supported[i] else "DESCRIPTIVE_UNREVIEWED")
                       for s in sentences if repeats[s.signature] == 1
                       for p in s.positions if p not in excluded[i]}
        blocked = {p for c in exact[i].values() for p in c["positions"]}
        normal_pool = {p: v for p, v in normal_pool.items() if p not in blocked}
        times = {p: f.step for f in frames for p in f.written}
        todo, ref_keys = defaultdict(list), set()
        for e in events.get(i, ()):
            span, ref = (json.loads(e[field]) for field in ("positions", "reference_positions"))
            begin, first, finish = (int(e[field]) for field in ("first_virtual", "first_actual", "complete"))
            sig = tuple(e["signature"].split())
            candidate = exact[i][tuple(span), sig]
            online_hit = {o[0]: o for o in candidate["observations"]}
            first_writable = candidate["first_writable"]
            first_online = int(e["first_online"])
            stages = {"virtual_first": begin, "online_first": first_online,
                      "online_second_consecutive": next((t for t in sorted(online_hit) if t-1 in online_hit), None),
                      "first_writable_online": first_writable,
                      "first_writable_physical": next(f.step for f in frames if set(span) & f.eligible),
                      "first_write": first, "complete": finish}
            # Every reference component is read before its true write. Its whole span
            # can have different write times. Same-ID correspondence is tracked explicitly.
            same_id = {t: r for t, r in zip(span, ref) if n["ids"][t] == n["ids"][r]} if len(span) == len(ref) else {}
            ref_tag = f'{i}:{ref[0]}:{ref[-1]}'
            if ref_tag not in ref_keys:
                ref_keys.add(ref_tag)
                for t in sorted({times[p] for p in ref}):
                    todo[t].append(dict(id=ref_tag, role="reference", q=[p for p in ref if times[p] == t],
                                        reference=[], stages=["reference_write"]))
            event_audit.append(dict(image=i, event=e["record_id"], target=e["target_text"], ref_text=e["reference_text"],
                                    target_pos=json.dumps(span), reference_pos=json.dumps(ref), ref_tag=ref_tag,
                                    reference_first=min(times[p] for p in ref), reference_last=max(times[p] for p in ref),
                                    **stages, online_before_first=first_online < first,
                                    writable_first_before_first=first_writable is not None and first_writable < first,
                                    n_identical_aligned_ids=len(same_id)))
            steps = set(range(min(first, max(1, begin-1)), finish+1)) | {stages["first_writable_physical"]}
            for t in sorted(steps):
                f = frames[t-1]
                q = [p for p in span if f.before[p] == native.MASK]
                if not q:
                    continue
                role = dict(id=e["record_id"], role="target", q=q, reference=ref,
                            ref_pairs=[[p, same_id[p], times[same_id[p]]] for p in q if p in same_id],
                            ref_tag=ref_tag, online=t in online_hit,
                            stage_prewrite=t < first, offset=t-begin,
                            stages=[s for s, step in stages.items() if step == t])
                todo[t].append(role)
                peers = note_control(f, q, normal_pool)
                if peers:
                    todo[t].append(dict(id=e["record_id"], role="matched_control", q=[p[1] for p in peers],
                                        matches=peers, reference=ref, stages=role["stages"], offset=t-begin))
        for c in transient.get(i, ()):
            span = json.loads(c["positions"])
            sig = tuple(json.loads(c["signature"]))
            cand = exact[i][tuple(span), sig]
            hits = {o[0]: o for o in cand["observations"]}
            first, end = cand["first"], cand["last"]
            last = min(len(frames),end+1)
            for t in range(max(1, first-1), last+1):
                f = frames[t-1]
                q = [p for p in span if f.before[p] == native.MASK]
                if not q:
                    continue
                previous_references = [op[2] for tn,op in hits.items() if tn <= t]
                ref = previous_references[-1] if previous_references else []
                stages = [tag for tag, step in (
                    ("virtual_first", first), ("first_writable_online",cand["first_writable"]),
                    ("last_lexical_hit",end), ("first_absent_after_last",end+1)) if t==step]
                todo[t].append(dict(id=c["record_id"], role="transient", q=q, reference=ref,
                                    offset=t-first, online=t in hits, stages=stages))
        seen = set()
        states = []
        for t, tasks in sorted(todo.items()):
            f = frames[t-1]
            state = sha_state(f.before)
            assert state not in seen
            seen.add(state)
            states.append(dict(step=t, sha=state, block=f.block, tasks=tasks))
        panel.append(dict(image_id=int(i), archive_sha=paths[i]["verified_sha"], historic=i in legacy,
                          image_sha=n["image_sha256"], states=states))
        coverage.append(dict(image=i, events=len(events.get(i, ())), transients=len(transient.get(i, ())), states=len(states),
                             requests=sum(len(r["tasks"]) for r in states),
                             unique_queries=sum(len({q for task in r["tasks"] for q in task["q"]}) for r in states),
                             ordinary_pool=len(normal_pool), legacy=i in legacy))
    assert len(events) == 80 and len(event_audit) == 408
    assert sum(e["online_before_first"] for e in event_audit) == 234
    assert sum(e["writable_first_before_first"] for e in event_audit) == 152
    assert sum(r["transients"] for r in coverage) == 77
    (HERE / "panel.json").write_text(json.dumps(panel, separators=(",", ":"))+"\n")
    write_csv("coverage_plan.csv", coverage)
    write_csv("event_stage_audit.csv", event_audit)
    print(dict(images=len(panel), native_states=sum(r["states"] for r in coverage),
               unique_state_queries=sum(r["unique_queries"] for r in coverage),
               requests=sum(r["requests"] for r in coverage)))


if __name__ == "__main__":
    main()
