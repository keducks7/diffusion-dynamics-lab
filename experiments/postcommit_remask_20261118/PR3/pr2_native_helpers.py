"""Run PR2's isolated pure-threshold commit rule in the pinned native sampler."""
import argparse
from hashlib import sha256
import gzip
import inspect
import json
import os
from pathlib import Path
import socket
from textwrap import dedent
from time import perf_counter

import torch
from runtime_e8 import load, prefill

ROOT = Path(__file__).resolve().parent
MASK, EOT = 126336, 126348
BANNED = {126081, 126080, 126346, 126347, MASK}
TAU = 0.90
NATIVE_TOPK = """for j in range(confidence.shape[0]):
                        _, select_index = torch.topk(confidence[j], k=num_transfer_tokens[j, i])
                        transfer_index[j, select_index] = True"""
POLICY = """transfer_index = pr2_policy(x, x0, logits, confidence, inputs_embeds.shape[1], gen_length)"""


def write(path, value):
    temporary = path.with_suffix(".tmp")
    if path.suffix == ".gz":
        with gzip.open(temporary, "wt", compresslevel=3) as handle:
            json.dump(value, handle, allow_nan=False, separators=(",", ":"))
    else:
        temporary.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n")
    temporary.replace(path)


def digest(tensor):
    return sha256(tensor.detach().contiguous().view(torch.uint8).cpu().numpy()).hexdigest()


def sampler(model, policy):
    native = inspect.unwrap(model.generate_with_embeds)
    source = inspect.getsource(native)
    assert source.count(NATIVE_TOPK) == 1
    assert source.count("transfer_index = torch.zeros_like(x0, dtype=torch.bool, device=x0.device)") == 1
    stub = "transfer_index = torch.zeros_like(x0, dtype=torch.bool, device=x0.device)\n                    " + NATIVE_TOPK
    namespace = dict(native.__globals__, pr2_policy=policy)
    patched = dedent(source.replace(stub, POLICY))
    exec(compile(patched, "<PR2 transfer selection only>", "exec"), namespace)
    return namespace[native.__name__].__get__(model)


class Trace:
    def __init__(self, model, reference):
        self.reference = reference
        self.frames = []
        self.f1 = None
        self.layer31_hash = None
        self.model_forwards = 0
        self.geometry = {}
        self.capture_start = perf_counter()
        self.trace_seconds = 0.0

    def begin(self, module, args, kwargs):
        self.model_forwards += 1
        assert kwargs.get("past_key_values") is None
        assert kwargs.get("attention_mask") is None
        assert "inputs_embeds" in kwargs

    def first_last_layer(self, model, args, result):
        if self.model_forwards == 1:
            self.layer31_hash = digest(result[0][0, -self.reference["L"]:])

    def capture(self, x, x0, logits, confidence, start, length):
        now = perf_counter()
        end = start + length
        before = x[0, start:end].tolist()
        predicted = x0[0, start:end].tolist()
        masked = [j for j, token in enumerate(before) if token == MASK]
        raw = logits[0, start:end]
        conf = confidence[0, start:end]
        legal = torch.isfinite(conf)
        assert legal.any()
        effective_end = before.index(EOT) if EOT in before else length
        eligible = [j for j in masked if j < effective_end]
        assert legal.nonzero().flatten().tolist() == eligible
        invalid = [j for j in eligible if predicted[j] in BANNED]
        if invalid:
            raise ValueError(f"Illegal eligible Top-1 candidates at {invalid}")
        selected = legal & (conf >= TAU)
        confident = int(selected.sum())
        fallback = confident == 0
        if fallback:
            # torch.argmax chooses the lowest index in an exact tie.
            selected[conf.argmax()] = True
        positions = selected.nonzero().flatten().tolist()
        probs = {}
        for offset in range(0, len(masked), 16):
            group = masked[offset:offset + 16]
            distribution = raw[group].float().log_softmax(-1)
            finite = distribution.nan_to_num(neginf=-1e30)
            p = distribution.exp()
            entropy = -(p * finite).sum(-1)
            top, indices = distribution.topk(5, dim=-1)
            top_p = top.exp()
            raw64 = raw[group].double()
            p_max = (raw64.max(-1).values - raw64.logsumexp(-1)).exp().tolist()
            for j, ids, values, h, delta, p_exact in zip(
                    group, indices.tolist(), top_p.tolist(), entropy.tolist(),
                    (top[:, 0] - top[:, 1]).tolist(), p_max, strict=True):
                probs[j] = dict(pos=j, native_top1=predicted[j], top_ids=ids, top_probs=values, entropy=h,
                                margin_logit=delta, margin_probability=values[0] - values[1], p_max=p_exact)
        if not self.frames:
            reference = self.reference
            original = {p["pos"]: p for p in reference["prediction_rows"]}
            actual = probs
            checks = dict(before_equal=before == reference["before"],
                          prefill_equal=self.geometry["prompt_embedding_sha256"] == reference["prefill_sha"],
                          geometry_equal=all(self.geometry[k] == reference["geometry"][k] for k in reference["geometry"]),
                          current_top1_equal=[[j, predicted[j]] for j in masked] == reference["native_candidates"],
                          top5_ids_equal=set(actual) == set(original) and all(actual[j]["top_ids"] == original[j]["top_ids"] for j in actual),
                          layer31_bytes_equal=self.layer31_hash == reference["layer31_sha256"],
                          exact_fixed_logit_witness=None if reference["probe_sha"] is None else digest(raw) == reference["probe_sha"],
                          entropy_max_abs_delta=max(abs(actual[j]["entropy"] - original[j]["entropy"]) for j in actual),
                          top5_probability_max_abs_delta=max(abs(a-b) for j in actual for a,b in zip(actual[j]["top_probs"],original[j]["top_probs"])),
                          post_filter_logits_sha256=digest(raw), layer31_sha256=self.layer31_hash,
                          fixed_f1_planned=reference["fixed_planned"], threshold_f1_planned=positions,
                          fixed_f1_path=reference["path"])
            required = ("before_equal", "geometry_equal", "prefill_equal", "current_top1_equal", "top5_ids_equal", "layer31_bytes_equal")
            checks["pass"] = all(checks[key] for key in required) and checks["exact_fixed_logit_witness"] is not False and (
                max(checks["entropy_max_abs_delta"], checks["top5_probability_max_abs_delta"]) <= 1e-5)
            self.f1 = checks
            if not checks["pass"]:
                raise ValueError("Archived fixed quota F1 equivalence failed")
        virtual = [predicted[j] if token == MASK else token for j, token in enumerate(before)]
        planned = before.copy()
        for j in positions:
            planned[j] = predicted[j]
        self.frames.append(dict(forward=self.model_forwards, before=before, virtual=virtual, planned=planned,
                                after=planned, native_candidates=[[j, predicted[j]] for j in masked],
                                mask_fraction=len(masked) / length, eligible_mask_count=len(eligible), positions=positions,
                                proposed=[predicted[j] for j in positions], native_committed_confidence=conf[positions].tolist(),
                                threshold_qualified=confident, fallback=fallback,
                                predictions=list(probs.values())))
        self.trace_seconds += perf_counter() - now
        transfer = torch.zeros_like(x, dtype=torch.bool)
        transfer[0, start:end] = selected
        return transfer


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--length", type=int, choices=[128, 256], required=True)
    args = parser.parse_args()
    length = args.length
    plan_path = ROOT / "threshold_plan.json"
    plan = json.loads(plan_path.read_text())
    assert sha256(plan_path.read_bytes()).hexdigest() == (ROOT / "threshold_plan.sha256").read_text().strip()
    assert plan["tau"] == TAU and len(plan["panel"]) == 8
    output = ROOT / f"L{length}"
    output.mkdir(exist_ok=False)
    started = perf_counter()
    tokenizer, model, processor = load(plan)
    load_seconds = perf_counter() - started
    geom = plan["f1"][str(length)]
    for row in plan["panel"]:
        state = row["image_id"]
        out = output / f"{state}.json.gz"
        trace = Trace(model, geom[str(state)])
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        try:
            embeds, geometry = prefill(model, tokenizer, processor, row)
            torch.cuda.synchronize()
            prefill_seconds = perf_counter() - start
            trace.geometry = geometry
            generate = sampler(model, trace.capture)
            forward_hook = model.model.register_forward_pre_hook(trace.begin, with_kwargs=True)
            hidden_hook = model.model.layers[31].register_forward_hook(trace.first_last_layer)
            try:
                result = generate(embeds, steps=length, gen_length=length, block_length=length, temperature=0.0,
                                  tokenizer=tokenizer, stopping_criteria=["<|eot_id|>"])
            finally:
                hidden_hook.remove()
                forward_hook.remove()
            torch.cuda.synchronize()
            assert 0 < trace.model_forwards == len(trace.frames) <= length
            raw = trace.frames[-1]["after"]
            end = raw.index(EOT) if EOT in raw else length
            ids = result[0].tolist()
            assert ids == raw[:end] and MASK not in ids and not BANNED.intersection(ids)
            prior = [MASK] * length
            for frame in trace.frames:
                assert frame["before"] == prior and frame["positions"]
                for j in frame["positions"]:
                    assert prior[j] == MASK
                    prior[j] = frame["planned"][j]
                assert prior == frame["after"]
            record = dict(status="COMPLETE", path=f"T90_{row['panel_index']:02}_L{length}", image_id=state,
                          L=length, B=length, S=None, tau=TAU, trace=trace.frames,
                          f1=trace.f1, ids=ids, raw_ids=raw, text=tokenizer.decode(ids, skip_special_tokens=True),
                          nfe=trace.model_forwards, eot_position=end if end < length else None,
                          eot_first_commit=next((f["forward"] for f in trace.frames if EOT in f["after"]), None),
                          outside_effective_end_masks=raw[end:].count(MASK),
                          prefill_seconds=prefill_seconds, total_path_seconds=perf_counter() - start,
                          observer_seconds=trace.trace_seconds, load_seconds=load_seconds,
                          peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
                          peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                          geometry=geometry, host=socket.gethostname(), gpu=os.environ["CUDA_VISIBLE_DEVICES"],
                          model_runtime=torch.__version__)
            write(out, record)
            print(state, length, trace.model_forwards, sum(f["fallback"] for f in trace.frames), flush=True)
        except Exception as error:
            write(output / f"{state}.failed.json", dict(status="FAILED", image_id=state, L=length,
                error=repr(error), f1=trace.f1, trace=trace.frames, nfe=trace.model_forwards))
            raise
    write(output / "complete.json", dict(length=length, completed=8, model_load_seconds=load_seconds))


if __name__ == "__main__":
    main()
