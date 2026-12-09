"""Four frozen native Top1 L64 paths with an observe-only write hook."""
from hashlib import sha256
import inspect
import json
from pathlib import Path
from textwrap import dedent
from time import perf_counter

import torch

from runtime_e8 import load, prefill
from pr2_native_helpers import EOT, MASK, BANNED, write

ROOT = Path(__file__).resolve().parent


def observer_generator(model, record):
    native = inspect.unwrap(model.generate_with_embeds)
    source = inspect.getsource(native)
    original = "x_embeds[transfer_index] = x0_embeds[transfer_index]"
    assert source.count(original) == 1
    call = "record(x, x0, logits, confidence, transfer_index, inputs_embeds.shape[1], gen_length, mask_index, x_embeds, x0_embeds)"
    source = source.replace(original, call + "\n                    " + original)
    env = dict(native.__globals__, record=record)
    exec(compile(dedent(source), "<read-only PR7-M observer>", "exec"), env)
    return env[native.__name__].__get__(model)


@torch.inference_mode()
def main():
    plan = json.loads((ROOT / "run_plan.json").read_text())
    assert sha256((ROOT / "run_plan.json").read_bytes()).hexdigest() == (ROOT / "run_plan.sha256").read_text().strip()
    assert sha256((ROOT / "pr7m_frozen_image_panel.json").read_bytes()).hexdigest() == plan["panel_sha256"]
    m0 = json.loads((ROOT.parent / "PR6-R/worker_results/complete.json").read_text())
    assert len(m0["validation"]) == 10 and all(r["pass_exact"] for r in m0["validation"].values())
    assert m0["result_count"] == 20
    out = ROOT / "worker_results"
    out.mkdir()
    tokenizer, model, processor = load(plan)
    for case in plan["cases"]:
        row = case["image"]
        started = perf_counter()
        prompt, geometry = prefill(model, tokenizer, processor, row)
        torch.cuda.synchronize()
        vision = perf_counter()-started
        assert geometry["prompt_embedding_sha256"] == case["prefill_sha"]
        frames, forwards = [], []
        observe_seconds = 0.0

        def count(module, args, kwargs):
            assert kwargs.get("past_key_values") is None and kwargs.get("attention_mask") is None
            assert "inputs_embeds" in kwargs
            forwards.append(True)

        def record(x, predicted, logits, confidence, transfer, start, length, masks, embeds, next_embeds):
            nonlocal observe_seconds
            then = perf_counter()
            assert length == 64 and start == prompt.shape[1]
            prefix = transfer[0, :start].nonzero().flatten()
            if prefix.numel():
                assert torch.isneginf(confidence[0, prefix]).all() and not masks[0, prefix].any()
                assert torch.equal(x[0, prefix], predicted[0, prefix])
                assert torch.equal(embeds[0, prefix], next_embeds[0, prefix])
            before = x[0, start:start+length].tolist()
            after = before.copy()
            candidates = predicted[0, start:start+length].tolist()
            positions = transfer[0, start:start+length].nonzero().flatten().tolist()
            assert len(positions) == 1 and before[positions[0]] == MASK and candidates[positions[0]] != MASK
            after[positions[0]] = candidates[positions[0]]
            idx = [j for j,v in enumerate(before) if v == MASK]
            lp = logits[0, [start+j for j in idx]].float().log_softmax(-1)
            top_logp, top_ids = lp.topk(5, dim=-1)
            eot = lp[:, EOT]
            frames.append(dict(forward=len(forwards),before=before,after=after,actual_writes=positions,
              native_candidates=[[j,candidates[j]] for j in idx], mask_positions=idx,
              top_ids=top_ids.tolist(),top_probs=top_logp.exp().tolist(),
              entropy=(-(lp.exp()*lp.nan_to_num(neginf=-1e30)).sum(-1)).tolist(),
              margin=(top_logp[:,0]-top_logp[:,1]).tolist(), eot_probability=eot.exp().tolist(),
              eot_rank=(1+(lp>eot[:,None]).sum(-1)).tolist()))
            observe_seconds += perf_counter()-then

        observer = observer_generator(model, record)
        hook = model.model.register_forward_pre_hook(count, with_kwargs=True)
        torch.cuda.reset_peak_memory_stats()
        started = perf_counter()
        try:
            output = observer(prompt, steps=64, gen_length=64, block_length=64, temperature=0.0,
                              tokenizer=tokenizer, stopping_criteria=["<|eot_id|>"])
        finally:
            hook.remove()
        torch.cuda.synchronize()
        nfe = len(forwards)
        assert 0 < nfe == len(frames) <= 64
        assert frames[0]["before"] == [MASK]*64
        assert all(a["after"] == b["before"] for a,b in zip(frames,frames[1:]))
        raw = frames[-1]["after"]
        first_eot = next(([r["forward"], r["after"].index(EOT)] for r in frames if EOT in r["after"]), [None,None])
        ids = output[0].tolist()
        assert ids == (raw[:raw.index(EOT)] if EOT in raw else raw)
        assert MASK not in ids and not set(ids)&BANNED
        record_out = dict(image_id=row["image_id"],L=64,B=64,S=64,status="COMPLETE",ids=ids,
                          raw_ids=raw,text=tokenizer.decode(ids,skip_special_tokens=True),first_eot=first_eot,
                          nfe=nfe,geometry=geometry,trace=frames,seconds=perf_counter()-started,
                          vision_seconds=vision,observer_seconds=observe_seconds,
                          peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
        write(out / f"{row['image_id']}_L64_Top1.json.gz",record_out)
        print(row["image_id"],"COMPLETE",nfe, flush=True)
    write(out/"complete.json",dict(status="COMPLETE",path_count=4, added_regression_forward=0))


if __name__ == "__main__":
    main()
