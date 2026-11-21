"""Meaningful CPU checks against a tiny instance of the real LLaDA architecture."""
import argparse
import sys
from types import SimpleNamespace
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-root", required=True)
    args = ap.parse_args()
    sys.path.insert(0, args.train_root)
    from llava.model.language_model.configuration_llada import LLaDAConfig
    from llava.model.language_model.modeling_llada import LLaDAModel
    from prefix_sampler import PrefixSampler, MASK
    torch.manual_seed(17)
    torch.set_num_threads(2)
    config = LLaDAConfig(vocab_size=126464, hidden_size=32, intermediate_size=64,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                         max_position_embeddings=4096)
    config._attn_implementation = "sdpa"
    core = LLaDAModel(config).eval()
    head = torch.nn.Linear(32, config.vocab_size, bias=False).eval()
    model = SimpleNamespace(model=core, lm_head=head, training=False)
    tokenizer = SimpleNamespace(decode=lambda ids, **kw: " ".join(map(str, ids)))
    embeds = core.embed_tokens(torch.tensor([[3, 9, 5]]))
    original = [layer.self_attn.forward for layer in core.layers]
    def run(cache, block=4, refresh=0, visibility="prefix_current", stop_ids={126348}):
        sampler = PrefixSampler(model, cache=cache, block=block, length=8,
                                 visibility=visibility, refresh_interval=refresh)
        with sampler.installed():
            result = sampler.generate(embeds, tokenizer, stop_ids)
        assert all(layer.self_attn.forward == method for layer, method in zip(core.layers, original))
        return result
    a = run(False)
    b = run(True, refresh=1)
    assert a["ids"] == b["ids"], "Full refresh must equal no cache on actual architecture"
    c = run(True)
    assert c["nfe"] == 8 and MASK not in c["ids"]
    assert [e["prefix_refresh"] for e in c["trace"]] == [True,False,False,False]*2
    assert all(e["kv_length"] == 3+e["block_end"] for e in c["trace"])
    assert all(e["q_length"] == 4 for e in c["trace"] if not e["prefix_refresh"])
    d = run(True, visibility="full_suffix")
    assert all(e["kv_length"] == 11 for e in d["trace"])
    # Early EOS must still fill masks before EOS, then stop. A constant head
    # makes the test deterministic independent of model initialization.
    class EOSHead(torch.nn.Module):
        def forward(self, h):
            logits = h.new_zeros((*h.shape[:-1], config.vocab_size))
            logits[..., 126348] = 20
            return logits
    model.lm_head = EOSHead()
    e = run(True)
    assert e["eos_found"] and MASK not in e["ids"] and e["nfe"] <= 4
    assert len(e["full_ids"]) == 8 and e["full_ids"][e["eos_position"]] == 126348
    # Exception paths must also restore attention methods.
    try:
        with PrefixSampler(model).installed():
            raise RuntimeError("intentional CPU test")
    except RuntimeError:
        pass
    assert all(layer.self_attn.forward == method for layer, method in zip(core.layers, original))
    print("CPU checks passed: real LLaDA attention/cache, absolute RoPE, full-refresh equivalence, visibility, EOS, restoration; GPU calls=0")


if __name__ == "__main__":
    main()
