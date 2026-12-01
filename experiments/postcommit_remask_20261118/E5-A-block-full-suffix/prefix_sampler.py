"""LLaDA-V PrefixCache adaptation with explicit attention scope; no DualCache.

All four arms use the same sampler/attention arithmetic. Original model methods
are restored on exit. No weights, training, feature-cache hooks or repeat bans.
"""
from contextlib import contextmanager
import importlib
import time
import torch
import torch.nn.functional as F

MASK = 126336
FORBIDDEN = (126081, 126080, 126346, 126347)


class PrefixSampler:
    def __init__(self, model, cache=False, block=32, length=256,
                 visibility="prefix_current", refresh_interval=0):
        if length % block or block <= 0 or refresh_interval < 0:
            raise ValueError("Invalid block/refresh configuration")
        if visibility not in ("prefix_current", "full_suffix"):
            raise ValueError(visibility)
        self.model, self.cache = model, cache
        self.block, self.length = block, length
        self.visibility, self.refresh_interval = visibility, refresh_interval
        self.offset = self.prefix_length = 0
        self.build = False
        self.kv = {}
        self.events = []
        self.q_tokens = self.kv_tokens = 0

    @contextmanager
    def installed(self):
        originals = []
        try:
            for i, layer in enumerate(self.model.model.layers):
                attention = layer.self_attn
                originals.append((attention, attention.forward))
                attention.forward = self._attention(attention, i)
            yield self
        finally:
            for attention, forward in originals:
                attention.forward = forward
            self.kv.clear()

    def _attention(self, a, layer):
        # Import native RoPE and grouped-KV helpers from this exact runtime.
        native = importlib.import_module(type(a).__module__)

        def forward(hidden_states, attention_mask=None, position_ids=None,
                    past_key_value=None, output_attentions=False,
                    use_cache=False, **kwargs):
            if use_cache or past_key_value is not None or output_attentions:
                raise ValueError("Only explicit prefix cache, no HF cache/attentions")
            b, n, _ = hidden_states.shape
            assert b == 1
            q = a.q_proj(hidden_states).view(b, n, a.num_heads, a.head_dim).transpose(1, 2)
            k = a.k_proj(hidden_states).view(b, n, a.num_key_value_heads, a.head_dim).transpose(1, 2)
            v = a.v_proj(hidden_states).view(b, n, a.num_key_value_heads, a.head_dim).transpose(1, 2)
            expected = torch.arange(self.offset, self.offset+n, device=hidden_states.device)[None]
            if position_ids is None or not torch.equal(position_ids, expected):
                raise AssertionError("RoPE positions must be absolute, with no double offset")
            cos, sin = a.rotary_emb(v, position_ids)
            q, k = native.apply_rotary_pos_emb(q, k, cos, sin)
            if self.cache:
                if self.build:
                    assert self.offset == 0
                    self.kv[layer] = (k[:, :, :self.prefix_length].clone(),
                                      v[:, :, :self.prefix_length].clone())
                else:
                    pk, pv = self.kv[layer]
                    assert pk.shape[-2] == self.offset == self.prefix_length
                    k, v = torch.cat((pk, k), -2), torch.cat((pv, v), -2)
            kn = k.shape[-2]
            self.q_tokens += n
            self.kv_tokens += kn
            if layer == 0:
                self.events[-1].update(q_length=n, kv_length=kn, query_offset=self.offset)
            # Inputs have already been truncated to the chosen visibility.
            # Every visible key is available within the bidirectional block.
            out = F.scaled_dot_product_attention(
                q, native.repeat_kv(k, a.num_key_value_groups),
                native.repeat_kv(v, a.num_key_value_groups),
                attn_mask=None, dropout_p=0.0, is_causal=False)
            return a.o_proj(out.transpose(1, 2).contiguous().reshape(b, n, a.hidden_size)), None, None
        return forward

    @torch.inference_mode()
    def generate(self, inputs_embeds, tokenizer, stop_ids):
        assert not self.model.training
        assert inputs_embeds.shape[0] == 1
        self.kv.clear()
        self.events = []
        self.q_tokens = self.kv_tokens = 0
        device = inputs_embeds.device
        p = inputs_embeds.shape[1]
        ids = torch.full((1, self.length), MASK, device=device, dtype=torch.long)
        mask_embed = self.model.model.embed_tokens(torch.tensor([MASK], device=device))
        embeds = torch.cat((inputs_embeds, mask_embed[None].expand(1, self.length, -1).clone()), 1)
        stop = self.length
        eos_found = False
        started = time.monotonic()
        for block_start in range(0, self.length, self.block):
            if block_start >= stop:
                break
            end = block_start+self.block
            self.prefix_length = p+block_start
            self.kv.clear()
            step = 0
            while True:
                valid = ids[0, block_start:min(end, stop)].eq(MASK)
                if not valid.any():
                    break
                self.build = self.cache and (step == 0 or
                    (self.refresh_interval > 0 and step % self.refresh_interval == 0))
                self.offset = 0 if not self.cache or self.build else self.prefix_length
                visible_end = p+end if self.visibility == "prefix_current" else p+self.length
                event = dict(forward=len(self.events)+1, block=block_start//self.block,
                             block_start=block_start, block_end=end,
                             visible_end=visible_end-p, prefix_refresh=self.build)
                self.events.append(event)
                h = self.model.model(
                    inputs_embeds=embeds[:, self.offset:visible_end],
                    position_ids=torch.arange(self.offset, visible_end, device=device)[None],
                    use_cache=False, return_dict=True).last_hidden_state
                local = p+block_start-self.offset
                logits = self.model.lm_head(h[:, local:local+self.block]).float()
                for token in FORBIDDEN:
                    if token < logits.shape[-1]:
                        logits[..., token] = -float("inf")
                candidates = logits.argmax(-1)
                probs = F.softmax(logits.to(torch.float64), -1)
                confidence = probs.gather(-1, candidates[..., None]).squeeze(-1)
                editable = ids[:, block_start:end].eq(MASK)
                if stop < end:
                    editable[:, max(0, stop-block_start):] = False
                confidence = confidence.masked_fill(~editable, -float("inf"))
                pos = int(torch.topk(confidence[0], k=1).indices[0])
                token = int(candidates[0, pos])
                if token == MASK or not torch.isfinite(confidence[0, pos]):
                    raise RuntimeError("No finite non-Mask candidate; preserve partial")
                absolute = block_start+pos
                assert absolute < stop and ids[0, absolute] == MASK
                ids[0, absolute] = token
                embeds[0, p+absolute] = self.model.model.embed_tokens(ids[0, absolute])
                event.update(position=absolute, token=token, confidence=float(confidence[0, pos]))
                if token in stop_ids and absolute < stop:
                    stop, eos_found = absolute, True
                step += 1
                if step > self.block or len(self.events) > self.length:
                    raise AssertionError("Exceeded single-token generation budget")
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        full = ids[0].tolist()
        trimmed = full[:stop]
        assert MASK not in trimmed
        return dict(ids=trimmed, full_ids=full, nfe=len(self.events),
                    text=tokenizer.decode(trimmed, skip_special_tokens=True),
                    eos_found=eos_found, eos_position=stop if eos_found else None,
                    reached_length_limit=not eos_found, seconds=time.monotonic()-started,
                    layer_query_tokens=self.q_tokens, layer_kv_tokens=self.kv_tokens,
                    trace=self.events, extra_validation_nfe=0)
