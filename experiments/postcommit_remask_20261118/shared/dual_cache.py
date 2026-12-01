"""Pin prefix and suffix KV while recomputing the current block at each step.

Adapted to the project's LLaDA-V attention and native S32 decode schedule.
Fast-dLLM v1 refreshes a full cache at the start of each block, then replaces
the active slice: https://github.com/NVlabs/Fast-dLLM/blob/main/v1/llada/generate.py
"""
import importlib

import torch
import torch.nn.functional as F

from prefix_sampler import PrefixSampler


class DualCache(PrefixSampler):
    dual = True

    def _attention(self, attention, layer):
        native = importlib.import_module(type(attention).__module__)

        def forward(hidden_states, attention_mask=None, position_ids=None,
                    past_key_value=None, output_attentions=False, use_cache=False, **kwargs):
            assert not use_cache and past_key_value is None and not output_attentions
            batch, query_count, _ = hidden_states.shape
            assert batch == 1
            positions = torch.arange(self.offset, self.offset + query_count, device=hidden_states.device)
            assert position_ids is not None and torch.equal(position_ids, positions[None])

            q = attention.q_proj(hidden_states).view(batch, query_count, attention.num_heads, attention.head_dim).transpose(1, 2)
            k = attention.k_proj(hidden_states).view(batch, query_count, attention.num_key_value_heads, attention.head_dim).transpose(1, 2)
            v = attention.v_proj(hidden_states).view(batch, query_count, attention.num_key_value_heads, attention.head_dim).transpose(1, 2)
            cos, sin = attention.rotary_emb(v, position_ids)
            q, k = native.apply_rotary_pos_emb(q, k, cos, sin)

            if self.build:
                assert self.offset == 0 and query_count >= self.length
                self.kv[layer] = (k.contiguous(), v.contiguous())
            else:
                k_full, v_full = self.kv[layer]
                assert query_count == self.block and self.offset == self.prefix_length
                current = slice(self.offset, self.offset + query_count)
                k_full[:, :, current].copy_(k)
                v_full[:, :, current].copy_(v)
                k, v = k_full, v_full
            key_count = k.shape[-2]
            self.q_tokens += query_count
            self.kv_tokens += key_count
            if layer == 0:
                self.events[-1].update(q_length=query_count, kv_length=key_count, query_offset=self.offset)
            out = F.scaled_dot_product_attention(
                q, native.repeat_kv(k, attention.num_key_value_groups),
                native.repeat_kv(v, attention.num_key_value_groups),
                attn_mask=None, dropout_p=0.0, is_causal=False,
            )
            out = out.transpose(1, 2).contiguous().reshape(batch, query_count, attention.hidden_size)
            return attention.o_proj(out), None, None

        return forward
