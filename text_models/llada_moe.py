"""Separate MoE adapter; uses the official no-speedup snippet, no expert inspection."""
from .llada import LLaDAAdapter


class LLaDAMoEAdapter(LLaDAAdapter):
    key = "llada_moe"
    mask_id = 156895

    def messages(self, prompt):
        # Matches the official model card's Transformers example.
        return [{"role": "system", "content": "You are a helpful AI assistant."},
                {"role": "user", "content": prompt}]
