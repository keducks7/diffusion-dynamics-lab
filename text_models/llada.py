"""Thin local-only adapter around the unchanged official LLaDA generator."""
import hashlib
import importlib.util
import json
from pathlib import Path
from experiments.our_study.protocol import ROOT, checkpoint_errors, project_path, validate


class LLaDAAdapter:
    key = "llada"
    mask_id = 126336

    def __init__(self, config):
        self.config = validate(config)
        if config["model"] != self.key:
            raise ValueError(f"{type(self).__name__} requires {self.key}")

    def generator_path(self):
        return ROOT / "text_models/upstream" / self.key / "generate.py"

    def load_generator(self):
        path = self.generator_path()
        manifest = json.loads((ROOT / "text_models/upstream/sources.json").read_text())[self.key]
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["sha256"]:
            raise ValueError("Official generator checksum mismatch")
        spec = importlib.util.spec_from_file_location(f"_our_study_official_{self.key}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.generate

    def load(self):
        errors = checkpoint_errors(self.config["checkpoint"])
        if errors:
            raise FileNotFoundError("; ".join(errors))
        import torch
        from transformers import AutoConfig, AutoModel, AutoTokenizer
        path = str(project_path(self.config["checkpoint"]))
        model_config = AutoConfig.from_pretrained(path, trust_remote_code=True, local_files_only=True)
        model_config.use_cache = False
        self.tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True, local_files_only=True)
        if self.tokenizer.mask_token_id is not None and self.tokenizer.mask_token_id != self.mask_id:
            raise ValueError("Checkpoint mask token does not match this official adapter")
        self.model = AutoModel.from_pretrained(path, config=model_config, trust_remote_code=True,
                                              local_files_only=True, torch_dtype=getattr(torch, self.config["dtype"]))
        self.model.to(self.config["device"]).eval()
        self.generate_official = self.load_generator()
        return self

    def messages(self, prompt):
        return [{"role": "user", "content": prompt}]

    def generate(self, prompt):
        import torch
        g = self.config["generation"]
        rendered = self.tokenizer.apply_chat_template(self.messages(prompt), add_generation_prompt=True, tokenize=False)
        encoded = self.tokenizer(rendered, add_special_tokens=False, return_tensors="pt")
        ids = encoded["input_ids"].to(self.model.device)
        if (ids == self.mask_id).any():
            raise ValueError("Prompt contains the model mask token")
        limits = [getattr(self.model.config, k, None) for k in ("max_position_embeddings", "max_sequence_length")]
        limits = [v for v in limits if isinstance(v, int) and v > 0]
        if limits and ids.shape[1] + g["gen_length"] > min(limits):
            raise ValueError("Prompt plus generation exceeds model context length")
        kwargs = {k: g[k] for k in ("steps", "gen_length", "block_length", "temperature", "cfg_scale", "remasking")}
        with torch.no_grad():
            out = self.generate_official(self.model, ids, mask_id=self.mask_id, **kwargs)
        if out.shape[1] != ids.shape[1] + g["gen_length"]:
            raise RuntimeError("Official generator returned unexpected length")
        return {"prompt_token_ids": ids[0].tolist(), "rendered_prompt": rendered,
                "raw_ids": out[0, ids.shape[1]:].tolist()}
