"""Model adapter for the repository's lmms-eval generation protocol."""
import copy
import gzip
import hashlib
import json
import random
from pathlib import Path
import numpy as np
import torch
from lmms_eval.api.model import lmms
from prefix_sampler import PrefixSampler


class VisualPrefixModel(lmms):
    def __init__(self, pretrained, out, condition, visibility="prefix_current", refresh_interval=32):
        super().__init__()
        from llava.model.builder import load_pretrained_model
        self.tokenizer, self.model, self.processor, _ = load_pretrained_model(
            pretrained, None, "llava_llada", device_map="cuda:0", attn_implementation="sdpa")
        self.model.eval()
        self._model = self.model  # lmms-eval's cleanup contract
        self.config = self.model.config
        self.condition = condition
        self.length = condition["length"]
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.sampler = PrefixSampler(self.model, cache=condition["cache"],
                                     block=condition["block"], length=self.length, visibility=visibility,
                                     refresh_interval=refresh_interval)
        self.stop_ids = {self.tokenizer.convert_tokens_to_ids("<|eot_id|>")}
        assert self.stop_ids == {126348}, "Pinned LLaDA-V tokenizer mismatch"

    @property
    def batch_size(self):
        return 1

    @property
    def device(self):
        return next(self.model.parameters()).device

    def loglikelihood(self, requests):
        raise NotImplementedError("This experiment evaluates generation only")

    def generate_until_multi_round(self, requests):
        raise NotImplementedError("This study uses single-turn tasks")

    def generate_until(self, requests):
        from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
        from llava.conversation import conv_templates
        from llava.mm_utils import process_images, tokenizer_image_token
        outputs = []
        for request in requests:
            context, gen, to_visual, doc_id, task, split = request.args
            if int(gen.get("max_new_tokens", self.length)) != self.length or float(gen.get("temperature", 0)) != 0:
                raise ValueError("Task generation settings disagree with frozen protocol")
            doc = self.task_dict[task][split][doc_id]
            pid = str(doc["pid"])
            dest = self.out/f"{pid}.json.gz"
            if not pid.isdecimal():
                raise ValueError("Unexpected numeric problem id")
            if dest.exists():
                raise FileExistsError(f"Preserve existing output: {dest}")
            visual = to_visual(doc)
            assert len(visual) == 1
            question = DEFAULT_IMAGE_TOKEN+"\n"+context+doc.get("prompt_suffix", "")
            conv = copy.deepcopy(conv_templates["llava_llada"])
            conv.append_message(conv.roles[0], question)
            conv.append_message(conv.roles[1], None)
            prompt = conv.get_prompt()
            input_ids = tokenizer_image_token(prompt, self.tokenizer, IMAGE_TOKEN_INDEX,
                                             return_tensors="pt")[None].to(self.device)
            images = process_images(visual, self.processor, self.config)
            dtype = next(self.model.parameters()).dtype
            images = ([im.to(device=self.device, dtype=dtype) for im in images]
                      if isinstance(images, list) else images.to(device=self.device, dtype=dtype))
            random.seed(0)
            np.random.seed(0)
            torch.manual_seed(0)
            torch.cuda.manual_seed_all(0)
            with torch.inference_mode():
                prepared = self.model.prepare_inputs_labels_for_multimodal(
                    input_ids, None, None, None, None, images, ["image"], image_sizes=[visual[0].size])
                embeds = prepared[4]
                with self.sampler.installed():
                    row = self.sampler.generate(embeds, self.tokenizer, self.stop_ids)
            # Match the repository wrapper's response postprocessing for accuracy;
            # repetition always uses untouched returned IDs and their own decoding.
            scoring_text = row["text"][:-1] if row["text"].endswith(".") else row["text"]
            row.update(task=doc["task"], category=doc.get("category"), image_id=doc.get("image_id", pid), evaluation_status="pending", pid=pid, doc_id=int(doc_id), condition=self.condition,
                       prompt=prompt, prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                       scoring_text=scoring_text.strip(),
                       expanded_prompt_length=int(embeds.shape[1]),
                       visibility=self.sampler.visibility, refresh_interval=self.sampler.refresh_interval,
                       input_image_sha256=doc["image_sha256"],
                       problem={k: doc.get(k) for k in (
                           "pid", "query", "question", "question_type", "answer_type", "choices",
                           "answer", "precision", "metadata", "category", "reference_answer", "judge_context")})
            temporary = dest.with_suffix(".tmp")
            with gzip.open(temporary, "xt", encoding="utf8") as f:
                json.dump(row, f, ensure_ascii=False, allow_nan=False)
            temporary.replace(dest)
            record = {k: v for k, v in row.items() if k != "trace"}
            with (self.out.parent/"responses.jsonl").open("a") as stream:
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False)+"\n")
                stream.flush()
            outputs.append(row["scoring_text"])
            print("VISUAL_FORMAL", self.condition["name"], pid, row["nfe"], flush=True)
        return outputs
