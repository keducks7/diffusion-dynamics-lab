"""Actual lmms-eval integration with synthetic CPU-only responses; no model."""
import json
import os
import time
from pathlib import Path
import shutil
from types import SimpleNamespace
import torch
import yaml

W = Path("/root/likeda/visual_prefix_20261117")
test = W/f"cpu_framework_fixture_{int(time.time())}"
test.mkdir(exist_ok=False)
os.environ["VISUAL_PREFIX_OUT"] = str(test)
rows = [dict(pid=str(i), answer="A", frozen_prompt=f"Question {i}", image_path="not_needed") for i in range(2)]
(test/"docs.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
shutil.copy2(W/"task_utils.py", test/"fixture_utils.py")
config = dict(task="visual_cpu_fixture", dataset_path="json",
    dataset_kwargs=dict(data_files={"frozen": str(test/"docs.jsonl")}), test_split="frozen",
    output_type="generate_until", doc_to_target="answer", num_fewshot=0,
    generation_kwargs=dict(max_new_tokens=512, temperature=0, do_sample=False),
    metric_list=[dict(metric="generation_records", aggregation="FUNCTION_AGGREGATE", higher_is_better=True)])
text = yaml.safe_dump(config, sort_keys=False).replace("FUNCTION_AGGREGATE", "!function fixture_utils.aggregate")
text += "doc_to_text: !function fixture_utils.doc_to_text\nprocess_results: !function fixture_utils.process_results\n"
(test/"fixture.yaml").write_text(text)
from lmms_eval.api.model import lmms
from lmms_eval import evaluator
from lmms_eval.tasks import TaskManager


class Fake(lmms):
    config = SimpleNamespace(_name_or_path="CPU_fixture_no_model")
    @property
    def batch_size(self):
        return 1
    @property
    def device(self):
        return torch.device("cpu")
    def generate_until(self, requests):
        for r in requests:
            assert len(r.args) == 6 and r.args[1]["max_new_tokens"] == 512
        return ["Synthetic CPU response" for r in requests]
    def loglikelihood(self, requests):
        raise NotImplementedError
    def generate_until_multi_round(self, requests):
        raise NotImplementedError


result = evaluator.simple_evaluate(model=Fake(), tasks=["visual_cpu_fixture"],
    task_manager=TaskManager(include_path=str(test)), batch_size=1, num_fewshot=0,
    log_samples=True, bootstrap_iters=0, cli_args=SimpleNamespace(process_with_media=False))
assert result["results"]["visual_cpu_fixture"]["generation_records,none"] == 2
assert len(json.loads((test/"framework_generation_records.json").read_text())) == 2
(W/"cpu_framework_check.json").write_text(json.dumps(dict(passed=True, requests=2,
    dataset_loader=True, task_manager=True, custom_aggregation=True, GPU_calls=0, API_calls=0), indent=2))
print("ACTUAL_FRAMEWORK_CPU_INTEGRATION_PASSED", flush=True)
