"""Source-contract audit, with no tensor mutation and no model inference."""
import ast,inspect,json,sys
from pathlib import Path
from common import sha,write
P=Path('/root/lkd/dLLM-dVLM-Phenomena');C=Path('/root/lkd/cota-22938')
source=C/'paper_runtime/train/llava/model/language_model/modeling_llada.py'
s=source.read_text();tree=ast.parse(s)
gen=next(n for n in ast.walk(tree) if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name=='generate_with_embeds')
body=ast.get_source_segment(s,gen)
checks=dict(topk_variable_budget='k=num_transfer_tokens[j, i]' in body,native_schedule='get_num_transfer_tokens' in body,commit_line='x[transfer_index] = x0[transfer_index]' in body,ctar_publishes_full_mask='publish_mask(' in body,dar_scores='publish_scores(' in body)
if not all(checks.values()):raise RuntimeError(f'Unrecognized P2 native contract {checks}')
write(P/'outputs/p2/compatibility_audit.json',dict(source=str(source),sha256=sha(source),checks=checks,mask_submit_capacity={32:4,64:2,128:1},adaptation='none; source is unmodified',refresh_note='DAR refresh r4 is native fixed budget, not automatically scaled with submitted count',semantics_note='CoTA gated+CTEV and CoTA++ CTAR+DAR+CTEV use explicit released switches; not silently equated'))
print('P2 multi-token contract PASS')
