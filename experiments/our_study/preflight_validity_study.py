"""CPU-only input/template audit, before loading any model weights."""
import hashlib
import json
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]


def main():
    import torch
    from transformers import AutoTokenizer
    from experiments.our_study.validity_audit import audit_saved_inputs
    from text_models.llada_moe import LLaDAMoEAdapter
    from experiments.our_study.text_repetition.protocol import adapter_config
    c=json.loads((ROOT/'configs/our_study/validity_study.json').read_text());out=ROOT/'reports/validity_study';out.mkdir(parents=True,exist_ok=True)
    mini=AutoTokenizer.from_pretrained(c['mini_checkpoint'],trust_remote_code=True,local_files_only=True)
    audit=audit_saved_inputs(ROOT,mini)
    for row in audit['inputs']:
        for k,v in row.items():
            if k.endswith('_equal') or k=='same_prompt_token_ids_across_thresholds':assert v,(row['id'],k)
    (out/'input_syntax_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')
    moe=AutoTokenizer.from_pretrained(c['moe_checkpoint'],trust_remote_code=True,local_files_only=True)
    study=json.loads((ROOT/'configs/our_study/text_repetition/llada_moe_server22648_block32.json').read_text());study['input']['path']=c['moe_samples']
    g=dict(gen_length=128,block_length=32,steps=128,seed=0,temperature=0.,cfg_scale=0.,remasking='low_confidence')
    adapter=LLaDAMoEAdapter(adapter_config(study,g))
    baseline=[json.loads(l) for l in (ROOT/'results/budget100/llada_moe/outputs.jsonl').read_text().splitlines()]
    old={r['id']:r for r in baseline if r['phase']=='observation' and r['generation']['steps']==128}
    checks=[]
    for sample in [json.loads(l) for l in (ROOT/c['moe_samples']).read_text().splitlines()]:
        expected=[{'role':'system','content':'You are a helpful AI assistant.'},{'role':'user','content':sample['prompt']}]
        assert adapter.messages(sample['prompt'])==expected
        rendered=moe.apply_chat_template(expected,add_generation_prompt=True,tokenize=False)
        ids=moe(rendered,add_special_tokens=False)['input_ids'];default=moe(rendered)['input_ids']
        checks.append({'id':sample['id'],'messages_match_local_official_example':True,'default_and_no_extra_special_ids_equal':ids==default,'historical_prompt_ids_equal':ids==old[sample['id']]['prompt_token_ids'],'prompt_text_equal':sample['prompt']==old[sample['id']]['prompt']})
    assert all(all(v for k,v in row.items() if k!='id') for row in checks)
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    evidence={str(p):sha(p) for p in [Path(c['moe_checkpoint'])/'README.md',Path(c['moe_checkpoint'])/'tokenizer_config.json',ROOT/'text_models/llada_moe.py',ROOT/'text_models/upstream/llada_moe/generate.py']}
    result={'checks':checks,'files_sha256':evidence,'scope':'Matches saved local official README Transformers example; no external source fetched.'}
    (out/'moe_template_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    assert not torch.cuda.is_initialized()
    print(json.dumps({'inputs_checked':len(audit['inputs']),'moe_templates_checked':len(checks),'cuda_initialized':False}))


if __name__=='__main__':main()
