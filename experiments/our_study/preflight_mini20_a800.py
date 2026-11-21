"""CPU interface check using native generate with synthetic forwards, not weights."""
import json
from pathlib import Path
from types import SimpleNamespace


def main():
    import torch
    from transformers import AutoConfig
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    cp='/root/lkd/Models/LLaDA2.0-mini'
    conf=AutoConfig.from_pretrained(cp,trust_remote_code=True,local_files_only=True)
    cls=get_class_from_dynamic_module(conf.auto_map['AutoModelForCausalLM'],cp,local_files_only=True)
    class Synthetic:
        device=torch.device('cpu')
        def forward(self, ids, **kwargs):
            return SimpleNamespace(logits=torch.zeros(1,ids.shape[1],4))
        def _sample_with_temperature_topk_topp(self, logits, **kwargs):
            shape=logits.shape[:2]
            return torch.full(shape,self.token,dtype=torch.long),torch.ones(shape)
    Synthetic._get_num_transfer_tokens=cls.__dict__['_get_num_transfer_tokens']
    fake=Synthetic();prompt=torch.tensor([[3,4,5]])
    params=dict(inputs=prompt,gen_length=8,block_length=4,steps=4,eos_early_stop=True,temperature=0.,threshold=.7,eos_id=2,mask_id=99)
    fake.token=2;early=cls.generate(fake,**params)[0].tolist()
    assert early==[3,4,5,2],early
    fake.token=7;normal=cls.generate(fake,**params)[0].tolist()
    assert normal==[7]*8,normal
    result=dict(scope='synthetic CPU interface, not full checkpoint inference',early_return_includes_prompt=early,normal_return_is_suffix=normal,cuda_initialized=torch.cuda.is_initialized(),native_generate_unchanged=True)
    assert not result['cuda_initialized']
    out=Path(__file__).resolve().parents[2]/'reports/a800_migration/mini20_return_contract.json'
    assert not out.exists();out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))


if __name__=='__main__':main()
