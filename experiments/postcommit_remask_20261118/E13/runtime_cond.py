"""Native LLaDA-V model and actual multimodal prefill for both E8 experiments."""
import copy
import inspect
import hashlib
import json
from pathlib import Path

import torch
import transformers
from PIL import Image, ImageOps
from llava.model.builder import load_pretrained_model
from llava.conversation import conv_templates
from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
from llava.mm_utils import process_images, tokenizer_image_token

from ebr_runtime import VIEW,digest,tensor_sha

BASE=Path(__file__).resolve().parent
IMAGES=BASE/'images'

def load(plan):
    p=plan['environment']
    assert (torch.__version__,transformers.__version__,torch.version.cuda)==tuple(p[k] for k in ('torch','transformers','cuda'))
    assert torch.cuda.device_count()==1
    assert digest(VIEW/'tokenizer.json')==plan['tokenizer_sha256']
    v=json.loads((BASE/'weight_verification.json').read_text())
    assert digest(VIEW/'config.json')==v['model_view_config_sha256']
    torch.manual_seed(plan['seed'])
    tok,m,proc,_=load_pretrained_model(str(VIEW),None,'llava_llada',device_map='cuda:0',attn_implementation='sdpa')
    m.eval()
    assert str(next(m.parameters()).dtype)==p['hidden_dtype']
    assert m.model.config._attn_implementation=='sdpa'
    for key,fn in [('live_original_sampler_sha256',inspect.unwrap(m.generate_with_embeds)),
                   ('live_original_forward_sha256',type(m.model))]:
        assert digest(Path(inspect.getfile(fn)))==plan['source_lock'][key]
    return tok,m,proc

def prefill(model,tok,proc,row,image_name=None,image_sha=None,cover_size=None,neutral=None):
    jpeg=IMAGES/(image_name or row['image'])
    assert digest(jpeg)==(image_sha or row['image_sha256'])
    if neutral is None:
        with Image.open(jpeg) as f:
            img=f.convert('RGB')
        condition_sha=digest(jpeg)
    else:
        img=Image.new('RGB',tuple(neutral['size']),tuple(neutral['rgb']))
        condition_sha=hashlib.sha256(img.tobytes()).hexdigest()
        assert condition_sha==neutral['sha256_rgb'] and cover_size is None
    if cover_size is not None:
        img=ImageOps.fit(img,tuple(cover_size),method=Image.Resampling.BICUBIC)
    conv=copy.deepcopy(conv_templates[row['conv_template']])
    conv.tokenizer=tok
    conv.append_message(conv.roles[0],DEFAULT_IMAGE_TOKEN+'\n'+row['prompt'])
    conv.append_message(conv.roles[1],None)
    text=conv.get_prompt()
    device=next(model.parameters()).device
    ids=tokenizer_image_token(text,tok,IMAGE_TOKEN_INDEX,return_tensors='pt').unsqueeze(0).to(device)
    start,=torch.where(ids[0]==IMAGE_TOKEN_INDEX)[0].tolist()
    processed=[t.to(device=device,dtype=torch.float16) for t in process_images([img],proc,model.config)]
    result=model.prepare_inputs_labels_for_multimodal(ids,None,None,None,None,processed,['image'],image_sizes=[img.size])[4]
    end=start+result.shape[1]-ids.numel()+1
    assert torch.equal(result[0,:start],model.model.embed_tokens(ids[0,:start]))
    assert torch.equal(result[0,end:],model.model.embed_tokens(ids[0,start+1:]))
    return result,dict(size=list(img.size),processed_shapes=[list(t.shape) for t in processed],g0=result.shape[1],
                      vision_start=start,vision_end=end,raw_input_ids=ids[0].tolist(),
                      full_prompt=text,image_sha256=condition_sha,prompt_embedding_sha256=tensor_sha(result))
