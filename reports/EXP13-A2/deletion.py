"""Offline safety references for fully redundant closed sentences."""
import json
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'EXP13-A'))
from build import rows, TOK

paths={r['image_id']:r for r in rows(HERE.parent/'EXP13-A/native_projection.jsonl.gz')}
panel=json.loads((HERE/'frozen_panel.json').read_text())
safe={532503:'后段雪地与冰块句、季节推断均已在前文表达',
      181446:'取物动作与厨房场景均已在前段出现，后面穿着和冰箱内容句保留'}
with (HERE/'minimal_deletion.jsonl').open('w') as stream:
    for row in panel['cases']:
        i=row['image_id']
        doc=paths[i];span=row['target_sentence'];origin=doc['text']
        text=TOK.decode([doc['ids'][j] for j in span],skip_special_tokens=False)
        if i in safe:
            enc=TOK.encode(origin,add_special_tokens=False)
            assert enc.ids==doc['ids']
            start=enc.offsets[span[0]][0];end=enc.offsets[span[-1]][1]
            assert origin[start:end].strip()==text.strip()
            edited=origin[:start]+origin[end:]
            data=dict(status='OFFLINE_ASSISTANT_REVIEW',reason=safe[i],deleted_char_span=[start,end],new_text=edited)
        else:
            data=dict(status='NOT_RUN',reason='只选择可直接移除整句且独立事实保留已有证据的案例')
        stream.write(json.dumps(dict(image_id=i,deleted_sentence=text,original_text=origin,**data),ensure_ascii=False)+'\n')
