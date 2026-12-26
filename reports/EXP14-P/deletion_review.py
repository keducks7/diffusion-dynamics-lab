"""Export conservative assistant judgments for the offline deletion candidates."""
import csv,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
known={
181446:('SAFE','伸向冰箱的动作前文已出现，后续人物指代有明确先行词。'),
197350:('SAFE','末尾复述击球准备，球拍、姿态及场地均保留。'),
308160:('SAFE','删除儿童站在球场的复述，站位、衣着、树草和球场细节均保留。'),
386912:('SAFE','前文随后仍以 The woman 指代唯一人物，换段后的 She 指向同一女性。删除只移除坐在桌边与明亮房间的再述。'),
532503:('SAFE','删除第二段的场景概述，衣着、左右人物与雪景在其他位置保留。'),
189152:('SAFE','前文已有军装人物和牛，后续独立针具与注射描述保留。'),
522613:('SAFE','唯一长颈鹿仍有明确先行词，后文头部朝向、斑纹和环境不受影响。'),
248382:('SAFE','前文已引入唯一女性，公园、座椅及下文独立衣着事实保留。'),
504977:('SAFE_LOCAL_SOURCE_INCOMPLETE','唯一女性可指代，木椅和公园在前段已述。源文结尾有截断，不将局部安全删除计作全文有效修复。'),
397063:('SAFE','物体只出现于同一手与物体的描述，前文已完整描述形状、颜色、圆孔、持握。保留后续原有陈述。'),
232865:('SAFE','盘子、深色底面及明暗对比在第一段逐字出现。第二段甜点及后续饮品信息保留。'),
394199:('SAFE','前文只有一名女性，草地和红色摩托车已述。下句 She 可回指，继续保留衣着和车辆细节。'),
139623:('SAFE','公园绿色的概述已有，随后保留草坪与树木。'),
52166:('SAFE','多人和彩色冬装已有，随后分别描述衣服颜色，因此删除不损失颜色信息。'),
357542:('REJECT_UNCERTAIN_FACT_LOSS','雪覆盖停放车辆已有，但部分车被积雪掩埋的程度描述只在本句。'),
85562:('REJECT_UNCERTAIN_FACT_LOSS','巴士、停车标志相邻及树在背景已有，停车标志属于前景的显式定位只在本句。'),
260307:('SAFE','晴朗蓝天已有，随后保留阳光和阴影条件。'),
473299:('SAFE','上一句已明确滑雪者在坡上更远处且在移动。此句的领先描述重复该相对位置，人物身份和衣着保留。'),
519755:('REJECT_UNCERTAIN_FACT_LOSS','准备击球已有，但可能是正手或反手的细化以及下一句的姿态衔接需保护。'),
}
rows=[]
p=json.loads((HERE/'frozen_panel.json').read_text())
for c in p['cases']:
 if not c['deletion']:continue
 status,note=known.get(c['image_id'],('PENDING_ASSISTANT_REVIEW','保留完整原文与删除后的上下文供复核。'))
 rows.append(dict(image_id=c['image_id'],split=c['split'],status=status,deleted=c['deletion']['deleted'],
                  removal_offsets=c['deletion']['char_span'],note=note,
                  accepted_text=c['deletion']['text'] if status.startswith('SAFE') else '',
                  scope='single-span offline, semantic review against source; does not fix other repetitions'))
with (HERE/'deletion_review.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
