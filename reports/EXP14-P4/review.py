"""Apply assistant endpoint judgments keyed by frozen image and real generated branch."""
import csv
import json
from pathlib import Path

root=Path(__file__).resolve().parent
notes={
(181446,'C','single'):('SEMANTIC_RECOVERY','冰箱、黑衣、木柜与浅台面仍在前文；三段继续重述人物和冰箱。reaching an a refrigerator 语法错误。'),
(181446,'D','joint'):('SEMANTIC_RECOVERY','同轮提交两个替代词元。先出现 reaching into，后两段都出现 facing an open refrigerator；人物、冰箱、架上物品等命题继续重复。'),
(181446,'E','single',14141):('SEMANTIC_RECOVERY','保持人物和冰箱事实，架上信息略泛化；仍有多段复述。'),
(181446,'E','single'):('EARLY_EOT_DAMAGE','EOT 127，第二段转成反问。删除了后文和重复尾部，仍重复黑衣、发色与冰箱场景。'),
(181446,'E','joint',14141):('LANGUAGE_DAMAGE','重复衣着及冰箱，出现孤立的 into a refrigerator 和以逗号结束的断句。'),
(181446,'E','joint'):('LANGUAGE_DAMAGE','重复衣着和冰箱，出现不完整的 which the person 结构，末尾缺句号。'),
(197350,'C','single'):('SEMANTIC_RECOVERY','her→the，保留准备击球，重复命题未消除；红衣、蓝场与标志留存。'),
(197350,'E','single'):('SEMANTIC_RECOVERY','on the court→in the game，准备击球仍复述；主体和场地事实留存。'),
(532503,'C','single'):('SEMANTIC_RECOVERY','ice→icy，保留冰雪环境复述，人物服饰与位置留存。'),
(532503,'E','single',14143):('SEMANTIC_RECOVERY','仍反复描述冬日环境与玩耍；声称有蓝天，白色背景无法核实。'),
(532503,'E','single'):('SEMANTIC_RECOVERY','无新增保质去重；新增左侧人的包与右侧人的深色鞋可在图中看到，晴空则无法核实。雪景仍复述。'),
(308160,'C','single',14147):('SEMANTIC_RECOVERY','树草并列交换顺序，背景事实复述保持。原生把四名儿童写成三人的错误也保留。'),
(308160,'C','single'):('SEMANTIC_RECOVERY','用 greenery 重新表述树草背景，语义复述保持；原生人数错误保留。'),
(308160,'E','single'):('SEMANTIC_RECOVERY','周围树草改为茂盛或绿色，仍重复原背景；原生人数错误保留。'),
(386912,'C','single',14143):('LANGUAGE_DAMAGE','局部移除书架复述，但产生 such as a, 并继续复述家具和墙面装饰；书架在原位置保留。'),
(386912,'C','single'):('LANGUAGE_DAMAGE','双逗号变体，书架、图片与证书仍复述。'),
(386912,'E','single'):('SEMANTIC_RECOVERY','把 pictures 换成 bookshelf 或 books，新增或保留已在前文出现的室内物品复述。'),
}
rows=[]
for path in sorted((root/'evidence').glob('[js]*.jsonl')):
    for line in path.read_text().splitlines():
        r=json.loads(line)
        if r.get('exact_native') is not False:
            continue
        short=(r['image_id'],r['arm'],r['variant'])
        full=(*short,r['seed'])
        verdict,note=notes[full] if full in notes else notes[short]
        rows.append(dict(key=':'.join(map(str,full)),verdict=verdict,note=note,review_type='assistant_full_text_with_available_COCO_image'))
with (root/'quality_review.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
