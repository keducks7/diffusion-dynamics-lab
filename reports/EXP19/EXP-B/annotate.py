"""Human-readable post-hoc review of the completed temporary target predictions."""
import csv
from pathlib import Path

H=Path(__file__).resolve().parent
REVIEW={
  261757:("四条件逐字相同，仍将芝士写成融化略焦。",)*4,
  386912:("可辨认的是原有房间布置复述，末段有残串。",
          "与原图逐字相同，没有写出灯或暖黄色灯罩。",
          "与原图逐字相同。",
          "改变局部书架及证书词，仍未生成灯罩事实。"),
  405444:("配料上色预测未形成。靶段是番茄等旧内容和不完整虚词。",
          "两处虚词变化，仍未形成左右饼底的颜色对照。",
          "与原图逐字相同。",
          "实体写法和虚词有变化，仍无左右配料颜色命题。"),
  131019:("原有草地和动物共现复述。",)*4,
  181446:("复述敞开冰箱和内部物品，没有人物佩戴眼镜。",
          "尾部逗号改为 as，没有眼镜事实。",
          "与目标增强相同，尾部逗号改为 as。",
          "与原图逐字相同。"),
  394199:("四条件逐字相同，仍在预测风挡与后视镜。",)*4,
  504977:("预测含坐长椅的旧语义和残串。",
          "一处 sitting 改为 woman，末端仍预测 bench，没有形成相邻空位。",
          "与原图逐字相同。",
          "部分措辞改成完整程度较高的坐长椅句，仍未形成相邻空位。"),
}
arms=('real','target','control','occlusion')
source=list(csv.DictReader((H/'virtual_candidates.csv').open()))
rows=[dict(image_id=r['image_id'],arm=r['arm'],supported_novel_oracle_fact='NO',
           scope='FIRST_REMASK_FORWARD_VIRTUAL_ONLY',note=REVIEW[int(r['image_id'])][arms.index(r['arm'])])
      for r in source]
assert len(rows)==28
with (H/'virtual_semantic_review.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
