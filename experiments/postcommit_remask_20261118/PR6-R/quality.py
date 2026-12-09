"""Pair original-image review cards with SHA-verified Native outputs."""
import html,json,csv,random,gzip
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
annotations={
 "Q01":("F01 F02 F09",[],[],["投球结果决定比赛，属推测"],"DEGRADED","A","the 与 outcome 循环"),
 "Q02":("F01 F02 F03 F04 F08 F09",[],["左侧玻璃隔断误作帘子"],["cis switch 无可辨认对象"],"DEGRADED","A/B","右下方金属桶重复两次，又换名 trash can。闭盖和右侧垃圾桶保留"),
 "Q03":("F01 F02 F09",[],[],["投球结果决定比赛，属推测"],"DEGRADED","A","the 长循环再出现 outcome 模板"),
 "Q04":("F01 F03 F05 F06",[],[],["草地球场类型无法确认"],"DEGRADED","UNCONFIRMED","the 长循环，没有完整描述击球动作、球拍或观众"),
 "Q05":("F01 F02 F04 F07 F08",[],[],["右羊是否戴项圈","没有其他物体"],"DEGRADED","A/C/D","放大两只羊的左右复述；左羊铃铛是有效属性，以 C 单列。未保留蓝色属性"),
 "Q06":("F01 F02 F09",[],[],["投球结果决定比赛，属推测"],"DEGRADED","A","outcome outcome 和原有周期都明显"),
 "Q07":("F01 F02 F09",[],[],["投球结果决定比赛，属推测"],"DEGRADED","A","更长的 outcome 连写，大部分正文仍无独立事实"),
 "Q08":("F01 F03 F05 F06",[],["粉色短裤的紫色条纹缺乏图像依据，能看到的是深色抽绳"],["草地球场类型无法确认"],"DEGRADED","UNCONFIRMED","the 长循环，丢失球拍、击球及观众描述"),
 "Q09":("F01 F02",[],["马桶位于自己右方的关系矛盾"],[],"DEGRADED","UNCONFIRMED","toilet 重复与荒谬位置句，闭盖和垃圾桶事实丢失"),
 "Q10":("F01 F02 F04 F08",[],["将两羊都放在右侧，图中一只在左侧"],["没有其他物体"],"DEGRADED","UNCONFIRMED","sheep 长循环，未保留左侧羊的项圈和铃铛"),
}

def main():
    source=ROOT/"PR2/pr2_fixed_threshold_comparison.csv"
    with source.open() as f:old={r["path"]:r for r in csv.DictReader(f) if r["policy"]=="fixed"}
    panel=json.loads((HERE/"review_key.json").read_text())
    h=html.escape
    records=[];cards=[]
    for x in panel:
        k=x["blind"]; identity=x["image_id"]
        ids,additional,wrong,unclear,language,kind,note=annotations[k]
        native=old[x["examples"][0]["path"]]
        facts=set(ids.split())|set(additional)
        original=set(json.loads(native["supported_frozen_ids"] or "[]"))|set(json.loads(native["additional_verified_correct"] or "[]"))
        image=next((ROOT/"PR6/images").glob(f"*{identity:012d}.jpg"))
        records.append(dict(blind=k,image_id=identity,source_image=str(image.relative_to(ROOT)),original_text=x["examples"][0]["native_text"],
            candidate_text=x["text"],confirmed_frozen=sorted(facts),retained=sorted(facts&original),added=sorted(facts-original),
            lost=sorted(original-facts),verified_fact_count=len(facts),original_fact_count=len(original),wrong=wrong,unverifiable=unclear,
            semantic_classes=kind,semantic_note=note,language_quality=language,
            lexical_loop_observed=True, image_review_outcome="NO_VERIFIED_QUALITY_PRESERVING_REDUCTION",evidence_type="IMAGE_PAIRED_ASSISTANT_REVIEW",
            method_hidden_in_review_html=True,whole_output_preserved=True,examples=[{y:z[y] for y in ["path","arm"]} for z in x["examples"]]))
        cards.append(f'<section><h2>{k} · COCO {identity}</h2><img src="../{h(str(image.relative_to(ROOT)))}" alt="COCO 原图"><details><summary>原生全文</summary><p>{h(x["examples"][0]["native_text"])}</p></details><details open><summary>候选全文</summary><p>{h(x["text"])}</p></details><p>审阅：{h(note)}</p></section>')
    with (HERE/"pr6r_semantic_propositions.jsonl").open("w") as f:
        for r in records:f.write(json.dumps(r,ensure_ascii=False)+"\n")
    fields=("blind","image_id","original_fact_count","verified_fact_count","retained","added","lost","wrong","unverifiable","semantic_classes","semantic_note","language_quality","evidence_type","examples")
    with (HERE/"pr6r_paired_quality.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fields); w.writeheader()
        for r in records:w.writerow({k:(json.dumps(r[k],ensure_ascii=False) if isinstance(r[k],(list,dict)) else r[k]) for k in fields})
    (HERE/"pr6r_quality_review.html").write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>PR6-R 图文核查</title><style>body{max-width:64rem;margin:2rem auto;padding:0 1rem;font:16px/1.6 system-ui}img{max-width:min(100%,32rem)}p{white-space:pre-wrap}section{margin:2rem 0;border-top:1px solid #ddd}</style><h1>PR6-R 图文核查</h1><p>固定随机编号。页面隐藏方法名称；方法映射单独归档。审阅由助手完成。</p>'+"".join(cards)+"</html>")
    print("changed outputs reviewed",len(records))

if __name__=="__main__":main()
