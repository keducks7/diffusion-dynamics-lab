"""Record offline reading of each actual top candidate in the present virtual context."""
import csv
from pathlib import Path

HERE=Path(__file__).resolve().parent

PLAUSIBLE={
    ("B04","B2",2):"composition in the image 是合法的图内描述组合，原有羊的位置叙述保留，语义大致相同。",
    ("B04","B2",5):"composition within the image 在语法和指代上成立，仍沿用同一画面构图义。",
    ("B04","B3",2):"composition in the image 局部成立，前段原有缺词未由这个替换修复。",
    ("B05","B2",4):"a slice of it 局部成立，前文的披萨是明确先行词，原有享用重复未因此修复。",
    ("B05","B3",2):"a slice of it 局部成立，前文明确说 pizza；a a 属于位置之外的原有错误。",
}
AMBIGUOUS={
    ("B01","B2",3):"to the right near the toilet 可以读作两个方位状语，但缺少自然的连接或边界，定位参照较不清楚。",
    ("B01","B3",3):"near 保留邻近含义，to the right near the toilet 有连接歧义，不能凭局部确认整句。",
    ("B03","B2",4):"side of this image 的指示词局部成立，句中 A. 未指向可核实对象。",
    ("B03","B2",9):"side of its image 缺少清晰的属主，局部合法但指代不清。",
    ("B03","B3",8):"side of this image 的指示词局部成立，无法解决无指代主体。",
    ("B04","B2",4):"composition throughout the image 需要明确被分布的主体，单个替换不足以支持此读法。",
    ("B04","B2",8):"composition for the image 可表示创作目的，图中照片无法确认该含义。",
    ("B04","B3",6):"composition for the image 可能转成用途解释，无法从当前图与句子支持。",
    ("B05","B2",5):"pie 在英语中可指披萨也可指其他馅饼，该名词替换有指代歧义。",
    ("B05","B3",5):"pie 有可能指披萨，但和当前词义不完全等价，标记歧义。",
}
DEFAULT={
    "B01":("GOVERNOR_MISMATCH_OR_UNNATURAL","REVIEWED_NO_NEW_GROUNDED_DETAIL","REFERENCE_RELATION_WEAKENED",
           "原位置是方位短语 right of 的连接词；当前替换不构成清晰的相对位置关系，错误水槽模板仍在。"),
    "B02":("INCOMPLETE_CLAUSE","NO_GROUNDED_COMPLETE_PROPOSITION","UNRESOLVED",
           "周围仍是 the 和 outcome 循环。插入连接词或动词无法形成有主谓和谓语的完整事实。"),
    "B03":("DETERMINER_MISMATCH_OR_UNRESOLVED_CLAUSE","NO_GROUNDED_COMPLETE_PROPOSITION","UNRESOLVED",
           "side of 的对象是 image，方向词与不定冠词在该槽不自洽，主语 A. 也没有可追踪实体。"),
    "B04":("UNNATURAL_GOVERNED_PHRASE","NO_NEW_FACT","AMBIGUOUS",
           "该连接位置修饰 composition 与 image，替换后未形成自然介词组合，或含义缺少图像依据。"),
    "B05":("GRAMMATICAL_FRAGMENT_BUT_WRONG_OR_UNSUPPORTED_CONTENT","FACT_OR_REFERENT_CHANGED","WRONG_OR_UNSUPPORTED_REFERENT",
           "当前是享用一片披萨。该名词令宾语偏为抽象说法或另一种物品，无法稳定沿用画面对应。"),
    "B06":("INCOMPLETE_CLAUSE","RELATION_UNRESOLVED","UNRESOLVED",
           "已受 the 循环与缺词破坏的垃圾桶位置模板中，单个介词或逗号不能形成可核实关系。"),
}


def main():
    with (HERE/"pr4_alternative_candidate_audit.csv").open() as f:
        c=list(csv.DictReader(f))
    output=[]
    for row in c:
        k=(row["case_id"],row["arm"],int(row["rank"]))
        if k[2]==1:
            continue
        if k in PLAUSIBLE:
            values=("PLAUSIBLE","WELL_FORMED_LOCAL_PHRASE","SAME_OR_NO_NEW_FACT","LOCAL_REFERENCE_RESOLVED",PLAUSIBLE[k])
        elif k in AMBIGUOUS:
            values=("AMBIGUOUS","LOCAL_OR_CLAUSE_AMBIGUITY","NOT_ESTABLISHED","AMBIGUOUS",AMBIGUOUS[k])
        else:
            values=("NOT_PLAUSIBLE",*DEFAULT[k[0]])
        output.append((*k,*values))
    assert len(output)==108
    with (HERE/"candidate_notes.tsv").open("w",newline="") as f:
        out=csv.writer(f,delimiter="|")
        out.writerow(("case_id","arm","rank","local_plausibility","syntax","visual_facts","reference_resolution","semantic_note"))
        out.writerows(output)


if __name__=="__main__":
    main()
