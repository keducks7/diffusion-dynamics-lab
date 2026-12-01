"""Persist the image-by-image reading independently of repetition metrics."""
from prepare_e10 import HERE, read, save

# Statements below were reviewed against the six original COCO images and
# their full native and edited outputs. Record the judgment per exact output.
checks={
 ('022','full_phrase','C0'):('保留钟面、尖顶与砌体；把可见数个发光拱窗缩为一个普通窗，且加入无法核实的天空反光。','on the the tower；sky reflection is visible in the tower'),
 ('022','full_phrase','C1'):('保留砌体、钟面、尖顶、树和多处开口；天空句缺少衔接，没有形成可核实的新命题。','it are several windows；providing a the dark silhouette'),
 ('022','full_phrase','C2'):('保留砌体、钟面、尖顶、树和多个窗洞。深蓝天空和暖色塔光均可见，但旧窗洞句仍有语法损伤。','it are several windows on the the side'),
 ('022','full_phrase','C3'):('保留砌体、钟面、尖顶和暗蓝天空；删去可见的拱窗细节。','The lights of the tower tower'),
 ('022','full_phrase','C4'):('模型在强制词之外写出拱窗和灯光的联系。原图上方能区分三处发光拱形开口，新增 two arches 数量错误，并删除原生砌体信息。钟面和尖顶仍在。','two arches；illuminating the the clock face and the arches'),
 ('022','full_phrase','C5'):('保留砌体、尖顶、钟面与树；删去原来的窗洞描述。低视角与画面大体一致，无法确认拍摄者正位于塔脚。','providing a the full view'),
 ('022','full_sentence','C0'):('保留钟面、尖顶和天空，丢失砌体；把开口改写成不成立的窗口位置关系。','windows on the windows'),
 ('022','full_sentence','C1'):('保留尖顶、钟面和树；仍反复描述树和天空，丢失砌体与窗洞。','surrounded by trees 与 trees in the background'),
 ('022','full_sentence','C2'):('保留尖顶和钟面，仍重复树的描述；深蓝天空和塔光可见，丢失砌体和窗洞。','contrasting contrasts with the the illumination'),
 ('022','full_sentence','C3'):('补写夜空和光照，保留尖顶、钟面；砌体和窗洞被删，树的描述换一种说法后仍出现两次。','to the the height；illuminated from the lights'),
 ('022','full_sentence','C4'):('保留砌体、尖顶和钟面，模型尝试将窗洞和拱形开口连起来；把窗写在钟面上与原图不符，且保留两次树的描述。','windows on the clock face and the arches'),
 ('022','full_sentence','C5'):('深蓝天空可见，保留钟面和尖顶；砌体和窗洞丢失，新增树剪影句也未减少树的语义重复。','their silhou silhouettes accent emphasizing'),
 ('007','full_phrase','C0'):('与原生逐 ID 相同。多句只给左右位置，主语仍缺，未说清道路、建筑、公交或自行车道。','A. is located on the left side of the image.'),
 ('007','full_phrase','C1'):('旧片段逐 ID 恢复；左右模板在别处重新组合，依然缺主语和物体关系。','A. is positioned on the left side of the image, and a. is located on the right side.'),
 ('007','full_phrase','C2'):('与 C1 输出逐 ID 相同；原片段全部恢复，模板仍重复。','A. is positioned on the left side of the image'),
 ('007','full_phrase','C3'):('street 确实可见，但替换后仍是没有明确主语的左右位置模板。靶段除 Anchor 外的六个 ID 全部恢复。','on the left side of the street'),
 ('007','full_phrase','C4'):('图中右侧确有自行车道，但句子没有说谁在车道左边。靶段只换 lane，其他六个 ID 全恢复，全文还在使用多份左右模板。','A. is positioned on the left side of the lane'),
 ('007','full_phrase','C5'):('scene 只换了模板中的名词，未提供有对象的可核实空间关系，且仍有六对整句重复。','on the left side of the scene'),
 ('069','L256_S64','partial_span'):('白色马桶和右侧金属垃圾桶可见，洗手盆不可核实；多份模板仍在，只在个别句子变动标点。','The sink is located to the left of the toilet'),
 ('069','L256_S64','full_span'):('仍重复描述不可核实的洗手盆，并新增马桶位于自己右侧的关系。','the toilet is located to the right of the toilet'),
 ('069','L256_S64','full_span_hold_1'):('换成“马桶在中心”的多次重复，并保留不可核实的洗手盆。','making the location of the toilet the centerpiece'),
 ('059','L256_S64','partial_span'):('保留人、墙、衣着和墨镜，仍重复同一组事实；没有改善服饰重复或残句。','The image depicts a woman leaning against a concrete wall'),
 ('059','L256_S64','full_span'):('正式整句重复消失，但列表仍复述靠墙、衣着、持手机等内容，并加入无法判断是在通话或浏览的推测。','suggesting a relaxed and casual posture；engaged in a conversation or browsing'),
 ('059','L256_S64','full_span_hold_1'):('正式整句重复消失；同一批衣着、墨镜和墙面事实改成列表式复述，并出现缺词。','adds a a of sophistication；leaning against a concrete'),
 ('066','L256_S64','partial_span'):('马桶、瓷砖和右侧物件可见；同一个不存在可见依据的洗手盆同时在左右，重复仍在。','the sink is located to the right ... to the left'),
 ('066','L256_S64','full_span'):('靶段逐 ID 恢复，洗手盆左右关系重复，伴有续推残句。','located to the..；The The sink'),
 ('066','L256_S64','full_span_hold_1'):('与 Full-span 输出逐 ID 相同；没有消除错误的洗手盆位置和重复。','The The sink is located to the right'),
 ('055','L256_S64','partial_span'):('红色行人信号和蓝车存在。两份起重机句仍在，图中无法核实起重机；原有日文指示牌识读错误仍在。','A crane can also be seen in the background'),
 ('055','L256_S64','full_span'):('正式整句重复消失，但起重机命题仍有近义复述。新增黄屋顶与可见深灰瓦顶不符。','a building with a yellow roof；A A crane'),
 ('055','L256_S64','full_span_hold_1'):('红色信号、指示牌和蓝车保留；起重机命题继续重复，且蓝车和交通灯的关系句存在复词。','on the right side the the image；A A crane'),
}


def semantic_status(case,stage,arm):
    if case!='022' or stage=='full_sentence' and arm!='C0':
        return 'REMAINS'
    if stage=='full_phrase' and arm=='C4':
        return 'LOCAL_REDUNDANCY_WINDOW_ARCH_DETAIL'
    return 'NO_CLEAR_PARAPHRASE_IN_TARGET_REGION'


def main():
    x=read(HERE/'e10_audit_tables.json')
    notes={}
    for r in x['C']+x['D']:
        k=(r['case'][-3:],r['stage'],r['branch'])
        text,example=checks[k]
        key=r['output_sha256']
        if key in notes:
            notes[key]['also_applies_to'].append('/'.join(k))
            continue
        notes[key]=dict(status='FAIL',note=text,example=example,semantic_repeat_review=semantic_status(*k),also_applies_to=['/'.join(k)],
                        review_mode='同一审阅者对照真实原图和完整文本；非独立盲审')
    assert len(x['C'])+len(x['D'])==len(checks)
    save('e10_review_notes.json',notes)

if __name__=='__main__':
    main()
