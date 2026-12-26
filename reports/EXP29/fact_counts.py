"""Audit absolute repeat mentions within a manually checked, named fact inventory.

Patterns propose a sentence-to-fact link. They are not model inputs or an online
detector. Complete variants are checked against image and full-text differences.
"""
import csv,json,re
from pathlib import Path
from collections import Counter
H=Path(__file__).resolve().parent

# (review identity, visually verified, lexical cues all required in one sentence)
FACTS={
478009:[('bathroom',1,'bathroom'),('bathtub',1,'bathtub'),('toilet',1,'toilet'),
        ('white_shower_curtain',1,'white&curtain'),('open_toilet_lid',1,'toilet&lid&open'),
        ('tiled_floor',1,'floor&til'),('window',1,'window'),('simple_setting',0,'simple|minimalis')],
544519:[('face_closeup',1,'close-up&face'),('mouth_teeth_attention',1,'mouth&teeth'),
        ('toothbrush_blue',1,'brush&blue'),('brush_by_mouth',1,'brush&mouth'),
        ('brushing_teeth',1,'brush&teeth'),('oral_hygiene',0,'hygiene|dental care'),
        ('toothpaste',0,'toothpaste'),('dark_hair',1,'dark&hair'),('blurred_background',1,'background&blur')],
566042:[('giraffes',1,'giraffe'),('six_animals',0,'six|6&giraffe'),('semicircle',0,'semi.?circle'),
        ('face_camera',0,'fac(e|ing)|turned&towards the camera|the camera'),
        ('greenery',1,'greenery|foliage|vegetation'),('long_necks',1,'long&neck'),
        ('spotted_coats',1,'spott&coat|skin|fur|pattern'),('habitat_speculation',0,'savanna|woodland')],
89839:[('shirt_white',1,'white&shirt'),('striped_tie',1,'strip&tie'),
       ('top_hat',1,'top hat'),('watch_held',1,'hold|holding|holds&watch'),
       ('gold_chain',1,'gold|golden&chain'),('black_watch_face',0,'black&face&watch'),
       ('looks_at_watch',0,'looking&watch'),('caption_words',1,'curiouser'),
       ('plain_light_background',1,'background&plain|light')],
73773:[('seated_wooden_bench',1,'sit|seated&wooden&bench'),('reading_newspaper',1,'read|engrossed&newspaper'),
       ('dark_jacket_blue_accents',1,'jacket&blue'),('blue_jeans',1,'blue&jeans'),
       ('sunglasses',1,'sunglasses'),('bench_paving',1,'bench&paved|paving|pavement'),
       ('metal_pole',1,'pole'),('leaves',1,'leaves'),('outdoor_setting',1,'outdoor')],
97465:[('holding_phone',1,'hold|hands&smartphone|mobile|phone'),('colored_screen',1,'colorful|vibrant|bright&screen|interface|smartphone'),
       ('hands_visible',1,'hands|fingers'),('touching_screen',1,'interact|touch|finger|using&screen|display'),
       ('onscreen_app',0,'game|application'),('blurred_background',1,'background&blur')],
551849:[('beard',1,'beard'),('mustache',1,'mustache|moustache'),('striped_hat',1,'strip&hat|cap'),
       ('black_sleeveless_top',1,'black&sleeveless|tank'),('khaki_pants',1,'khaki|tan&pants|shorts'),
       ('banana_at_mouth',1,'banana&mouth|bite|eating|eat'),('puddle',1,'puddle'),
       ('outside_street',0,'street|sidewalk'),('relaxed_atmosphere',0,'casual|relaxed')],
101948:[('black_suit',1,'black&suit'),('white_shirt',1,'white&shirt'),('red_tie',1,'red&tie'),
       ('adjust_tie',1,'adjust|fix|straighten&tie'),('glasses',1,'glasses'),
       ('pleasant_expression',0,'cheerful|smiling|smile'),('plain_background',1,'background&plain|clean|white|neutral'),
       ('focus_man',0,'focus&man|person')],
206433:[('pair_standing_side_by_side',1,'two|both&side by side|standing together'),('smiling',1,'smil'),
       ('gray_left_shirt',1,'gray|grey&shirt'),('red_ties',1,'red&tie'),('right_pink_shirt',1,'pink&shirt'),
       ('tie_badges',1,'button|badge|pin&tie'),('other_people_in_background',1,'background&people|person|figure'),
       ('guitar_case',0,'guitar case'),('social_gathering',0,'social|gathering|event'),
       ('indoor_light',0,'lighting&artificial|indoor|warm')],
477689:[('curly_hair',1,'curly|curls&hair'),('white_outer',1,'white&blouse|shirt|outer'),
       ('black_inner',1,'black&dress|top|garment'),('black_red_neckwear',1,'black&red&tie|necklace|scarf'),
       ('independent_necklace',0,'necklace'),('wood_background',1,'wood&door|background|plank|panel'),
       ('smile',1,'smil|cheerful'),('posing',0,'pos(e|ing)')],
}
def sent(text):
    # Count a named fact at most once per readable sentence. Include readable last fragments.
    return [s.lower().replace('’',"'") for s in re.split(r'[.!?\n\r]+',text) if len(s.split())>=3]

def counts(i,text):
    units=sent(text)
    return {name:sum(all(re.search(term,s) for term in cue.split('&')) for s in units)
            for name,_,cue in FACTS[i]}

def count_repeated(d):
    return sum(max(0,n-1) for n in d.values())

if __name__=='__main__':
    from audit import raw
    candidates={}
    for r in raw():
        if r['kind']=='BRANCH' and r['status']=='COMPLETE':
            candidates[r['image_id'],r['arm']]=r
    out=[]
    for (i,arm),r in candidates.items():
        base=candidates.get((i,'NATIVE'))
        if base is None:continue
        before=counts(i,base['text']);after=counts(i,r['text'])
        out.append(dict(image_id=i,arm=arm,frozen_named_facts=len(before),
          repeat_absolute_before=count_repeated(before),repeat_absolute_after=count_repeated(after),
          retained_supported=sum(n>0 and after[k]>0 and bool(q) for k,q,_ in FACTS[i] for n in [before[k]]),
          supported_baseline=sum(before[k]>0 and q for k,q,_ in FACTS[i]),
          changed_linked_facts=json.dumps({k:[before[k],after[k]] for k in before if before[k]!=after[k]}),
          evidence='ASSISTED_LINKING_NAMED_INVENTORY; NOT OPEN_ENDED_EXHAUSTIVE'))
    if out:
        with (H/'named_fact_counts.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,list(out[0]));w.writeheader();w.writerows(out)
