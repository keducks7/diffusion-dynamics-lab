"""Verify E1/E2-A and freeze E2-B positions before any new model calls."""
from collections import Counter
import csv
from itertools import combinations
import json
import hashlib
from math import comb
from pathlib import Path
import random
import sys

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
E2A=BASE/'e2a'
SEED=20261118
PANEL='08cac1c57107def8df1fb6a534e9b2517b92251949a9138df75d4064e6ff2ec2'
STATES=('Vanilla_S32_022','Vanilla_S32_007')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def freeze_arms(case, legal, position_rows):
    # Operational text relations fixed from the original sentence and E1 word boundaries.
    if case=='Vanilla_S32_022':
        related2=(113,116)   # "trees in the background" entity and location
        anchor2=(113,121)    # "trees" + subtoken of "grandeur", across comma
        adjacent2=(119,120)  # "to the" consecutive control
        related4=(112,113,114,116)  # "see trees in the background"
        nonrelated4=(110,113,121,125)
    else:
        related2=(36,40)  # "left side of the image" locative attribute and entity
        anchor2=(36,42)   # "left" + "while", across comma
        adjacent2=(38,39) # "of the" consecutive control
        related4=(33,36,37,40)  # "located on the left side of the image"
        nonrelated4=(32,36,42,44)
    for positions in [related2,anchor2,adjacent2,related4,nonrelated4]:
        assert set(positions)<=set(legal)
        assert len(positions)==len(set(positions))
    rows=[]
    def enroll(k,fixed):
        all_pairs=list(combinations(legal,k))
        used={positions for _,positions,_ in fixed}
        # Draw uniformly among distinct, registered-eligible tuples.
        available=[p for p in all_pairs if p not in used]
        rng=random.Random(f'{SEED}:{case}:k{k}:random')
        random_arm=('Matched Random',rng.choice(available),'同一合法第二副本内固定种子均匀抽样，排除其他预登记组合')
        for arm,positions,relation in [*fixed,random_arm]:
            rows.append(dict(case_id=case,k=k,arm=arm,positions=list(positions),relation=relation,
                arm_id=f'{case}_k{k}_'+','.join(map(str,positions)),
                token_fragments=[position_rows[p]['token_text'] for p in positions],
                confidence=[position_rows[p]['e2a_probe_probability'] for p in positions],
                overall_combinations=comb(len(legal),k),random_pool=len(available)))
        assert len({r['arm_id'] for r in rows if r['k']==k})==4
    enroll(2,[('Related Pair',related2,'同一实体定位短语内的两个非连续内容位置'),
              ('Anchor-matched Non-related',anchor2,'保留首个实体或定位锚点，第二位置移到逗号之外的另一短语'),
              ('Adjacent Pair',adjacent2,'同一句内的连续功能词，两位置均合法')])
    local_spans=[tuple(legal[i:i+4]) for i in range(len(legal)-3) if legal[i+3]-legal[i]==3]
    local4=min((p for p in local_spans if p not in (related4,nonrelated4)),
               key=lambda p:(abs(sum(p)/4-(legal[0]+legal[-1])/2),p))
    enroll(4,[('Local Span',local4,'距第二副本中点最近的连续四位置'),
              ('Related Span',related4,'实体定位短语内预登记的动作、实体和位置成分'),
              ('Non-related Span',nonrelated4,'句首或边界与不同短语中的位置组合')])
    return rows


def main():
    sys.path.insert(0,str(BASE))
    from e1 import align, map_events, spans, TOKENIZER, MASK, EOS
    from tokenizers import Tokenizer
    tk=Tokenizer.from_file(str(TOKENIZER))
    panel_bytes=(BASE/'e1_cases.jsonl').read_bytes()
    assert sha(panel_bytes)==PANEL==read(BASE/'e1_audit.json')['panel_sha256']
    panel={c['case_id']:c for c in map(json.loads,panel_bytes.splitlines())}
    m=read(E2A/'e2a_manifest.json')
    a=read(E2A/'input.json')
    assert m['e1_panel_sha256']==a['panel_sha256']==PANEL
    assert m['gate1_passed'] and m['gate2_passed'] and m['complete']['interventions']==20
    assert m['sha256']['input.json']==sha((E2A/'input.json').read_bytes())
    source_files=['e2a_manifest.json','e2a_native_validation.json','e2a_results.jsonl','e2a_position_summary.csv']
    source_sha={name:sha((E2A/name).read_bytes()) for name in source_files}
    for name in source_files[1:]:assert m['deliverable_sha256'][name]==source_sha[name]
    core=BASE/'sources/p5v/repair_core_executed.py'
    assert sha(core.read_bytes())==m['p5v_executed_core_sha256'] and b'logits.clone()' in core.read_bytes()
    rows=list(csv.DictReader((E2A/'e2a_position_summary.csv').open()))
    results={r['intervention_id']:r for r in map(json.loads,(E2A/'e2a_results.jsonl').read_text().splitlines())}
    states={}
    singles=[]
    arms=[]
    archived={}
    source_vision={}
    source_probe={}
    for ident in STATES:
        state=panel[ident]
        assert [state[k] for k in ('L','B','steps','method')]==[128,128,32,'Vanilla']
        assert state['final_state_verified'] and state['raw_ids']==a['states'][ident]['raw_ids']
        assert state['trace_sha256']==a['states'][ident]['trace_sha256']
        assert sha((BASE/state['image_path']).read_bytes())==state['image_sha256']
        assert sha((BASE.parents[1]/state['source_trace_path']).read_bytes())==state['trace_sha256']
        raw=state['raw_ids']
        end=raw.index(EOS)
        assert state['eos_position']==end and raw[:end]==state['effective_ids'] and MASK not in raw
        layout=align(tk,state['original_text'],raw[:end],True)
        assert layout['roundtrip_exact'] and [list(p) for p in layout['layout_offsets']]==state['token_mapping']['layout_offsets']
        events=spans(state['original_text'])
        map_events(events,layout)
        original_target=next(c['target'] for c in a['candidates'] if c['case_id']==ident and c['target_type']=='S' and c['disposition']=='eligible')
        target=next(e for e in events if e['type']=='S' and e['later_chars']==original_target['later_chars'])
        assert target==original_target and target['strict_complete_sentence_pair']
        first=set(target['first_token_overlaps'])
        legal=list(target['later_copy_only_positions'])
        assert set(legal)==set(target['later_token_overlaps'])-first
        assert all(i<end and i in layout['legal_positions'] for i in legal)
        control=read(E2A/'run/controls'/f'{ident}.json')
        vision=read(E2A/'run/vision'/f'{ident}.json')
        assert control['raw_ids_before']==control['raw_ids_after']==raw and control['actual_forward']==4
        assert vision['prompt_sha256']==sha(vision['prompt'].encode()) and vision['image_sha256']==state['image_sha256']
        assert vision['expanded_prompt_tokens']==state['expanded_prompt_tokens']
        source_vision[ident]=vision
        source_probe[ident]={k:control[k] for k in ('all_old_token_probabilities_before','native_forward_calls','forward_states')}
        covered={}
        for r in rows:
            if r['case_id']!=ident or r['target_type']!='S' or r['status']!='measured':continue
            p=int(r['token_position'])
            assert p in legal and not r['target_repeat_eliminated']=='True'
            intervention=results[r['intervention_id']]
            original_file=E2A/'run/interventions'/f"{r['intervention_id']}.json"
            assert sha(original_file.read_bytes())==intervention['artifact_sha256']
            assert intervention['actual_forward']==4 and intervention['positions']==[p]
            assert intervention['raw_ids_before']==raw and intervention['image_condition']=='Real Image'
            assert intervention['all_old_token_probabilities_before']==control['all_old_token_probabilities_before']
            assert intervention['native_forward_calls']==control['native_forward_calls']
            covered[p]=r['intervention_id']
            archived[r['intervention_id']]=read(original_file)
        states[ident]=dict(state,target=target,legal=legal,source_vision=vision,source_probe=source_probe[ident])
        position_rows={}
        for p in target['later_token_overlaps']:
            start,endchar=layout['layout_offsets'][p]
            row=dict(case_id=ident,position=p,original_token_id=raw[p],char_start=start,char_end=endchar,
                token_text=state['original_text'][start:endchar],second_copy=True,overlap_first=p in first,
                legal_T2M=p in legal,e2a_reuse=covered.get(p),e2a_probe_probability=control['all_old_token_probabilities_before'][p])
            position_rows[p]=row
            singles.append(row)
        arms.extend(freeze_arms(ident,legal,position_rows))

    assert len(singles)==30 and len(archived)==9 and len(arms)==16
    payload=dict(panel_sha256=PANEL,model_revision=m['model_revision'],vision_revision=m['vision_revision'],
        core_sha256=sha(core.read_bytes()),source_e2a_sha256=source_sha,states=states,singles=singles,
        arms=arms,reused_single_branches=archived,model_seed=0,selection_seed=SEED,budget=4,
        gate4_rule=('Run pre-frozen K4 for a state only if every legal single is valid and leaves the target, '
                    'and either all four K2 arms leave it or Related beats both equal-K Random and anchor-matched controls. '
                    'Unknown anchor mapping never triggers K4.'))
    write(HERE/'input.json',payload)
    state_summary={i:dict(legal=len(states[i]['legal']),reused=sum(r['case_id']==i and r['e2a_reuse'] is not None for r in singles)) for i in STATES}
    write(HERE/'gate0_local.json',dict(passed=True,panel_sha256=PANEL,candidate_sha256=sha((HERE/'input.json').read_bytes()),
          states=state_summary,k2_reserved=8,k4_pre_frozen_conditional=8))
    print(state_summary)
    for r in arms:print(r['case_id'],r['k'],r['arm'],r['positions'],r['token_fragments'])


if __name__=='__main__':
    main()
