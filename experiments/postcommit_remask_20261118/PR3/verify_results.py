"""Independently validate archived PR3 states, write budgets and costs."""
from collections import Counter
import json
from pathlib import Path

from analyze import ROOT, EVIDENCE, PR2, read_gz, read, MASK, EOT
from freeze import ARMS, digest

BLOCKED={126081,126080,126346,126347}


def loop_branch(frames,before,end,quota,remask=(),exclude=(),archive=None):
    assert len(frames)==len(quota)
    state=before.copy()
    before_end=before.index(EOT) if EOT in before else None
    for index,(f,q) in enumerate(zip(frames,quota)):
        assert f["before"]==state
        assert len(f["positions"])==len(f["ids"])==len(set(f["positions"]))==q
        if index==0:
            assert not set(f["positions"])&set(exclude)
            assert sorted(p for p,_ in f["remasked"])==sorted(remask)
        else:
            assert not f["remasked"] and not f["veto"]
        current_end=state.index(EOT) if EOT in state else len(state)
        for pos,token in zip(f["positions"],f["ids"]):
            assert pos<current_end and state[pos]==MASK and token not in BLOCKED|{MASK}
            state[pos]=token
        assert state==f["after_natural_commit"]
        for pos,old in f["remasked"]:
            assert state[pos]==old and pos not in f["positions"]
            state[pos]=MASK
        assert state==f["after"]
        if archive:
            old=archive[index]
            assert all(f[k]==old[k] for k in ("before","after","positions","forward"))
            assert f["ids"]==old["proposed"]
    assert state.index(EOT)==end and MASK not in state[:end]
    assert before_end==end
    return state


def check_a(plan):
    count=0
    results=[]
    threshold_matches=Counter()
    for a in plan["A"]:
        im,L,ref=a["image"]["image_id"],a["L"],a["reference"]
        archived=read_gz(PR2/f"gpu_evidence/L{L}/{im}.json.gz")
        assert archived["nfe"]==a["threshold_nfe"]
        this={}
        for arm,steps in a["arms"].items():
            r=read_gz(EVIDENCE/f"L{L}/{im}_{arm}.json.gz")
            assert r["arm"]==arm and r["L"]==r["B"]==L and r["S"]==steps and r["image_id"]==im
            assert len(r["trace"])==r["nfe"]==steps and r["status"]=="COMPLETE"
            assert r["f1"]["pass"] and r["f1"]["logits_sha"]==archived["f1"]["post_filter_logits_sha256"]
            state=[MASK]*L
            base,remaining=divmod(L,steps)
            for step,f in enumerate(r["trace"],1):
                assert f["forward"]==step and f["before"]==state
                assert len(f["positions"])==len(f["proposed"])==base+(step<=remaining)
                assert sorted(j for j,row in f["native_candidates"])==[i for i,z in enumerate(state) if z==MASK]
                for j,token in zip(f["positions"],f["proposed"]):
                    assert state[j]==MASK and token not in BLOCKED|{MASK}
                    state[j]=token
                assert state==f["after"]
            assert state==r["raw_ids"] and state[:state.index(EOT)]==r["ids"] and MASK not in state
            same=r["ids"]==archived["ids"]
            threshold_matches[arm]+=same
            count+=r["nfe"]
            results.append(dict(image_id=im,L=L,arm=arm,actual_nfe=r["nfe"],threshold_nfe=archived["nfe"],
                  logits_sha_matches_PR2=True,same_ids_as_threshold=same,same_text_as_threshold=r["text"]==archived["text"]))
            this[arm]=r
        assert [f["positions"] for f in this["A1"]["trace"]]!=[f["positions"] for f in this["A2"]["trace"]]
    assert len(results)==16
    return count,results,dict(threshold_matches)


def check_b(plan):
    count=0
    equal_b3b1=equal_b3b4=0
    returned_arms=Counter()
    restoration={}
    b_checks={}
    for c in plan["B"]:
        name,L=c["case_id"],c["L"]
        meta=read(EVIDENCE/f"L{L}/{name}_validation.json")
        assert meta["status"]=="PASS" and meta["virtual_equal"] and meta["geometry_match"]
        costs=read(EVIDENCE/f"L{L}/{name}_cost.json")
        assert costs["actual_forwards_by_arm"]["trigger"]==costs["shared_trigger_forwards"]==1
        arms_file=read_gz(EVIDENCE/f"L{L}/{name}_arms.json.gz")
        raw=arms_file["arms"]
        assert [x["arm"] for x in raw]==list(ARMS)
        counts=Counter(trigger=1)
        arms={}
        for r in raw:
            arm=r["arm"]
            if arm=="B4" and c["ordinary"] is None:
                assert r["status"]=="NOT_RUN_NO_LEGAL_MATCH"
                continue
            assert r["status"]=="COMPLETE" and r["nfe"]==c["actual_nfe"]
            b=c["budget"]
            remask=c["ordinary"]["positions"] if arm=="B4" else c["remask"] if arm in ("B2","B3") else []
            veto=c["veto"] if arm in ("B1","B3","B4") else []
            q=b["remask"] if remask else b["native"]
            result=loop_branch(r["trace"],c["state"],b["stable_eot"],q,remask,veto,
                  c["native_suffix"] if arm=="B0" else None)
            assert result==r["raw_ids"] and r["ids"]==result[:b["stable_eot"]]
            assert sum(q)-sum(b["native"])==len(remask)==r["revoked_count"]==r["extra_natural_writes"]
            assert r["natural_writes"]==sum(q)
            if arm=="B0":
                assert result==c["native_raw_ids"] and r["ids"]==c["native_ids"]
            if remask:
                earliest=r["trace"][1]
                for j in remask:
                    assert earliest["before"][j]==MASK
                    old=c["state"][j]
                    probs=next(z for z in earliest["target_predictions"] if z["position"]==j)
                    assert probs["old_id"]==old and probs["is_mask"]
                    restoration[f"{name}_{arm}_{j}"]=dict(old_id=old,first_prediction=probs["top1"],first_old_p=probs["old_p"],
                            returned=result[j],restored=result[j]==old,first_reforecast=earliest["forward"])
            counts[arm]=len(r["trace"])-1
            returned_arms[arm]+=1
            arms[arm]=r
        equal_b3b1+=arms["B3"]["ids"]==arms["B1"]["ids"]
        if "B4" in arms:
            equal_b3b4+=arms["B3"]["ids"]==arms["B4"]["ids"]
        assert counts==Counter(costs["actual_forwards_by_arm"])
        whole=sum(counts.values())
        assert costs["total_forwards"]==whole
        count+=whole
        b_checks[name]=dict(image_id=c["image_id"],actual_nfe=c["actual_nfe"],logical_suffix=c["actual_nfe"]-c["F"]+1,
            actual_forward_calls=whole,measured_arms=len(arms),B0_exact=True,
            B3_equals_B1=arms["B3"]["ids"]==arms["B1"]["ids"],
            B3_equals_B4=None if "B4" not in arms else arms["B3"]["ids"]==arms["B4"]["ids"])
    return count,b_checks,dict(returned_arms),equal_b3b1,equal_b3b4,restoration


def main():
    p=ROOT/"plan.json"
    assert digest(p)==(ROOT/"plan.sha256").read_text().strip()
    for line in (EVIDENCE/"final_outputs.sha256").read_text().splitlines():
        h,name=line.split(maxsplit=1)
        assert digest(EVIDENCE/name)==h
    assert read(EVIDENCE/"dispatch_state.json")["status"]=="COMPLETE"
    plan=read(p)
    cA,a,eq=check_a(plan)
    cB,b,arms,eq1,eq4,recovery=check_b(plan)
    assert cA==2946 and cB==436 and cA+cB==3382
    assert sum(arms.values())==28
    assert eq=={"A1":8,"A2":1} and eq1==5 and eq4==2
    dest=ROOT/"pr3_validation.json"
    dest.write_text(json.dumps(dict(status="PASS",A_new_forwards=cA,B_new_forwards=cB,
        shared_B_trigger_forward=6,all_new_forwards=cA+cB,A_detail=a,A_ids_equal_threshold=eq,
        B_detail=b,measured_B_arms=arms,B3_same_ids_as_B1=eq1,B3_same_ids_as_B4=eq4,restoration=recovery),
        ensure_ascii=False,indent=2)+"\n")
    print("Validated all 16 A paths, six exact B0 replays and 28 recorded B branches")


if __name__=="__main__":
    main()
