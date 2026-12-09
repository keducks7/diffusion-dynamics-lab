"""Add consecutive duration and image-level fixed entropy-bin conversion to archive rows."""
from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean

HERE=Path(__file__).resolve().parent

def rows(name):
    with (HERE/name).open() as f:yield from csv.DictReader(f)

def main():
    frames=defaultdict(set)
    for r in rows("pr6_virtual_risk_audit.csv"):
        if r["category"]!="REAL_ALREADY":
            frames[(r["path"],r["event"])].add(int(r["forward"]))
    original=HERE/"pr6_entropy_persistence.csv"
    tmp=original.with_suffix(".tmp")
    bins=defaultdict(dict)
    with original.open() as f,tmp.open("w",newline="") as output:
        reader=csv.DictReader(f)
        writer=csv.DictWriter(output,reader.fieldnames+["consecutive_active_from_measurement"])
        writer.writeheader()
        for r in reader:
            seen=frames[r["path"],r["event"]]
            start=int(r["forward"])
            contiguous=0
            while start+contiguous in seen:
                contiguous+=1
            r["consecutive_active_from_measurement"]=contiguous
            writer.writerow(r)
            if r["match_kind"]=="FIRST_ACTIVE_MASK":
                bins[r["image_id"],r["kind"],r["path"],r["event"]][r["position"]]=r
    tmp.replace(original)
    grouped=defaultdict(lambda:defaultdict(list))
    for (image,kind,_,_),dd in bins.items():
        parts=list(dd.values())
        avg=mean(float(r["entropy"]) for r in parts)
        level="LT_2_NAT" if avg<2 else "GE_2_NAT"
        grouped[kind,level][image].append(parts[0]["outcome"]!="DISAPPEARED")
    print([(k,len(a),sum(map(len,a.values())),round(mean(mean(v) for v in a.values()),3)) for k,a in sorted(grouped.items())])

if __name__=="__main__":
    main()
