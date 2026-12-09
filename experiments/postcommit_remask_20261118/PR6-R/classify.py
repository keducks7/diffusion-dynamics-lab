"""Attach image-review outcomes without substituting arm-level evidence for location attribution."""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(name):
    with (HERE / f"pr6r_{name}.csv").open() as handle:
        return list(csv.DictReader(handle))


def save(name, records, extra_fields=()):
    fields = list(records[0])
    fields += [field for field in extra_fields if field not in fields]
    with (HERE / f"pr6r_{name}.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def main():
    reviews = {}
    for review in read("paired_quality"):
        for row in json.loads(review["examples"]):
            reviews[row["path"], row["arm"]] = review
    outcomes = {(row["path"], row["arm"]): row["changed_ids"]
                for row in read("intervention_coverage") if row["record"] == "COVERAGE_PATH"}
    migration = read("repetition_migration")
    classifications = {}
    for row in migration:
        key = row["path"], row["arm"]
        review = reviews.get(key)
        flags = []
        if row["status"] == "ALIGNED" and any(int(row[field]) < 0 for field in
                ("R1_delta", "R1_FUNCTION_delta", "R2_delta", "R3_delta", "PARTIAL_PHRASE_delta")):
            flags.append("Lexical Reduction")
        if row["verified_local_migration"] == "True":
            flags.append("Lexical Migration")
        if review and review["blind"] in ("Q01", "Q03", "Q06", "Q07"):
            flags.append("Semantic Persistence")
        if review and "Lexical Reduction" in flags and (json.loads(review["lost"]) or json.loads(review["wrong"])):
            flags.append("Quality Degradation")
        if outcomes.get(key) == "False":
            flags.append("No Effect")
        if not review and not flags:
            flags.append("Uncertain")
        row.update(migration_classifications_json=json.dumps(flags), quality_case=(review or {}).get("blind", "MISSING"),
                   verified_genuine_reduction="False" if review else "MISSING")
        classifications[key] = row
    save("repetition_migration", migration)
    deferred = read("deferred_candidate_dynamics")
    for row in deferred:
        arm_case = row["path"], row["arm"]
        review = reviews.get(arm_case)
        result = row["trajectory_class"]
        if result == "CHANGED_PENDING_QUALITY_GRADE":
            # Final target non-detection and whole-text damage can be paired; which changed token caused it is unknown.
            if review and row["target_exists_final"] == "False" and (json.loads(review["lost"]) or json.loads(review["wrong"])):
                result = "E_WHOLE_OUTPUT_DAMAGE"
            else:
                result = "F_UNCONFIRMED_POSITION_OUTCOME"
        row.update(outcome_class=result,
                   quality_case=(review or {}).get("blind", "MISSING"),
                   path_classifications=classifications.get(arm_case, {}).get("migration_classifications_json", "[]"))
    save("deferred_candidate_dynamics", deferred)


if __name__ == "__main__":
    main()
