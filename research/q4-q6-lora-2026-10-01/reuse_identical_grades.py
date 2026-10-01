"""Carry forward a frozen grade only for identical case/first-response text."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OLD=ROOT/"artifacts/q2-lora-2026-10-01"
NEW=ROOT/"artifacts/q4-q6-lora-2026-10-01"


def main():
    old_review=json.loads((OLD/"blind-review.json").read_text())
    old_grades=json.loads((OLD/"blind-grades.json").read_text())
    lookup={}
    for row in old_review:
        key=(row["case"]["id"],row["first_response"].strip())
        lookup.setdefault(key,[]).append(row["blind_id"])
    new_review=json.loads((NEW/"blind-review.json").read_text())
    grades={}
    for row in new_review:
        ids=lookup.get((row["case"]["id"],row["first_response"].strip()),[])
        if not ids:
            continue
        source=old_grades[ids[0]]
        assert all(old_grades[bid]["correct"]==source["correct"] and old_grades[bid]["manual_second_task"]==source["manual_second_task"] for bid in ids)
        grades[row["blind_id"]]={**source,"identical_prior_blind_ids":ids}
    with (NEW/"blind-grades.json").open("x") as stream:
        json.dump(grades,stream,indent=2)
        stream.write("\n")
    print(f"Reused {len(grades)} frozen grades on exactly identical first responses; {len(new_review)-len(grades)} require new blind review.")


if __name__=="__main__":
    main()
