# Adapted from the frozen Q2/F16 helper; grading rules unchanged.
"""Join frozen blind grades to arm identities and report all outcomes."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent.parent / "artifacts/q4-q6-lora-2026-10-01"


def main():
    mapping = json.loads((OUT / "blind-mapping.json").read_text())
    grades = json.loads((OUT / "blind-grades.json").read_text())
    review = json.loads((OUT / "blind-review.json").read_text())
    assert set(mapping) == set(grades) == {r["blind_id"] for r in review}
    rows = []
    for row in review:
        bid = row["blind_id"]
        grade = grades[bid]
        clean = not any((row["role_continuation"], row["repeated_12_word_run"], row["token_limit"], grade["manual_second_task"]))
        rows.append(dict(blind_id=bid, **mapping[bid], **grade,
                         family=row["case"]["family"], clean=clean,clean_correct=clean and grade["correct"],
                         role_continuation=row["role_continuation"],repetition=row["repeated_12_word_run"],
                         token_limit=row["token_limit"],exact_answer_field=row["exact_answer_field"]))
    summaries = []
    for suite in ("fresh","familiar"):
        for precision in ("Q4_K_M","Q6_K"):
            for scale in (0,1):
                selected=[r for r in rows if r["precision"]==precision and r["scale"]==scale and (r["family"]=="familiar")== (suite=="familiar")]
                result=dict(suite=suite,precision=precision,scale=scale,n=len(selected))
                for metric in ("correct","clean_correct","clean","role_continuation","repetition","token_limit","manual_second_task","exact_answer_field"):
                    result[metric]=sum(r[metric] for r in selected)
                result["families"]={family:{"correct":sum(r["correct"] for r in selected if r["family"]==family),"n":sum(r["family"]==family for r in selected)} for family in sorted({r["family"] for r in selected})}
                summaries.append(result)
    paired=[]
    for suite in ("fresh","familiar"):
        for precision in ("Q4_K_M","Q6_K"):
            selected=[r for r in rows if r["precision"]==precision and (r["family"]=="familiar")== (suite=="familiar")]
            off={r["case_id"]:r for r in selected if r["scale"]==0}
            on={r["case_id"]:r for r in selected if r["scale"]==1}
            paired.append(dict(suite=suite,precision=precision,
                gained=[c for c in off if not off[c]["correct"] and on[c]["correct"]],
                lost=[c for c in off if off[c]["correct"] and not on[c]["correct"]],
                both_correct=[c for c in off if off[c]["correct"] and on[c]["correct"]],
                both_wrong=[c for c in off if not off[c]["correct"] and not on[c]["correct"]]))
    result={"grading":"Same assistant reviewed outputs against frozen keys with arm labels hidden; not an independent human assessment. Exact field scores are separate from substantive correctness.",
            "blind_grades_sha256":hashlib.sha256((OUT/"blind-grades.json").read_bytes()).hexdigest(),"summaries":summaries,"paired":paired,"rows":rows}
    (OUT/"results.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({"summaries":summaries,"paired":paired},indent=2))


if __name__=="__main__":
    main()
