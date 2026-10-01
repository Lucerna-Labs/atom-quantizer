# Adapted from the frozen Q2/F16 helper; grading rules unchanged.
"""Prepare arm-label-blind grading packets and fixed mechanical diagnostics."""
import hashlib
import json
import random
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent.parent / "artifacts/q4-q6-lora-2026-10-01"
ROLE = re.compile(r"(?im)^\s*#{1,6}\s*(?:User|Assistant|Student|Teacher|Response|Human|System)\b[^\n]*|<\|im_start\|>|<\|start_header_id\|>")


def normalized(value):
    value = value.lower().strip().replace("**", "").replace("`", "")
    value = re.sub(r"(?<=\d)\.0+\b", "", value)
    return re.sub(r"\s+", "", value.rstrip(" ."))


def diagnostics(row):
    response = row["response"]
    text = response["content"]
    role = ROLE.search(text)
    first = text[:role.start()] if role else text
    words = re.findall(r"\w+", first.lower())
    grams = [tuple(words[i:i+12]) for i in range(max(0,len(words)-11))]
    repeated = len(grams) != len(set(grams))
    fields = re.findall(r"(?im)(?:^|\b)(?:final\s+)?answer\s*:\s*([^\n]+)", first)
    expected = row["case"].get("answer")
    exact = bool(expected and fields and all(normalized(value) == normalized(expected) for value in fields))
    return dict(first_response=first, role_continuation=bool(role), continuation_excerpt=text[role.start():role.start()+180] if role else "",
                repeated_12_word_run=repeated, token_limit=response.get("stop_type") == "limit" or response.get("stopped_limit",False),
                answer_fields=fields, exact_answer_field=exact)


def main():
    rows = []
    for precision in ("Q4_K_M","Q6_K"):
        items = [json.loads(line) for line in (OUT / (precision + "-outputs.jsonl")).read_text().splitlines()]
        assert len(items) == 60, (precision,len(items))
        rows.extend(items)
    random.Random(20261002).shuffle(rows)
    blind = []
    mapping = {}
    for index,row in enumerate(rows):
        bid = f"T{index+1:03}"
        details = diagnostics(row)
        blind.append({"blind_id":bid,"case":row["case"],"output":row["response"]["content"],**details})
        mapping[bid] = {"precision":row["precision"],"scale":row["scale"],"case_id":row["case"]["id"],"order":row["order"],"raw_response_sha256":hashlib.sha256(json.dumps(row["response"],sort_keys=True).encode()).hexdigest()}
    for name,value in (("blind-review.json",blind),("blind-mapping.json",mapping)):
        path=OUT/name
        with path.open("x") as stream:
            json.dump(value,stream,ensure_ascii=False,indent=2)
            stream.write("\n")
    print("Prepared 120 outputs; mapping saved separately from blind review.")


if __name__ == "__main__":
    main()
