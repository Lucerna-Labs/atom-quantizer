"""Run the four preregistered longer math04 completions separately."""
import json
from run_evaluation import HERE, ROOT, PRIOR, runtime


def main():
    out=ROOT/"artifacts/q4-q6-lora-2026-10-01/length-check"
    out.mkdir(exist_ok=False)
    runtime.OUT=out
    runtime.SETTINGS=dict(runtime.SETTINGS,n_predict=1024)
    case=next(c for c in json.loads((PRIOR/"cases.json").read_text()) if c["id"]=="math04")
    runtime.save(out/"execution.json",{"settings":runtime.SETTINGS,"case":case,"protocol_sha256":runtime.sha(HERE/"LENGTH-CHECK-PROTOCOL.md")})
    with (out/"outputs.jsonl").open("x") as stream:
        for precision in ("Q4_K_M","Q6_K"):
            with runtime.server(precision,True) as url:
                for scale in (0,1):
                    result=runtime.completion(url,case["prompt"],scale)
                    stream.write(json.dumps({"case":case,"precision":precision,"scale":scale,**result})+"\n")
                    stream.flush()
                    print(runtime.now(),precision,scale,"finished",flush=True)


if __name__=="__main__":
    main()
