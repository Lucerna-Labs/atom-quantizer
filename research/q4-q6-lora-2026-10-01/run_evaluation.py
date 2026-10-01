"""Extend the frozen Q2/F16 evaluation to Q4/Q6 using identical helpers."""
import collections
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
PRIOR = ROOT / "research/q2-lora-2026-10-01"
OUT = ROOT / "artifacts/q4-q6-lora-2026-10-01"
PRECISIONS = ("Q4_K_M", "Q6_K")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


runtime = load_module("original_evaluation", PRIOR / "run_evaluation.py")
runtime.OUT = OUT


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def audit_inputs():
    prior = json.loads((ROOT / "artifacts/q2-lora-2026-10-01/input-audit.json").read_text())
    assert subprocess.check_output(["git","rev-parse","HEAD"],cwd=runtime.RUNTIME,text=True).strip() == prior["runtime_commit"]
    assert not subprocess.check_output(["git","status","--short"],cwd=runtime.RUNTIME,text=True).strip()
    checked = {}
    names = [runtime.MODELS / "Qwen3-1.7B-Base-F16.gguf", runtime.LORA,
             runtime.RUNTIME / "build/bin/llama-server", runtime.RUNTIME / "build/bin/llama-quantize",
             PRIOR / "PROTOCOL.md", PRIOR / "cases.json", PRIOR / "familiar.json"]
    for path in names:
        key = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
        checksum = sha(path)
        assert checksum == prior["files"][key]["sha256"], str(path)
        checked[key] = {"bytes":path.stat().st_size,"sha256":checksum}
    sys.path.insert(0,str(runtime.RUNTIME / "gguf-py"))
    import gguf
    models = {}
    for precision in PRECISIONS:
        path=runtime.MODELS / f"Qwen3-1.7B-Base-{precision}.gguf"
        reader=gguf.GGUFReader(str(path))
        types=dict(collections.Counter(t.tensor_type.name for t in reader.tensors))
        assert len(reader.tensors)==310
        assert types.get("Q4_K" if precision=="Q4_K_M" else "Q6_K",0)>0
        models[precision] = {"path":str(path),"bytes":path.stat().st_size,"sha256":sha(path),"tensor_types":types,"tensor_elements":sum(int(t.n_elements) for t in reader.tensors)}
    result={"at":runtime.now(),"runtime_commit":prior["runtime_commit"],"source_audit":str(ROOT/"artifacts/q2-lora-2026-10-01/input-audit.json"),"checked_existing_files":checked,"models":models,"protocol_sha256":sha(HERE/"PROTOCOL.md"),"helper_sha256":sha(PRIOR/"run_evaluation.py"),"script_sha256":sha(Path(__file__))}
    runtime.save(OUT/"input-audit.json",result)
    return result


def main():
    audit_inputs()
    cases=json.loads((PRIOR/"cases.json").read_text())+json.loads((PRIOR/"familiar.json").read_text())
    runtime.save(OUT/"execution.json",{"started_at":runtime.now(),"settings":runtime.SETTINGS,"precisions":PRECISIONS,"unscored_probe":runtime.PROBE})
    for precision in PRECISIONS:
        print(runtime.now(),precision,"checking no-adapter baseline",flush=True)
        with runtime.server(precision,False) as url:
            plain=runtime.completion(url,runtime.PROBE,probe=True)
            runtime.save(OUT/(precision+"-preflight-no-adapter.json"),plain)
        with runtime.server(precision,True) as url:
            probes=[runtime.completion(url,runtime.PROBE,scale,probe=True) for scale in (0,1,0)]
            runtime.save(OUT/(precision+"-preflight-off-on-off.json"),probes)
            checks={"off_matches_no_adapter":probes[0]["response"]["content"]==plain["response"]["content"],
                    "off_repeat_identical_text":probes[0]["response"]["content"]==probes[2]["response"]["content"],
                    "adapter_changes_text_or_probabilities":probes[0]["response"]["content"]!=probes[1]["response"]["content"] or runtime.probability_difference(probes[0],probes[1])}
            runtime.save(OUT/(precision+"-preflight-checks.json"),checks)
            assert all(checks.values()),checks
            print(runtime.now(),precision,"preflight passed",flush=True)
            with (OUT/(precision+"-outputs.jsonl")).open("x") as stream:
                count=0
                for index,case in enumerate(cases):
                    for scale in ((0,1) if index%2==0 else (1,0)):
                        result=runtime.completion(url,case["prompt"],scale)
                        row={"case":case,"precision":precision,"scale":scale,"order":count,**result}
                        stream.write(json.dumps(row,ensure_ascii=False)+"\n")
                        stream.flush()
                        count+=1
                        print(runtime.now(),precision,f"{count}/60",case["id"],f"scale={scale}",flush=True)
        print(runtime.now(),precision,"complete; owned server stopped",flush=True)
    print(runtime.now(),"ALL COMPLETE",flush=True)


if __name__=="__main__":
    main()
