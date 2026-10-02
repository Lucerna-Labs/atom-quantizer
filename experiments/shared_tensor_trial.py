"""Execute and audit the fixed complete-model shared-storage comparison."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from .full22.data import ROOT, SOURCE, sha256
from .shared_tensor_storage import PROFILES

D05 = ROOT / "artifacts/six-bit-frontier-2026-10-01"
BASELINE = D05 / "activation/model.a22"
DECODED = D05 / "activation/model.gguf"
NATIVE = ROOT / "target/release/atom-quantizer"
PPL = ROOT / "third_party/llama.cpp/build/bin/llama-perplexity"
EXPECTED_MODEL = "4c9d806f45ec68dda196a966421857a7ff6d21c96e1dfe2393b378c82a2552d8"


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def command(args, output):
    with output.open("x") as log:
        done = subprocess.run(list(map(str, args)), cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    if done.returncode:
        raise RuntimeError(f"exit {done.returncode}: {output}")


def evaluate(model, name, out):
    prior = json.loads((D05 / "evaluations/new-final-six-activation.json").read_text())
    args = prior["command"][:]
    args[args.index("-m") + 1] = str(model)
    started = time.monotonic()
    log = out / (name + ".ppl.log")
    command(args, log)
    text = log.read_text()
    match = re.search(r"Final estimate: PPL = ([0-9.]+) \+/- ([0-9.]+)", text)
    if not match:
        raise ValueError("missing final perplexity")
    result = {"name":name, "command":args, "perplexity":float(match[1]), "standard_error":float(match[2]),
              "model_sha256":sha256(model), "log_sha256":sha256(log),
              "corpus_sha256":sha256(D05/"new-final.txt"), "seconds":time.monotonic()-started,
              "data_use":"Replay on already-used corpus, not a fresh holdout."}
    save(out / (name + ".ppl.json"), result)
    return result


def run(out):
    out = Path(out).resolve()
    if (out / "manifest.json").exists():
        raise ValueError("trial already initialized")
    out.mkdir(parents=True, exist_ok=True)
    required = {SOURCE:"53f86c219b099fa84cd005f1b22572f6c4e53f8ba242fb8074f600712abe9c5b",
                BASELINE:"27d36037a432c5cefeeb0c1f62505377f469365027e00372d30b1840c4608a83",
                DECODED:EXPECTED_MODEL}
    if any(sha256(path) != expected for path, expected in required.items()):
        raise ValueError("pinned model identity differs")
    runtime = json.loads((D05 / "runtime.json").read_text())
    if sha256(PPL) != runtime["executable"] or any(sha256(path) != h for path, h in runtime["libraries"].items()):
        raise ValueError("pinned perplexity runtime differs")
    scripts = [ROOT/"experiments"/name for name in ("shared_tensor_storage.py", "shared_tensor_survey.py", "shared_tensor_trial.py")]
    scripts += [ROOT/"research/shared-tensor-storage-2026-10-02/PROTOCOL.md", ROOT/"tests/test_shared_tensor_storage.py"]
    identities = {str(p):sha256(p) for p in [*required, NATIVE, PPL, D05/"new-final.txt", *scripts]}
    identities.update({str(p):h for p,h in runtime["libraries"].items()})
    save(out/"manifest.json", {"sha256":identities, "profiles":PROFILES, "runtime":runtime})
    snapshots = out / "source-snapshot"
    snapshots.mkdir()
    for path in scripts:
        shutil.copy2(path, snapshots/path.name)
    print("IDENTITIES VERIFIED", flush=True)
    # The independent survey is read-only and uses one NumPy sorting thread.
    survey_log = (out/"survey.log").open("x")
    survey = subprocess.Popen([sys.executable,"-m","experiments.shared_tensor_survey","--source",str(SOURCE),
                               "--baseline",str(BASELINE),"--out",str(out/"survey.json")],cwd=ROOT,stdout=survey_log,stderr=subprocess.STDOUT)
    results = {}
    try:
        for profile in PROFILES:
            started = time.monotonic()
            print("ENCODE", profile, flush=True)
            destination = out/(profile+".tsh")
            try:
                command([sys.executable,"-m","experiments.shared_tensor_storage","pack",BASELINE,"--out",destination,"--profile",profile],out/(profile+".pack.json"))
                packed = json.loads((out/(profile+".pack.json")).read_text())
                if packed["bytes"] != destination.stat().st_size or packed["sha256"] != sha256(destination):
                    raise ValueError("packed artifact differs from receipt")
                ledger = packed["header_bytes"] + packed["container_overhead"] + sum(v["compressed_bytes"] for v in packed["streams"].values())
                if ledger != packed["bytes"]:
                    raise ValueError("complete byte ledger differs")
                reconstructed = out/(profile+".a22")
                trace = out/(profile+".unpack.trace")
                command(["/usr/bin/strace","-f","-e","trace=%file","-o",trace,sys.executable,"-m",
                         "experiments.shared_tensor_storage","unpack",destination,"--out",reconstructed],out/(profile+".unpack.json"))
                trace_text = trace.read_text()
                if str(BASELINE) in trace_text or str(ROOT/"models") in trace_text or re.search(r'"[^"\n]*\.acal"',trace_text):
                    raise ValueError("decoder opened source weights or calibration")
                restored = json.loads((out/(profile+".unpack.json")).read_text())
                if restored["restored_records"] != 272:
                    raise ValueError("incomplete reconstruction")
                model = out/(profile+".gguf")
                command([NATIVE,"decode",reconstructed,"--out",model],out/(profile+".native.log"))
                if sha256(model) != EXPECTED_MODEL:
                    raise ValueError("decoded full model differs")
                results[profile] = {"status":"MEASURED", "g0_exact":True, "g1_accounting":True,
                    "bytes":packed["bytes"], "artifact_sha256":packed["sha256"],
                    "decoded_sha256":EXPECTED_MODEL, "restored_records":272,
                    "standalone_trace_sha256":sha256(trace), "seconds":time.monotonic()-started}
                print("DECODE VERIFIED", profile, packed["bytes"], flush=True)
            except Exception as error:
                results[profile] = {"status":"INCONCLUSIVE", "error":repr(error), "seconds":time.monotonic()-started}
                print("FAILED", profile, repr(error), flush=True)
            save(out/"progress.json",results)
        survey_return = survey.wait()
        if survey_return:
            raise RuntimeError(f"survey exit {survey_return}")
    finally:
        if survey.poll() is None:
            survey.terminate()
            try:
                survey.wait(timeout=20)
            except subprocess.TimeoutExpired:
                survey.kill()
                survey.wait()
        survey_log.close()
    if any(results[p]["status"] != "MEASURED" for p in PROFILES):
        save(out/"summary.json", {"status":"INCONCLUSIVE", "profiles":results})
        raise ValueError("at least one declared representation failed execution")
    controls = ("packed", "symbols")
    shared = ("exact16", "global8", "role8")
    best_control = min(controls,key=lambda name:(results[name]["bytes"],controls.index(name)))
    best_shared = min(shared,key=lambda name:(results[name]["bytes"],shared.index(name)))
    for name in shared:
        eligible = results[name]["bytes"] <= 108158985 and 100*results[name]["bytes"] <= 99*results[best_control]["bytes"]
        results[name]["g2_benefit"] = "MEASURED" if eligible else "FAILED"
        results[name]["g2_passed"] = eligible
    selected = min((name for name in shared if results[name]["g2_passed"]),key=lambda name:(results[name]["bytes"],shared.index(name)),default=None)
    save(out/"selection.json", {"best_control":best_control, "best_shared":best_shared, "selected":selected, "profiles":results})
    print("STORAGE RESULTS",json.dumps({p:results[p]["bytes"] for p in PROFILES}),flush=True)
    scores = {"baseline":evaluate(DECODED,"baseline",out)}
    scores[best_shared] = evaluate(out/(best_shared+".gguf"),best_shared,out)
    if results[best_control]["bytes"] < results[best_shared]["bytes"]:
        scores[best_control] = evaluate(out/(best_control+".gguf"),best_control,out)
    equal = all(s["perplexity"] == scores["baseline"]["perplexity"] for s in scores.values())
    if any(sha256(p) != h for p,h in identities.items()):
        raise ValueError("pinned inputs or implementation changed")
    result = {"status":"MEASURED", "profiles":results, "best_control":best_control,
              "best_shared":best_shared, "selected_shared":selected, "baseline_bytes":BASELINE.stat().st_size,
              "g3_identical_ppl":equal, "scores":scores, "survey":json.loads((out/"survey.json").read_text())}
    save(out/"summary.json",result)
    if not equal:
        raise ValueError("identical models produced different perplexity")
    print("COMPLETE",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
