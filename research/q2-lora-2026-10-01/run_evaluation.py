"""Run paired, local raw completions. Never changes an existing user service."""
import argparse
import contextlib
import hashlib
import json
import socket
import subprocess
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
OUT = ROOT / "artifacts/q2-lora-2026-10-01"
RUNTIME = Path("/home/jesse/Desktop/Projects/llama.cpp")
MODELS = ROOT / "models/qwen3-1.7b-base-q2-lora-eval"
LORA = MODELS / "structural-primitive-lora-v0-2-F32.gguf"
SETTINGS = dict(n_predict=384, temperature=0, seed=20261001, top_k=0, top_p=1.0,
                min_p=0.0, typical_p=1.0, repeat_penalty=1.0, repeat_last_n=0,
                frequency_penalty=0.0, presence_penalty=0.0, dry_multiplier=0.0,
                samplers=["temperature"], cache_prompt=False, ignore_eos=False,
                stream=False, stop=[], id_slot=0)
PROBE = "Calculate 17 plus 26. Explain in one sentence."


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def request(url, route, data=None, timeout=300):
    body = None if data is None else json.dumps(data).encode()
    req = urllib.request.Request(url + route, body, {"Content-Type":"application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


@contextlib.contextmanager
def server(precision, adapter):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    mode = "adapter-loaded" if adapter else "no-adapter"
    name = precision + "-" + mode
    logfile = OUT / (name + ".server.log")
    command = [str(RUNTIME / "build/bin/llama-server"), "--model",str(MODELS / f"Qwen3-1.7B-Base-{precision}.gguf"),
               "--host","127.0.0.1","--port",str(port),"--ctx-size","2048",
               "--parallel","1","--gpu-layers","28","--fit","off",
               "--batch-size","128","--ubatch-size","128","--threads","8",
               "--threads-batch","8","--flash-attn","on","--cache-type-k","f16",
               "--cache-type-v","f16","--no-cache-prompt","--cache-ram","0",
               "--no-context-shift"]
    if adapter:
        command += ["--lora",str(LORA),"--lora-init-without-apply"]
    url = f"http://127.0.0.1:{port}"
    with logfile.open("x") as log:
        process = subprocess.Popen(command, cwd=RUNTIME, stdout=log, stderr=subprocess.STDOUT)
        record = {"started_at":now(),"pid":process.pid,"command":command,"log":str(logfile)}
        save(OUT / (name + ".process.json"),record)
        try:
            deadline = time.monotonic() + 120
            while True:
                if process.poll() is not None:
                    raise RuntimeError(f"{name} exited during startup: {process.returncode}; {logfile}")
                try:
                    if request(url,"/health",timeout=2).get("status") == "ok":
                        break
                except (OSError, urllib.error.URLError):
                    pass
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"{name} startup timeout")
                time.sleep(0.5)
            record["health"] = request(url,"/health")
            record["adapters"] = request(url,"/lora-adapters")
            save(OUT / (name + ".process.json"),record)
            if adapter:
                assert len(record["adapters"]) == 1, record["adapters"]
                assert record["adapters"][0]["id"] == 0
            else:
                assert record["adapters"] == []
            yield url
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)
            record.update(stopped_at=now(),exit_code=process.returncode)
            save(OUT / (name + ".process.json"),record)


def completion(url, prompt, scale=None, probe=False):
    payload = dict(SETTINGS, prompt=f"### User\n{prompt}\n\n### Assistant\n")
    if scale is not None:
        payload["lora"] = [{"id":0,"scale":float(scale)}]
    if probe:
        payload.update(n_predict=64,n_probs=10,post_sampling_probs=False)
    started = time.monotonic()
    response = request(url,"/completion",payload)
    if "error" in response or "content" not in response:
        raise RuntimeError(response)
    return {"request":payload,"response":response,"seconds":time.monotonic()-started,"at":now()}


def probability_difference(a, b):
    ap = a["response"].get("completion_probabilities", [])
    bp = b["response"].get("completion_probabilities", [])
    assert ap and bp, "Missing runtime probability evidence"
    return ap != bp


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--precisions", nargs="+", choices=["Q2_K","F16"], default=["Q2_K","F16"])
    args = parser.parse_args()
    audit = json.loads((OUT / "input-audit.json").read_text())
    for file in ("PROTOCOL.md","cases.json","familiar.json"):
        path = HERE / file
        assert sha(path) == audit["files"][str(path.relative_to(ROOT))]["sha256"], file
    cases = json.loads((HERE / "cases.json").read_text()) + json.loads((HERE / "familiar.json").read_text())
    save(OUT / "execution.json", {"started_at":now(),"settings":SETTINGS,"unscored_probe":PROBE,
                                 "script_sha256":sha(Path(__file__)),"precisions":args.precisions})
    for precision in args.precisions:
        print(f"{now()} {precision}: checking baseline with no adapter",flush=True)
        with server(precision,False) as url:
            plain = completion(url,PROBE,probe=True)
            save(OUT / (precision + "-preflight-no-adapter.json"),plain)
        print(f"{now()} {precision}: checking loaded adapter off/on/off",flush=True)
        with server(precision,True) as url:
            probes = [completion(url,PROBE,scale,probe=True) for scale in (0,1,0)]
            save(OUT / (precision + "-preflight-off-on-off.json"),probes)
            checks = {
                "off_matches_no_adapter":probes[0]["response"]["content"] == plain["response"]["content"],
                "off_repeat_identical_text":probes[0]["response"]["content"] == probes[2]["response"]["content"],
                "adapter_changes_text_or_probabilities":probes[0]["response"]["content"] != probes[1]["response"]["content"] or probability_difference(probes[0],probes[1]),
            }
            save(OUT / (precision + "-preflight-checks.json"),checks)
            assert all(checks.values()), checks
            print(f"{now()} {precision}: preflight passed; starting {len(cases)*2} scored completions",flush=True)
            with (OUT / (precision + "-outputs.jsonl")).open("x") as output:
                count = 0
                for index,case in enumerate(cases):
                    for scale in ((0,1) if index % 2 == 0 else (1,0)):
                        result = completion(url,case["prompt"],scale)
                        row = {"case":case,"precision":precision,"scale":scale,"order":count,**result}
                        output.write(json.dumps(row,ensure_ascii=False) + "\n")
                        output.flush()
                        count += 1
                        print(f"{now()} {precision} {count:02}/{len(cases)*2} {case['id']} scale={scale} tokens={result['response'].get('tokens_predicted')} stop={result['response'].get('stop_type')}",flush=True)
        print(f"{now()} {precision}: complete, owned server stopped",flush=True)
    print(f"{now()} ALL COMPLETE",flush=True)


if __name__ == "__main__":
    main()
