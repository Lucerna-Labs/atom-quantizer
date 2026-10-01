"""Four supplementary CPU-only requests; preserve the primary trial."""
import json
import socket
import subprocess
import time
from pathlib import Path
from run_evaluation import HERE, OUT, completion, request, now, save


def main():
    saved = json.loads((OUT / "Q2_K-adapter-loaded.process.json").read_text())
    command = list(saved["command"])
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port = sock.getsockname()[1]
    command[command.index("--port")+1] = str(port)
    command[command.index("--gpu-layers")+1] = "0"
    command += ["--device","none"]
    url = f"http://127.0.0.1:{port}"
    cases = json.loads((HERE / "cases.json").read_text())[:1] + json.loads((HERE / "familiar.json").read_text())[:1]
    with (OUT / "cpu-check.server.log").open("x") as log:
        process = subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
        record={"started_at":now(),"pid":process.pid,"command":command}
        save(OUT/"cpu-check.process.json",record)
        try:
            deadline=time.monotonic()+120
            while True:
                if process.poll() is not None:
                    raise RuntimeError(f"CPU server exited: {process.returncode}")
                try:
                    if request(url,"/health",timeout=2).get("status")=="ok":
                        break
                except OSError:
                    pass
                if time.monotonic()>deadline:
                    raise TimeoutError("CPU startup")
                time.sleep(0.5)
            save(OUT/"cpu-check.adapters.json",request(url,"/lora-adapters"))
            with (OUT/"cpu-check.outputs.jsonl").open("x") as stream:
                for case in cases:
                    for scale in (0,1):
                        row={"case":case,"scale":scale,**completion(url,case["prompt"],scale)}
                        stream.write(json.dumps(row)+"\n")
                        stream.flush()
                        print(now(),case["id"],scale,"finished",flush=True)
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)
            record.update(stopped_at=now(),exit_code=process.returncode)
            save(OUT/"cpu-check.process.json",record)


if __name__=="__main__":
    main()
