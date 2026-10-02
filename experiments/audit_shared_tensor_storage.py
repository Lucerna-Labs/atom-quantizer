"""Audit physical containers, original raw records and matched inference logs."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import zipfile
import zlib

import zstandard as zstd

from .full22.data import ROOT, sha256


def raw(data):
    if data[:4] == b"ACZ1":
        return zlib.decompress(data[12:])
    return data


def run(out):
    out = Path(out).resolve()
    summary = json.loads((out/"summary.json").read_text())
    frozen = json.loads((out/"manifest.json").read_text())["sha256"]
    if any(sha256(p) != h for p,h in frozen.items()):
        raise ValueError("trial source/input changed")
    baseline = ROOT/"artifacts/six-bit-frontier-2026-10-01/activation/model.a22"
    with zipfile.ZipFile(baseline) as archive:
        original_manifest = json.loads(archive.read("manifest.json"))
        prefix = archive.read("gguf-prefix.bin")
        originals = {entry["name"]:raw(archive.read(entry["entry"])) for entry in original_manifest["tensors"]}
    profiles = {}
    record_checks = 0
    for name, result in summary["profiles"].items():
        path = out/(name+".tsh")
        if result["bytes"] != path.stat().st_size or sha256(path) != result["artifact_sha256"]:
            raise ValueError("artifact identity differs")
        with zipfile.ZipFile(path) as archive:
            if archive.testzip() is not None:
                raise ValueError("ZIP CRC failure")
            header = json.loads(archive.read("header.json"))
            members = archive.infolist()
            physical = 22 + len(archive.comment)
            for entry in members:
                if entry.compress_type != zipfile.ZIP_STORED:
                    raise ValueError("unexpected ZIP compression")
                physical += 30 + 46 + 2*len(entry.filename.encode()) + 2*len(entry.extra) + len(entry.comment) + entry.file_size
            if physical != path.stat().st_size:
                raise ValueError("physical container byte accounting differs")
            stream_total = 0
            for stream in header["streams"].values():
                data = archive.read(stream["member"])
                if len(data) != stream["compressed_bytes"]:
                    raise ValueError("stream byte accounting differs")
                decoded = zstd.ZstdDecompressor().decompress(data, max_output_size=stream["raw_bytes"], allow_extra_data=False)
                if len(decoded) != stream["raw_bytes"]:
                    raise ValueError("stream length differs")
                stream_total += len(data)
        with zipfile.ZipFile(out/(name+".a22")) as archive:
            manifest = json.loads(archive.read("manifest.json"))
            if archive.read("gguf-prefix.bin") != prefix:
                raise ValueError("GGUF prefix differs")
            if len(manifest["tensors"]) != len(originals):
                raise ValueError("record set differs")
            for entry in manifest["tensors"]:
                if raw(archive.read(entry["entry"])) != originals[entry["name"]]:
                    raise ValueError("original raw tensor record changed")
                record_checks += 1
        model_hash = sha256(out/(name+".gguf"))
        if model_hash != "4c9d806f45ec68dda196a966421857a7ff6d21c96e1dfe2393b378c82a2552d8":
            raise ValueError("native-decoded model differs")
        profiles[name] = {"raw_records_identical":272, "physical_bytes":physical,
                          "compressed_stream_bytes":stream_total, "decoded_sha256":model_hash}
    for name, score in summary["scores"].items():
        log = out/(name+".ppl.log")
        matches = re.findall(r"Final estimate: PPL = ([0-9.]+) \+/- ([0-9.]+)", log.read_text())
        if (len(matches) != 1 or float(matches[0][0]) != score["perplexity"]
                or sha256(log) != score["log_sha256"]):
            raise ValueError("inference log/receipt differs")
        comparable = score["command"][:]
        comparable[comparable.index("-m")+1] = "MODEL"
        base = summary["scores"]["baseline"]["command"][:]
        base[base.index("-m")+1] = "MODEL"
        if comparable != base or score["perplexity"] != summary["scores"]["baseline"]["perplexity"]:
            raise ValueError("inference settings or quality differ")
    control = min(("packed","symbols"), key=lambda p:summary["profiles"][p]["bytes"])
    for name in ("exact16","global8","role8"):
        size = summary["profiles"][name]["bytes"]
        passed = size <= 108158985 and size*100 <= summary["profiles"][control]["bytes"]*99
        if passed != summary["profiles"][name]["g2_passed"]:
            raise ValueError("benefit decision differs")
    isolated = out/"isolation"
    isolated.mkdir(exist_ok=False)
    shutil.copy2(out/(control+".tsh"), isolated/"model.tsh")
    program = '''
import os,sys
blocked=os.path.realpath(sys.argv[3])
models=os.path.realpath(sys.argv[4])
def audit(event,args):
    if event=='open' and isinstance(args[0],(str,bytes)):
        p=os.path.realpath(os.fsdecode(args[0]))
        if p==blocked or p.startswith(models+os.sep) or '.acal' in p:
            raise PermissionError('original model/calibration access denied')
sys.addaudithook(audit)
from experiments.shared_tensor_storage import unpack
print(unpack(sys.argv[1],sys.argv[2]))
'''
    environment = dict(os.environ, PYTHONPATH=str(ROOT))
    with (isolated/"decode.log").open("x") as log:
        subprocess.run([sys.executable,"-c",program,"model.tsh","model.a22",str(baseline),str(ROOT/"models")],
                       cwd=isolated,env=environment,stdout=log,stderr=subprocess.STDOUT,check=True)
    with zipfile.ZipFile(isolated/"model.a22") as archive:
        manifest = json.loads(archive.read("manifest.json"))
        if any(raw(archive.read(e["entry"])) != originals[e["name"]] for e in manifest["tensors"]):
            raise ValueError("isolated reconstruction differs")
    audit = {"status":"MEASURED", "raw_record_comparisons":record_checks,
             "standalone_extra_control_records":272, "profiles":profiles,
             "matched_inference_runs":len(summary["scores"]),
             "perplexity":summary["scores"]["baseline"]["perplexity"],
             "no_original_data_access":"Fresh process, isolated working directory, original model and all calibration opens denied.",
             "selected_shared":summary["selected_shared"], "best_control":control}
    (out/"audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(json.dumps(audit,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    run(parser.parse_args().out)
