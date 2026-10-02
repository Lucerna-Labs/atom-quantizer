"""Complete nonoverlapping block survey; counts are gross deduplication bounds."""
import argparse
import collections
import json
from pathlib import Path
import time

import gguf
import numpy as np

from .full22.data import sha256
from .shared_tensor_storage import blocks, code_count, digest, load_a22
from .full22.records import unpack_codes


def entropy(counts):
    counts = np.asarray(counts, np.float64)
    probabilities = counts[counts > 0] / counts.sum()
    return float(-np.sum(probabilities * np.log2(probabilities)))


def survey(source, baseline, output):
    source, baseline, output = Path(source), Path(baseline), Path(output)
    if output.exists():
        raise ValueError("survey output exists")
    started = time.monotonic()
    reader = gguf.GGUFReader(source)
    if any(t.tensor_type != gguf.GGMLQuantizationType.F32 for t in reader.tensors):
        raise ValueError("survey requires F32 source")
    identities = collections.defaultdict(list)
    parameter_bytes = 0
    for tensor in reader.tensors:
        payload = np.ascontiguousarray(tensor.data).tobytes()
        identities[(len(payload), digest(payload))].append(tensor.name)
        parameter_bytes += len(payload)
    duplicate_tensor_bytes = sum(size * (len(names) - 1) for (size, _), names in identities.items())
    result = {"source":str(source), "source_sha256":sha256(source), "baseline_sha256":sha256(baseline),
              "tensor_count":len(reader.tensors), "parameter_bytes":parameter_bytes,
              "whole_tensor_duplicate_bytes":duplicate_tensor_bytes,
              "whole_tensor_duplicate_groups":[{"bytes":size, "sha256":h, "names":names}
                 for (size, h), names in identities.items() if len(names) > 1], "blocks":[]}
    for width in (32, 128, 512):
        unique_parts = []
        count = 0
        tails = 0
        for tensor in reader.tensors:
            raw = np.ascontiguousarray(tensor.data).view(np.uint8).reshape(-1)
            n = len(raw) // width
            count += n
            tails += len(raw) % width
            if n:
                unique_parts.append(np.unique(raw[:n * width].view(f"V{width}")))
        local_unique = sum(len(part) for part in unique_parts)
        global_unique = len(np.unique(np.concatenate(unique_parts)))
        row = {"block_bytes":width, "blocks":count, "local_unique_sum":local_unique,
               "global_unique":global_unique, "tail_bytes_excluded":tails,
               "within_tensor_repeated_bytes":(count-local_unique)*width,
               "extra_cross_tensor_unique_bytes":(local_unique-global_unique)*width,
               "gross_repeated_bytes":(count-global_unique)*width,
               "gross_fraction_of_parameter_bytes":(count-global_unique)*width/parameter_bytes}
        result["blocks"].append(row)
        output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(row), flush=True)
    manifest, _, records = load_a22(baseline)
    histogram = np.zeros(256, np.int64)
    parts = []
    per_tensor_unique = 0
    padding = 0
    matrices = 0
    for entry, record in zip(manifest["tensors"], records):
        if record.meta["kind"] != "scalar":
            continue
        matrices += 1
        values = unpack_codes(record.arrays["codes"], record.meta["bits"], code_count(record)).astype(np.uint8)
        padding += len(values) - int(np.prod(record.meta["shape"]))
        histogram += np.bincount(values, minlength=256)
        vectors = blocks(values, 16).view("V16").reshape(-1)
        unique = np.unique(vectors)
        per_tensor_unique += len(unique)
        parts.append(unique)
    global_unique = len(np.unique(np.concatenate(parts)))
    total_codes = int(histogram.sum())
    result["codes"] = {"matrices":matrices, "symbols":total_codes, "padding_symbols":padding,
                       "used_symbols":int(np.count_nonzero(histogram)), "histogram":histogram.tolist(),
                       "symbol_entropy_bits":entropy(histogram), "block_width":16,
                       "blocks":total_codes//16, "per_tensor_unique_sum":per_tensor_unique,
                       "global_unique":global_unique, "exact_repeated_blocks":total_codes//16-global_unique,
                       "cross_tensor_unique_repeats":per_tensor_unique-global_unique}
    result["seconds"] = time.monotonic() - started
    result["bound_warning"] = "Gross repeated bytes omit all references/metadata; use full serialized trial artifacts for actual savings."
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["codes"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    survey(a.source, a.baseline, a.out)
