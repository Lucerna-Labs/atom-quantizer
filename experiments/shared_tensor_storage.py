"""TSH1: experimental, lossless shared storage of committed A22 tensor records.

Run with ``python -m experiments.shared_tensor_storage pack|unpack ...``.
The transport stores all prediction state and exact integer residuals. It never
refits weights and does not change the existing quantizer or native decoder.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import tempfile
import time
import zipfile
import zlib

import numpy as np
from threadpoolctl import threadpool_limits
import zstandard as zstd

from .full22.archive import validate_manifest
from .full22.data import sha256
from .full22.records import ALLOWED, Record, pack_codes, unpack_codes

PROFILES = ("packed", "symbols", "exact16", "global8", "role8")
MAX_HEADER = 64 * 1024**2
MAX_TOTAL = 8 * 1024**3


def digest(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def zip_write(archive, name, data):
    info = zipfile.ZipInfo(name, (2026, 10, 2, 0, 0, 0))
    info.compress_type = zipfile.ZIP_STORED
    info.external_attr = 0o600 << 16
    archive.writestr(info, data)


def publish_zip(destination, callback):
    destination = Path(destination)
    if os.path.lexists(destination):
        raise ValueError("destination exists")
    fd, temporary = tempfile.mkstemp(prefix="." + destination.name + ".", suffix=".tmp", dir=destination.parent)
    os.close(fd)
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_STORED) as archive:
            callback(archive)
        with open(temporary, "rb") as stream:
            os.fsync(stream.fileno())
        os.link(temporary, destination)
    finally:
        os.unlink(temporary)


def load_a22(path):
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("duplicate archive member")
        if archive.getinfo("manifest.json").file_size > MAX_HEADER:
            raise ValueError("oversized manifest")
        if archive.getinfo("gguf-prefix.bin").file_size > 256 * 1024**2:
            raise ValueError("oversized prefix")
        manifest = json.loads(archive.read("manifest.json"))
        prefix = archive.read("gguf-prefix.bin")
        validate_manifest(prefix, manifest)
        if manifest["format"] != "A22-2" or manifest["source_bytes"] > MAX_TOTAL:
            raise ValueError("requires a bounded committed A22-2 model")
        expected = {"manifest.json", "gguf-prefix.bin"} | {r["entry"] for r in manifest["tensors"]}
        if set(names) != expected:
            raise ValueError("archive member set differs")
        records = []
        for entry in manifest["tensors"]:
            info = archive.getinfo(entry["entry"])
            if info.file_size != entry["bytes"] or info.file_size > 2**31:
                raise ValueError("record size differs")
            data = archive.read(entry["entry"])
            if digest(data) != entry["sha256"]:
                raise ValueError("record checksum differs")
            record = Record.loads(data)
            if (record.meta.get("kind") not in ("scalar", "raw_f32", "raw_bf16", "constant")
                    or record.meta.get("shape") != entry["shape"]):
                raise ValueError("unsupported or mismatched record")
            raw = record.dumps()
            original_raw = zlib.decompress(data[12:]) if data[:4] == b"ACZ1" else data
            if raw != original_raw:
                raise ValueError("noncanonical source record")
            record.transport_entropy = data[:4] == b"ACZ1"
            records.append(record)
    return manifest, prefix, records


def code_count(record):
    m = record.meta
    if m.get("bits") not in (2, 3, 4, 6, 8) or len(m["shape"]) != 2:
        raise ValueError("unsupported scalar code layout")
    return m["shape"][0] * m["padded_cols"]


def blocks(values, width):
    values = np.asarray(values, dtype=np.uint8).reshape(-1)
    tail = (-len(values)) % width
    return np.pad(values, (0, tail)).reshape(-1, width) if tail else values.reshape(-1, width)


def role(name):
    return re.sub(r"^blk\.\d+\.", "", name)


def assign(vectors, book):
    book = book.astype(np.float32)
    norm = np.sum(book * book, axis=1)
    result = np.empty(len(vectors), np.uint8)
    for start in range(0, len(vectors), 32768):
        x = vectors[start:start + 32768].astype(np.float32)
        distance = np.sum(x * x, axis=1)[:, None] + norm[None] - np.float32(2) * (x @ book.T)
        result[start:start + len(x)] = np.argmin(distance, axis=1)
    return result


def fit_book(samples):
    unique = np.unique(samples, axis=0)
    rng = np.random.default_rng(221002)
    count = min(64, len(unique))
    if not count:
        raise ValueError("empty prototype sample")
    book = unique[rng.choice(len(unique), count, replace=False)].copy()
    for _ in range(12):
        codes = assign(samples, book)
        counts = np.bincount(codes, minlength=count)
        for column in range(samples.shape[1]):
            sums = np.bincount(codes, weights=samples[:, column], minlength=count)
            means = np.divide(sums, counts, out=book[:, column].astype(np.float64), where=counts != 0)
            book[:, column] = np.rint(means).clip(0, 255).astype(np.uint8)
    return book


def prepare_books(profile, manifest, records):
    codes = {}
    samples = {}
    for entry, record in zip(manifest["tensors"], records):
        if record.meta["kind"] != "scalar":
            continue
        values = unpack_codes(record.arrays["codes"], record.meta["bits"], code_count(record)).astype(np.uint8)
        codes[entry["name"]] = values
        if profile in ("global8", "role8"):
            key = "global" if profile == "global8" else role(entry["name"])
            vectors = blocks(values, 8)
            index = np.linspace(0, len(vectors) - 1, min(512, len(vectors)), dtype=np.int64)
            samples.setdefault(key, []).append(vectors[index])
    books = {key: fit_book(np.concatenate(rows)) for key, rows in sorted(samples.items())}
    exact_indices = {}
    if profile == "exact16":
        names = list(codes)
        parts = [blocks(codes[name], 16) for name in names]
        all_blocks = np.concatenate(parts)
        unique, inverse = np.unique(all_blocks.view("V16").reshape(-1), return_inverse=True)
        if len(unique) > np.iinfo(np.uint32).max:
            raise ValueError("exact dictionary exceeds uint32 references")
        books["exact"] = unique.view(np.uint8).reshape(-1, 16)
        offset = 0
        for name, part in zip(names, parts):
            exact_indices[name] = inverse[offset:offset + len(part)].astype("<u4")
            offset += len(part)
    return codes, books, exact_indices


class Streams:
    def __init__(self):
        self.buffers = {}

    def add(self, key, array):
        array = np.ascontiguousarray(array)
        if array.dtype.str not in ALLOWED:
            raise ValueError("unsupported stored dtype")
        key += ":" + array.dtype.str
        buffer = self.buffers.setdefault(key, bytearray())
        description = {"stream": key, "offset": len(buffer), "bytes": array.nbytes,
                       "dtype": array.dtype.str, "shape": list(array.shape)}
        buffer.extend(array.tobytes())
        return description


def pack(source, destination, profile):
    if profile not in PROFILES:
        raise ValueError("unknown storage profile")
    if os.path.lexists(destination):
        raise ValueError("destination exists")
    started = time.monotonic()
    identity = sha256(source)
    manifest, prefix, records = load_a22(source)
    with threadpool_limits(8):
        codes, books, exact = prepare_books(profile, manifest, records) if profile != "packed" else ({}, {}, {})
        streams = Streams()
        header = {"format": "TSH1", "profile": profile, "source_archive_sha256": identity,
                  "manifest": manifest, "records": [], "books": {}, "streams": {}}
        header["prefix"] = streams.add("prefix", np.frombuffer(prefix, np.uint8))
        for key, book in books.items():
            header["books"][key] = streams.add("dictionary/" + key, book)
        for entry, record in zip(manifest["tensors"], records):
            item = {"meta": record.meta, "raw_sha256": digest(record.dumps()),
                    "entropy": record.transport_entropy, "arrays": {}}
            for name, array in sorted(record.arrays.items()):
                if name != "codes" or entry["name"] not in codes:
                    item["arrays"][name] = {"mode": "raw", "data": streams.add(name, array)}
                    continue
                values = codes[entry["name"]]
                spec = {"mode": profile, "count": len(values), "bits": record.meta["bits"]}
                if profile == "symbols":
                    spec["values"] = streams.add("symbols", values)
                elif profile == "exact16":
                    spec.update(book="exact", indices=streams.add("indices", exact[entry["name"]]))
                else:
                    key = "global" if profile == "global8" else role(entry["name"])
                    vectors = blocks(values, 8)
                    index = assign(vectors, books[key])
                    residual = vectors.astype(np.int16) - books[key][index].astype(np.int16)
                    residual_dtype = np.uint8 if max(2**record.meta["bits"] - 1, int(books[key].max())) <= 127 else np.uint16
                    zigzag = np.where(residual >= 0, 2 * residual, -2 * residual - 1).astype(residual_dtype)
                    spec.update(book=key, indices=streams.add("indices/" + key, index),
                                residual=streams.add("residual/" + key, zigzag))
                item["arrays"][name] = spec
            header["records"].append(item)
    compressed = {}
    compressor = zstd.ZstdCompressor(level=19, threads=0, write_checksum=True)
    for i, (key, buffer) in enumerate(sorted(streams.buffers.items())):
        member = f"streams/{i:04}.zst"
        data = compressor.compress(buffer)
        compressed[member] = data
        header["streams"][key] = {"member": member, "raw_bytes": len(buffer), "compressed_bytes": len(data),
                                  "sha256": digest(buffer), "compressed_sha256": digest(data)}
    body = json_bytes(header)
    if len(body) > MAX_HEADER:
        raise ValueError("oversized transport header")
    if sha256(source) != identity:
        raise ValueError("source archive changed")
    def writer(archive):
        zip_write(archive, "header.json", body)
        for member, data in compressed.items():
            zip_write(archive, member, data)
    publish_zip(destination, writer)
    members = len(body) + sum(map(len, compressed.values()))
    result = {"profile": profile, "bytes": Path(destination).stat().st_size, "sha256": sha256(destination),
              "source_archive_sha256": identity, "record_count": len(records), "header_bytes": len(body),
              "streams": header["streams"], "book_shapes": {k: list(v.shape) for k, v in books.items()},
              "container_overhead": Path(destination).stat().st_size - members, "seconds": time.monotonic() - started}
    return result


def read_transport(path):
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or archive.getinfo("header.json").file_size > MAX_HEADER:
            raise ValueError("invalid transport directory")
        header = json.loads(archive.read("header.json"))
        if header.get("format") != "TSH1" or header.get("profile") not in PROFILES:
            raise ValueError("unsupported transport")
        declared = header.get("streams")
        if not isinstance(declared, dict) or len(declared) > 10000:
            raise ValueError("invalid stream table")
        expected = {"header.json"} | {v["member"] for v in declared.values()}
        if len(expected) != len(declared) + 1 or set(names) != expected:
            raise ValueError("transport member set differs")
        total = 0
        streams = {}
        for key, description in declared.items():
            n = description.get("raw_bytes")
            if type(n) is not int or n < 0 or n > MAX_TOTAL:
                raise ValueError("invalid uncompressed stream size")
            total += n
            if total > MAX_TOTAL:
                raise ValueError("transport exceeds byte limit")
            info = archive.getinfo(description["member"])
            if info.file_size != description["compressed_bytes"] or info.file_size > MAX_TOTAL:
                raise ValueError("compressed stream size differs")
            data = archive.read(description["member"])
            if digest(data) != description["compressed_sha256"]:
                raise ValueError("compressed stream checksum differs")
            if zstd.frame_content_size(data) != n:
                raise ValueError("Zstandard frame size differs")
            raw = zstd.ZstdDecompressor().decompress(data, max_output_size=n, allow_extra_data=False)
            if len(raw) != n or digest(raw) != description["sha256"]:
                raise ValueError("decoded stream checksum differs")
            streams[key] = raw
    return header, streams


def array_from(description, streams):
    dtype = description.get("dtype")
    shape = description.get("shape")
    offset, size = description.get("offset"), description.get("bytes")
    if (dtype not in ALLOWED or not isinstance(shape, list) or len(shape) > 8
            or any(type(x) is not int or x < 0 for x in shape)
            or type(offset) is not int or type(size) is not int or offset < 0 or size < 0):
        raise ValueError("invalid array descriptor")
    count = 1
    for dimension in shape:
        count *= dimension
    data = streams[description["stream"]]
    if count * np.dtype(dtype).itemsize != size or offset + size > len(data):
        raise ValueError("array extent differs")
    return np.frombuffer(data, dtype=dtype, count=count, offset=offset).reshape(shape)


def restore_records(header, streams):
    manifest = copy.deepcopy(header["manifest"])
    prefix = array_from(header["prefix"], streams).tobytes()
    validate_manifest(prefix, manifest)
    items = header.get("records")
    if not isinstance(items, list) or len(items) != len(manifest["tensors"]):
        raise ValueError("record count differs")
    books = {k: array_from(v, streams) for k, v in header["books"].items()}
    records = []
    for entry, item in zip(manifest["tensors"], items):
        if item.get("meta", {}).get("kind") not in ("scalar", "raw_f32", "raw_bf16", "constant"):
            raise ValueError("unsupported restored record kind")
        if type(item.get("entropy")) is not bool:
            raise ValueError("invalid record entropy flag")
        arrays = {}
        for name, spec in item["arrays"].items():
            mode = spec.get("mode")
            if mode == "raw":
                arrays[name] = array_from(spec["data"], streams)
                continue
            if name != "codes" or mode not in ("symbols", "exact16", "global8", "role8"):
                raise ValueError("unknown array transform")
            count, bits = spec.get("count"), spec.get("bits")
            if type(count) is not int or count <= 0 or bits not in (2, 3, 4, 6, 8):
                raise ValueError("invalid code description")
            if count != code_count(Record(item["meta"])) or bits != item["meta"]["bits"]:
                raise ValueError("code layout differs from record")
            if mode == "symbols":
                values = array_from(spec["values"], streams)
                if values.dtype != np.uint8 or values.ndim != 1 or len(values) != count:
                    raise ValueError("invalid symbol stream")
            else:
                book = books[spec["book"]]
                index = array_from(spec["indices"], streams)
                width = 16 if mode == "exact16" else 8
                expected_dtype = np.dtype("<u4") if mode == "exact16" else np.dtype("u1")
                if (book.dtype != np.uint8 or book.ndim != 2 or book.shape[1] != width or not len(book)
                        or index.dtype != expected_dtype or index.ndim != 1
                        or len(index) != (count + width - 1) // width or np.any(index >= len(book))):
                    raise ValueError("invalid shared dictionary references")
                values = book[index].astype(np.int16)
                if mode != "exact16":
                    encoded = array_from(spec["residual"], streams)
                    if encoded.dtype not in (np.dtype("u1"), np.dtype("<u2")) or encoded.shape != values.shape:
                        raise ValueError("residual extent differs")
                    if np.any(encoded > 510):
                        raise ValueError("residual exceeds supported symbol range")
                    signed = encoded.astype(np.int16)
                    delta = np.where(signed % 2 == 0, signed // 2, -(signed // 2) - 1)
                    values += delta
                values = values.reshape(-1)[:count]
            if np.any(values < 0) or np.any(values >= 2**bits):
                raise ValueError("restored codes outside alphabet")
            arrays[name] = pack_codes(values, bits)
        record = Record(item["meta"], arrays)
        if record.meta.get("shape") != entry["shape"] or digest(record.dumps()) != item["raw_sha256"]:
            raise ValueError("restored record differs")
        record.transport_entropy = item["entropy"]
        records.append(record)
    return manifest, prefix, records


def unpack(source, destination):
    if os.path.lexists(destination):
        raise ValueError("destination exists")
    started = time.monotonic()
    header, streams = read_transport(source)
    manifest, prefix, records = restore_records(header, streams)
    def writer(archive):
        for entry, record in zip(manifest["tensors"], records):
            data = record.dumps(entropy=record.transport_entropy)
            entry.update(bytes=len(data), sha256=digest(data))
            zip_write(archive, entry["entry"], data)
        zip_write(archive, "gguf-prefix.bin", prefix)
        zip_write(archive, "manifest.json", json_bytes(manifest))
    publish_zip(destination, writer)
    return {"profile": header["profile"], "restored_records": len(records), "bytes": Path(destination).stat().st_size,
            "sha256": sha256(destination), "seconds": time.monotonic() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("pack", "unpack"):
        arg = sub.add_parser(command)
        arg.add_argument("source", type=Path)
        arg.add_argument("--out", type=Path, required=True)
        if command == "pack":
            arg.add_argument("--profile", choices=PROFILES, required=True)
    args = parser.parse_args()
    result = pack(args.source, args.out, args.profile) if args.command == "pack" else unpack(args.source, args.out)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
