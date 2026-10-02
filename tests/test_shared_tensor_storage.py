"""Cross-format checks for exact records, real native export and bad inputs."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

import numpy as np

from experiments import shared_tensor_storage as shared
from experiments.full22 import codec
from experiments.full22.data import ROOT
from experiments.full22.records import Record, raw_record

sys.path.insert(0, str(ROOT / "tests"))
from test_native_a22 import fixture


class SharedStorageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        rng = np.random.default_rng(208)
        records = []
        for bits in (2, 3, 4, 6, 8):
            w = rng.normal(size=(5, 35)).astype(np.float32)
            x = rng.normal(size=(8, 35)).astype(np.float32)
            records.append((f"blk.{bits}.weight", codec.encode(w, x, {"bits":bits, "rank":2, "rank_geometry":"activation"})))
        records.append(("blk.9.weight", records[-1][1]))
        raw = np.array([0, 0x80000000, 1, 0x80000001, 0x7f7fffff], np.uint32).view(np.float32)
        records.append(("raw.weight", raw_record(raw)))
        records.append(("constant", Record({"kind":"constant", "shape":[2, 7]}, {"value":np.array([-0.0],np.float32)})))
        self.source = self.root / "source.a22"
        self.expected = fixture(self.source, records)

    def test_every_profile_matches_independent_native_export(self):
        for profile in shared.PROFILES:
            with self.subTest(profile=profile):
                packed = self.root / (profile + ".tsh")
                restored = self.root / (profile + ".a22")
                report = shared.pack(self.source, packed, profile)
                self.assertEqual(report["record_count"], 8)
                self.assertEqual(report["bytes"], report["header_bytes"] + sum(x["compressed_bytes"] for x in report["streams"].values()) + report["container_overhead"])
                shared.unpack(packed, restored)
                target = self.root / (profile + ".gguf")
                done = subprocess.run([str(ROOT/"target/release/atom-quantizer"), "decode", str(restored), "--out", str(target)], capture_output=True, text=True)
                self.assertEqual(done.returncode, 0, done.stderr)
                self.assertEqual(target.read_bytes(), self.expected)

    def test_invalid_dictionary_reference_and_residual_fail(self):
        packed = self.root / "valid.tsh"
        shared.pack(self.source, packed, "global8")
        header, streams = shared.read_transport(packed)
        bad = copy.deepcopy(header)
        spec = bad["records"][0]["arrays"]["codes"]
        index = spec["indices"]
        data = bytearray(streams[index["stream"]])
        data[index["offset"]] = 255
        corrupt = dict(streams, **{index["stream"]:bytes(data)})
        with self.assertRaisesRegex(ValueError, "references"):
            shared.restore_records(bad, corrupt)
        bad = copy.deepcopy(header)
        bad["records"][0]["arrays"]["codes"]["residual"]["shape"] = [1]
        with self.assertRaises(ValueError):
            shared.restore_records(bad, streams)

    def test_missing_corrupted_and_unknown_stream_metadata_fail_without_output(self):
        packed = self.root / "valid.tsh"
        shared.pack(self.source, packed, "symbols")
        with zipfile.ZipFile(packed) as z:
            members = {name:z.read(name) for name in z.namelist()}
        stream = next(name for name in members if name.endswith(".zst"))
        for kind in ("missing", "corrupt", "unsupported"):
            changed = dict(members)
            if kind == "missing":
                del changed[stream]
            elif kind == "corrupt":
                value = changed[stream]
                changed[stream] = value[:-1] + bytes([value[-1] ^ 1])
            else:
                header = json.loads(changed["header.json"])
                header["format"] = "TSH999"
                changed["header.json"] = json.dumps(header).encode()
            source = self.root / (kind + ".tsh")
            with zipfile.ZipFile(source, "x") as z:
                for name, data in changed.items():
                    z.writestr(name, data)
            target = self.root / (kind + ".a22")
            with self.assertRaises(ValueError):
                shared.unpack(source, target)
            self.assertFalse(target.exists())

    def test_existing_files_and_dangling_outputs_are_preserved(self):
        existing = self.root / "existing"
        existing.write_bytes(b"keep")
        dangling = self.root / "dangling"
        dangling.symlink_to(self.root / "absent")
        packed = self.root / "valid.tsh"
        shared.pack(self.source, packed, "packed")
        for target in (existing, dangling):
            with self.assertRaisesRegex(ValueError, "exists"):
                shared.pack(self.source, target, "symbols")
            with self.assertRaisesRegex(ValueError, "exists"):
                shared.unpack(packed, target)
        self.assertEqual(existing.read_bytes(), b"keep")
        self.assertTrue(dangling.is_symlink())
        self.assertFalse((self.root / "absent").exists())

    def test_unsupported_record_metadata_and_array_extents_fail(self):
        packed = self.root / "valid.tsh"
        shared.pack(self.source, packed, "role8")
        header, streams = shared.read_transport(packed)
        bad = copy.deepcopy(header)
        bad["records"][0]["meta"]["kind"] = "unknown"
        with self.assertRaisesRegex(ValueError, "unsupported"):
            shared.restore_records(bad, streams)
        bad = copy.deepcopy(header)
        bad["records"][0]["arrays"]["scales"]["data"]["offset"] = 2**63
        with self.assertRaisesRegex(ValueError, "extent"):
            shared.restore_records(bad, streams)


if __name__ == "__main__":
    unittest.main()
