# Experimental lossless storage after quantization

The TSH1 storage stage preserves the existing A22-2 quantized model exactly.
It can pack and restore supported scalar/raw/constant records, including scales
and functional correction factors. The native application consumes the restored
A22 archive normally. Existing encoder defaults and the installed binary are
unchanged.

On the complete SmolLM2-135M D05 model, the `symbols` profile reduced the archive
from 109,251,501 to 103,157,717 bytes (5.58%). All 272 raw records and the complete
decoded GGUF were unchanged. Matched CPU perplexity remained 17.4507. Exact block
dictionaries and shared vector prototypes were tested but did not beat this
entropy-coding control. See the [full experiment](../research/shared-tensor-storage-2026-10-02/OUTCOME.md).

## Use in this checkout

Run from the repository root. The project virtual environment already includes
NumPy, GGUF and threadpoolctl. This experiment additionally uses
`zstandard==0.25.0`:

```bash
uv pip install --python .venv/bin/python zstandard==0.25.0
```

Choose new output paths; existing files and dangling symlinks are preserved.

```bash
.venv/bin/python -m experiments.shared_tensor_storage pack \
  artifacts/six-bit-frontier-2026-10-01/activation/model.a22 \
  --profile symbols --out artifacts/my-model.tsh

.venv/bin/python -m experiments.shared_tensor_storage unpack \
  artifacts/my-model.tsh --out artifacts/my-model.a22

target/release/atom-quantizer verify artifacts/my-model.a22

target/release/atom-quantizer decode \
  artifacts/my-model.a22 --out artifacts/my-model.gguf
```

The measured smaller artifact is already available at
`artifacts/shared-tensor-storage-2026-10-02/symbols.tsh`; its restored archive
and decoded model are `symbols.a22` and `symbols.gguf` in that directory.

## Profiles and limits

- `packed`: pooled original packed arrays, compressed with Zstandard19.
- `symbols`: unpack scalar codes to symbols before the same compression.
- `exact16`: a global dictionary of exact 16-code blocks plus references.
- `global8`: one shared 64-vector dictionary, block references and exact residuals.
- `role8`: separate shared dictionaries for each tensor role, reused across layers.

All dictionaries and decoder state are inside the artifact. The decoder verifies
stream hashes and original raw-record commitments; native A22 export then checks
decoded-weight commitments. The trial retained file-access traces for all five
decoders and additionally restored `symbols` in a fresh process with original
model and calibration access explicitly denied.

This is an experimental Python storage command, not a native TSH1 inference
kernel. Unpacking reconstructs A22 before the existing runtime loads it. The
measured benefit is disk size; no new resident-memory or inference-speed benefit
is claimed. Original quantization error remains exactly the same. The trial
validated one full model and the codec's small integrity cases; it does not
establish the same savings on other models or precisions. Current defensive
limits cap transport streams at 8 GiB total.

## Reproduce the experiment

```bash
.venv/bin/python -m unittest discover -s tests \
  -p test_shared_tensor_storage.py -v

.venv/bin/python -m experiments.shared_tensor_trial \
  --out artifacts/my-new-shared-storage-trial

.venv/bin/python -m experiments.audit_shared_tensor_storage \
  --out artifacts/my-new-shared-storage-trial
```

The trial requires the pinned D05 model, its existing corpus and the preserved
CPU llama-perplexity runtime. It checks identities and uses new destinations.
The corpus replay establishes unchanged behavior of identical weights; it is
already-used evaluation data, not a newly claimed holdout.
