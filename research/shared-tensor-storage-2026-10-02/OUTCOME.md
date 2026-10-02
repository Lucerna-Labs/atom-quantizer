# Shared tensor storage: 5.58% lossless gain from symbol coding

Completed the precommitted full-model trial `a0efbd9`. All five new encodings
restored the accepted D05 model exactly. The smallest was the `symbols`
entropy-coding control: **103,157,717 bytes**, versus 109,251,501 bytes for the
current A22 archive. That saves 6,093,784 bytes, or **5.5778%**, with zero additional
model error. The shared-block/prototype candidates failed their benefit gate
against the stronger control. Their failures remain part of the result.

## Measured exact repetition

The survey covered all 272 tensors of the original SmolLM2-135M F32 source,
538,060,032 parameter bytes, excluding metadata and alignment. Whole-tensor
duplicates accounted for zero bytes. Blocks below are nonoverlapping and aligned
to the start of each tensor; the result is limited to these sizes/alignments.

| Block size | Complete blocks | Repeated bytes within tensors | Extra repeated unique-block bytes across tensors | Gross repeated share of parameter bytes |
|---|---:|---:|---:|---:|
| 32 bytes | 16,814,376 | 29,504 | 0 | 0.00548% |
| 128 bytes | 4,203,594 | 20,224 | 0 | 0.00376% |
| 512 bytes | 1,050,868 | 3,072 | 0 | 0.00057% |

The 512-byte scan excluded 15,616 trailing bytes; the other scans had no tails.
These gross counts omit reference-table cost. They are not actual file savings.
The prediction of less than 1% exact repetition at128-byte blocks was borne out.
This result does not bound shifted/unaligned matches, other block lengths or
all possible approximate representations.

The accepted D05 model contains 134,479,872 six-bit matrix codes with no padding
codes. All 64 values occur, with first-order symbol entropy 5.67145 bits per code.
There were 522 repeated 16-code blocks among 8,404,992 blocks, all within tensors;
no additional exact cross-tensor blocks were found. Frequent individual values
therefore coexist with very few repeated vectors at the tested width.

## Actual complete file sizes

All rows include the GGUF prefix, manifest, decoder state, scales, correction
factors, dictionaries, references, residuals, compressed frames and ZIP/header
overhead. All new profiles use the same Zstandard level 19 settings. Model fitting and
quantization were unchanged.

| Representation | Complete bytes | Change from current A22 |
|---|---:|---:|
| Current D05 A22 | 109,251,501 | reference |
| Pooled packed arrays (`packed`) | 107,509,147 | 1.5948% smaller |
| Pooled symbols (`symbols`) | **103,157,717** | **5.5778% smaller** |
| Global exact16 dictionary | 113,559,528 | 3.9432% larger |
| Global64x8 prototypes + exact residuals | 107,942,672 | 1.1980% smaller |
| Role-shared64x8 prototypes + exact residuals | 107,893,246 | 1.2432% smaller |

The shared candidates had to beat both the original A22 and the best control
by at least 1%. None qualified. Role sharing was the smallest shared candidate,
but it was 4.5906% larger than `symbols`. It is not promoted as an improvement
over the control. The packed control also beats both prototype candidates.

The accounting explains the result. The global prototype arm used 88,104,673
compressed residual bytes, below the direct symbol stream's95,694,266 bytes.
However, it also needed 12,345,514 bytes of references, plus 389 dictionary bytes
and extra metadata. The reference cost exceeded the residual saving. Exact
deduplication required 77,819,047 dictionary bytes plus 28,273,659 reference bytes,
despite the very small number of repeated blocks.

The useful measured gain comes from exposing the uneven distribution of scalar
codes to entropy coding and pooling typed state. The packed control captures
the combined effect of pooling, transport layout and changing entropy coder;
its improvement is not attributed to Zstandard alone. The further 4,351,430-byte
saving of `symbols` over `packed` isolates the symbol representation change.

Arithmetic detail: prototype distances use F32. Centroid sums/means use F64
before rounding to stored integer vectors. For this six-bit fit set, every sum
is exactly representable in F32 and the nearest non-tie mean is farther from a
half-integer than F32 roundoff. The stored integer prototypes therefore equal
those obtained with F32 means. The bound is recorded in RUNTIME.json; this
clarifies the protocol's shorthand "Float32 fitting" without changing any arm.

## Quality and decoder proof

Every profile restored all 272 original uncompressed AR01 tensor records exactly,
including every quantized code, level, scale and functional correction. The main
native quantizer exported each restored A22 to the same complete GGUF hash:

`4c9d806f45ec68dda196a966421857a7ff6d21c96e1dfe2393b378c82a2552d8`

| Actual matched inference replay | Perplexity | Standard error |
|---|---:|---:|
| Current D05 baseline | 17.4507 | 0.40478 |
| Best shared candidate: role8 | 17.4507 | 0.40478 |
| Best control: symbols | 17.4507 | 0.40478 |

All three were new CPU executions: the pinned llama-perplexity runtime, four
threads, context/batch/microbatch 512, 64 chunks, no GPU, same D05 corpus SHA
`d757b51672161dc9f32eef6a01a54a84839893869842153ade19fb13ab4ed6e3`.
This is replay on already-used text. No fresh holdout, model-quality reselection
or additional accuracy gain is claimed. "Lossless" here means no extra error
relative to D05's quantized output; it does not remove D05's original error
relative to the unquantized model.

## Integrity and executable result

G0 exact reconstruction and G1 byte accounting passed for all five profiles.
G2 shared-structure benefit FAILED for all three shared candidates. G3 matched
inference passed. The physical audit checked 1,360 original raw-record byte
comparisons, five complete native-decoded models, every ZIP member CRC, physical
container overhead, all stream lengths, fixed benefit decisions and three actual
inference logs. An additional isolated restore checked 272 records with original
weights and all calibration-file opens denied. Source-access traces are retained
for all five primary decoders.

Five small test cases passed, including round trips through every profile and
the native exporter on 2/3/4/6/8-bit matrices, rank-two corrections, padded rows,
signed zero and raw float extremes. Invalid references, malformed residuals and
metadata, missing/corrupted streams, existing files and dangling destinations
were exercised. Tests are integrity evidence; the actual size/quality claims
come from the complete real-model runs.

An operational experimental command is available in
`experiments/shared_tensor_storage.py`. It packs a self-contained TSH1 artifact
and reconstructs A22 for the existing native application. The measured winning
control is `artifacts/shared-tensor-storage-2026-10-02/symbols.tsh`.
See [usage instructions](../../docs/SHARED_TENSOR_STORAGE.md).

The project virtual environment gained only zstandard 0.25.0. Existing quantizer
defaults, installed binary, native Atom component crates, source weights,
calibration data and previous results were preserved. No native TSH1 kernel,
resident-memory reduction, runtime-speed gain or wider-model generality is
claimed. This completes this bounded storage experiment, not the broader
full22 research programme.

## Receipts

- [Protocol](PROTOCOL.md), [compact results](SUMMARY.json), [audit](AUDIT.json), [artifact/source hashes](MANIFEST.json).
- Full original receipts, source snapshot, record restorations, models, codec
  traces and inference logs: `artifacts/shared-tensor-storage-2026-10-02/`.
- Sources: `experiments/shared_tensor_storage.py`, `shared_tensor_survey.py`,
  `shared_tensor_trial.py`, `audit_shared_tensor_storage.py`, and
  `tests/test_shared_tensor_storage.py`.

Lesson: on this model, exact repeated blocks are a negligible storage source.
Prototype residuals shrink, but their reference cost erases the gain. Symbol
statistics provide a smaller, verified saving without altering model behavior.
