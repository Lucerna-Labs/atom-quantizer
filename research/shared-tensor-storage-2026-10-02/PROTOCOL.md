# Shared tensor structure with exact corrections

Precommitted before implementation/measurement. User approved measuring tensor
repetition and testing shared-pattern storage against the current quantizer.
Quality and complete stored size are the priorities; speed is measured as cost,
not an acceptance criterion. This is the existing conventional codec/toolkit
scope in .atom-guard.json. Native Atom component crates remain unchanged.

## Inputs and scope

Full SmolLM2-135M-Instruct model: all272 tensors, including211 matrices. Survey
the original F32 GGUF and the accepted D05 model representation. Original source
is models/SmolLM2-135M-Instruct-f32.gguf, SHA256
53f86c219b099fa84cd005f1b22572f6c4e53f8ba242fb8074f600712abe9c5b.
The quality-preserving encode target is the existing D05 A22-2 archive:
artifacts/six-bit-frontier-2026-10-01/activation/model.a22,
109251501 bytes, SHA256
27d36037a432c5cefeeb0c1f62505377f469365027e00372d30b1840c4608a83.
Its decoded F32 GGUF SHA256 is
4c9d806f45ec68dda196a966421857a7ff6d21c96e1dfe2393b378c82a2552d8.

Do not refit the baseline or change a quantized coefficient, scale, codebook,
functional correction, threshold, source, or calibration input. New storage
must recover every original uncompressed AR01 record and decoded tensor exactly.
The original model's quantization error remains; this test adds zero error.

## Survey

Measure whole-tensor identity and exact nonoverlapping blocks of32,128 and512
bytes across original parameter payloads, excluding GGUF metadata/alignment.
Report total repetitions, within-tensor repetitions and extra unique-block
savings available across tensors. These are gross upper bounds before reference
cost, not claimed file-size savings. Quantify scalar-code histograms and exact
16-code block identity in the complete D05 matrix-code stream. Do not mistake
frequent scalar values for repeated sequences or removable positions.

Prediction: exact whole/block repetition will remove less than1% of original
parameter bytes at128-byte blocks. A contrary measurement is retained evidence.
The six-bit code streams have shared statistical structure; exposing symbols
may improve entropy coding. Prototype residuals may become more concentrated,
but their reference cost can consume that gain. No winning method is assumed.

## Five complete new representations

All store the GGUF prefix, original manifest/decoder metadata, typed array
descriptors, original raw-record commitments, all scales/corrections, and every
new dictionary/index/residual byte. Use Zstandard level19, one compression
thread, consistently across new arms; include compressed-frame, header and
container overhead in actual complete file sizes. No external dictionary is
allowed at decode. Code/group tails are stored and reconstructed exactly.

Controls:
1. **packed:** pool original packed arrays by semantic array name and dtype,
   then compress; preserves original packed six-bit code arrays.
2. **symbols:** same layout, but unpack matrix codes to byte-valued symbols
   before compression. This isolates ordinary statistical/entropy-coding gain.

Shared candidates, all required to run:
3. **exact16:** deduplicate exact16-symbol vectors globally, store the complete
   unique dictionary and per-block uint32 references, then entropy-code both.
4. **global8:** one shared64-prototype dictionary of8-code integer vectors;
   store per-block byte indices plus exact signed residuals encoded by zigzag.
5. **role8:** the same mechanism with one shared dictionary for each tensor role
   (layer number removed from its name), reused across layers. This tests whether
   preserving role-specific statistics offsets extra dictionaries.

For global8/role8: deterministic512 evenly spaced fit blocks per matrix maximum,
seed221002,64 initial examples,12 Lloyd iterations, Euclidean assignment to
rounded uint8 centroids, tie to lowest index. Float32 fitting with at most8 CPU
threads; no data-dependent changes to dictionary width/count/iterations. Empty
clusters retain their previous centroid. For fewer64 distinct fit vectors,
use the available count. Full encoding uses the stored integer prototypes and
exact integer corrections, so fitting approximation cannot alter decoded data.

The prototype dictionary predicts recurring code patterns. Residuals preserve
every difference. This is a real self-contained encoding, not a score-only
screen or a semantic assumption that similar tensors can be substituted.

## Gates and bounded evaluation

G0 identity/correctness: every candidate must reconstruct all272 raw records,
produce a valid A22-2 archive and export a GGUF with the exact accepted D05 hash.
Perform decode in a fresh process without reading original weights or calibration;
retain a file-access trace. Corruption, missing streams, invalid references,
unsupported metadata and existing output destinations must fail closed.
Prediction: all valid round trips pass; deliberately malformed cases fail.

G1 accounting: actual file length equals the sum of all member payloads and
container overhead; dictionaries/indices/residuals are included. Report every
candidate and both controls, even if larger. Prediction: every accounting check
passes; no byte estimate substitutes for serialization.

G2 storage benefit: a shared candidate qualifies only if it is at least1% smaller
than both the original109251501-byte archive (<=108158985 bytes) and the better
of the packed/symbol controls. Select the smallest qualifying shared candidate,
ties in fixed order exact16/global8/role8. If none qualifies, retain that failed
benefit outcome and report any control-only improvement separately. Do not
relabel a compressor/layout improvement as evidence for prototype reuse.

G3 real inference: rerun the baseline and the smallest valid shared candidate
(even if its G2 size gate failed), using the pinned CPU llama-perplexity binary,
4 threads, context/batch/ubatch512,64 chunks, no GPU, on the existing D05
new-final.txt corpus. The corpus is already used; these are identity/runtime
replays, not a fresh holdout. Exact decoded bytes imply unchanged weights;
require equal measured perplexity to the printed precision under matched runtime.
If a control is smaller than all shared candidates, additionally decode and run
that best control. At most three new inference runs; no model-quality selection.

Five full encode/decode cases, one complete survey, two or three inference runs,
plus bounded small codec integrity tests. No additional sweeps or threshold
changes after outcomes. Preserve failures. A passing storage experiment does
not establish compressed-kernel RAM/speed benefits or broader-model generality.

Deliver an executable experimental pack/unpack command, complete artifacts and
receipts, a result report and current-project memory. Keep existing app defaults,
installed binary, original archives and previous experiment records unchanged.
