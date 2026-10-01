# Local Q2_K test: this adapter did not recover usable performance

Completed 2026-10-01: 120 scored local completions, eight unscored runtime
checks, and four supplementary CPU-only completions. The downloaded
structural-primitive-lora-v0-2 was applied at inference to the exact
Qwen3-1.7B-Base backbone. No adapter training, merge, or requantization occurred.

## Fresh questions

Twenty-four new questions were frozen before inference: six each in arithmetic,
state tracking, document boundaries and discrete reasoning. All full prompts
were absent from the saved 320 training and 40 validation examples.

| Model | Correct first answers | Clean correct answers |
|---|---:|---:|
| Q2_K, adapter off | 1/24 (4.2%) | 1/24 |
| Q2_K, adapter on | 0/24 (0%) | 0/24 |
| F16, adapter off | 16/24 (66.7%) | 14/24 |
| F16, adapter on | 16/24 (66.7%) | 0/24 |

The Q2 adapter gained zero cases and lost one. The sole accepted unadapted Q2
answer was a binary NO at the end of mostly malformed prompt echo; it is weak
evidence of reasoning. These data do not establish a statistically reliable
negative effect of the adapter, but show no rescue of this severely degraded
Q2 build. Q2 without the adapter largely repeated prompts. With the adapter,
many outputs became broken frame/gate/checksum text, wrong calculations or loops.

At F16 the adapter gained five cases and lost five. Document-boundary correctness
rose from 3/6 to 5/6, arithmetic fell from 6/6 to 4/6, and state/reasoning totals
stayed at 4/6 and 3/6. Every F16 adapter response invented further transcript or
task content: 23 explicit role continuations and one manually identified second
task. Twenty-two hit the 384-token cap. No model-label information was shown to
the substantive grading pass. This was assistant review against frozen objective
keys, not an independent human or external-model assessment.

"Correct" requires a resolved, unambiguous answer in the first response. Mere
keyword presence, a correct intermediate value overridden by a wrong final
answer, and conflicting answer alternatives fail. Some accepted correct answers
still have flawed explanations; individual evidence is retained. "Clean" is the
predeclared stopping/repetition diagnostic: no further role/task, no repeated
12-word run, and no token-cap exhaustion. Its repetition detector is heuristic.

Automatic exact Answer-field matches, a separate formatting metric, were 1/24,
0/24, 9/24 and 12/24 in the same arm order. These were not substituted for
substantive correctness.

## Original familiar probes

| Model | Correct first answers | Clean correct answers |
|---|---:|---:|
| Q2_K, adapter off | 0/6 | 0/6 |
| Q2_K, adapter on | 0/6 | 0/6 |
| F16, adapter off | 4/6 | 4/6 |
| F16, adapter on | 6/6 | 0/6 |

All six prompts are in the actual training set, with occurrence counts
10, 5, 5, 4, 4 and 12. Their F16 improvement confirms useful familiar-prompt
behavior of the loaded adapter. It does not demonstrate generalization or Q2
recovery. This trial uses a larger generation budget and stricter substantive
rubrics than the historical 180-token keyword-based Kaggle smoke test, so its
4/6 unadapted score should not be equated with that run's 2/6.

## Runtime and CPU checks

Both precision preflights passed: adapter scale zero matched a separately
started no-adapter server; off/on/off repeated the off output and showed an
adapter-induced change. Every scored response reported the requested scale and
greedy settings; prompts were reevaluated and no context truncation occurred.

The supplementary CPU check repeated math01 and old01 with the Q2 adapter off
and on: 0/4 correct. One response was text-identical to the GPU result; the other
three differed but still failed. This does not support a CUDA-only explanation
of these failures, and is not a complete cross-backend validation.

Initial input verification rejected literal equality of two tokenizer JSON
serializations. The receipt is preserved. Before any inference, the corrected
semantic checks verified identical vocabulary, canonical merges, all configured
added-token IDs, and encoding/decoding of all 390 dataset/test strings. The four
extra IDs in the adapter tokenizer are also in the official base tokenizer
configuration and both exported model GGUFs. No tokenizer or weight files were
changed to bypass that check.

## Exact tested artifacts

| Artifact | Complete file size | SHA256 |
|---|---:|---|
| F16 GGUF | 3,447,348,896 bytes | af87b6922a5d6cdc967cbe0a9ed7a36edf4a2bfa5f4f792b1875fc7dbf0f5dcf |
| Q2_K GGUF | 777,795,232 bytes | da23f5f71399bcbc46de40e6cbe766218cff4bc8122ef681e008c5731f1a4c36 |
| F32 LoRA GGUF | 69,757,728 bytes | 3c99ba50a1c13afdba0e0d8fc2b78a59b38668d4df1fba192976f99effa8b7dc |

Q2 plus adapter is 847,552,960 bytes (about 848 MB), 75.4% smaller than the F16
GGUF. These are disk sizes, not total runtime RAM/VRAM. The standard Q2_K recipe
is mixed precision: 112 Q2_K, 84 Q3_K, one Q6_K and 113 F32 tensors. Its complete
file is 3.616 bits per base-model weight; including the adapter it is 3.941.
Do not call this an exactly two-bits-per-weight complete artifact.

Base source is official Qwen/Qwen3-1.7B-Base revision
ea980cb0a6c2ae4b936e82123acc929f1cec04c1. Its original BF16 safetensors was converted
to F16, then quantized with standard llama.cpp Q2_K, without an importance matrix.
This is one Q2_K recipe and one 1.7B model, not a result for every Q2 quantizer,
larger model, adapter scale, or quantization-aware training method. New prompts
are new instances of several trained task families, not proof of independence
from unknown pretraining data. No scale or prompt sweep selected favorable results.

Runtime: clean local llama.cpp commit 50f068ffffc3e0e4c9c2e4139281c6075224f429,
RTX 5070 Ti, 28 GPU layers, 8 CPU threads, F16 KV cache, context 2048, batches 128,
greedy seed 20261001, 384 generated tokens, no penalty or external stop strings,
and the exact raw training template. Only owned loopback servers were started
and stopped; existing user services were not controlled by this experiment.

## Historical local low-quant work

The older project does contain real local low-quant tests. Its
`docs/LIVE_MEMORY_PROMPT_BENCHMARK.md` records Qwen3.5-2B-Base Q4_K_M with prompt
memory, improving clean success from 5/8 without memory to 7/8 with routed memory.
That is a different model and an external prompt-memory condition. The located
`scripts/run_live_lora_prompt_matrix.py` uses this trained structural adapter
with Qwen3-1.7B-Base but loads torch.float16 on CUDA, with no quantization config.
These records do not exhaustively rule out another historical low-quant LoRA run.

## Receipts

- [Frozen protocol](PROTOCOL.md), [fresh cases](cases.json), [familiar rubrics](familiar.json), [CPU diagnostic protocol](CPU-CHECK-PROTOCOL.md).
- [Scores, per-output grading evidence and paired gains/losses](/home/jesse/Desktop/Projects/atom-quantizer/atom-quantizer/artifacts/q2-lora-2026-10-01/results.json).
- [Q2 full raw requests/responses](/home/jesse/Desktop/Projects/atom-quantizer/atom-quantizer/artifacts/q2-lora-2026-10-01/Q2_K-outputs.jsonl) and [F16 full raw requests/responses](/home/jesse/Desktop/Projects/atom-quantizer/atom-quantizer/artifacts/q2-lora-2026-10-01/F16-outputs.jsonl).
- [Input identities, hashes and train overlap audit](/home/jesse/Desktop/Projects/atom-quantizer/atom-quantizer/artifacts/q2-lora-2026-10-01/input-audit.json), [run integrity and sizes](/home/jesse/Desktop/Projects/atom-quantizer/atom-quantizer/artifacts/q2-lora-2026-10-01/run-integrity.json), [CPU results](/home/jesse/Desktop/Projects/atom-quantizer/atom-quantizer/artifacts/q2-lora-2026-10-01/cpu-check.results.json).
- [Historical test findings and source hashes](/home/jesse/Desktop/Projects/atom-quantizer/atom-quantizer/artifacts/q2-lora-2026-10-01/historical-tests.json).

Precommit records: 490b297 (primary protocol/cases), cbd4c5f (familiar rubrics),
6c1d144 (CPU diagnostic after the primary outcome). The lesson is that familiar
probe gains at F16 do not establish recovery after strong quantization. The
actual Q2 result and continuation failures must remain part of the evidence.
