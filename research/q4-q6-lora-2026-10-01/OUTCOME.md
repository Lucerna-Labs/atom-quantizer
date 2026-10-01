# Q4 and Q6 local LoRA results

Completed 2026-10-01. On the fixed 24-question fresh set, applying the downloaded
structural-primitive-lora-v0-2 reduced correctness at both tested precisions:
Q4_K_M from 15/24 to 8/24, and Q6_K from 19/24 to 13/24.

## Matched primary comparison

All rows use Qwen3-1.7B-Base, the same questions and raw training template,
greedy decoding, 384 generated tokens, and identical runtime settings.
Q2 and F16 are the preserved earlier reference runs; Q4 and Q6 are new runs.

| Precision | Fresh correct, off | Fresh correct, on | Fresh clean-correct, off | Fresh clean-correct, on |
|---|---:|---:|---:|---:|
| Q2_K | 1/24 | 0/24 | 1/24 | 0/24 |
| Q4_K_M | 15/24 (62.5%) | 8/24 (33.3%) | 12/24 | 0/24 |
| Q6_K | 19/24 (79.2%) | 13/24 (54.2%) | 17/24 | 0/24 |
| F16 | 16/24 | 16/24 | 14/24 | 0/24 |

The Q4 adapter fixed two previously failed questions and broke nine previously
correct ones. Q6 fixed three and broke nine within the 384-token budget. One of
those Q6 gains was answering sooner on a question that the unadapted model
subsequently solved with a larger output allowance; see the diagnostic below.

| Fresh task family | Q4 off | Q4 on | Q6 off | Q6 on |
|---|---:|---:|---:|---:|
| Arithmetic | 4/6 | 2/6 | 5/6 | 3/6 |
| State tracking | 4/6 | 2/6 | 6/6 | 2/6 |
| Document boundaries | 3/6 | 3/6 | 4/6 | 5/6 |
| Discrete reasoning | 4/6 | 1/6 | 4/6 | 3/6 |

Examples of substantive failures include losing the key's location after a
different empty container moved, dropping the second queue removal, and turning
bead removal into a transfer between colors. On the tank problem, unadapted Q4
and Q6 both calculated 130 liters; the adapter gave 160 at Q4 and conflicting
140/105 results at Q6. These failures preceded later generated transcript text.

Repetition and further task generation remained common. Of 60 new adapter
responses, 59 failed the predefined clean-output checks; the one clean response
was incorrect. Correct adapter answers at both precisions therefore had zero
clean-correct successes. The check combines generated roles/tasks, repeated
12-word spans and hitting the token limit. The repetition component is a
heuristic that can also flag repeated explanatory phrasing.

## Familiar training probes

| Precision | Correct, off | Correct, on | Clean-correct, off | Clean-correct, on |
|---|---:|---:|---:|---:|
| Q4_K_M | 5/6 | 6/6 | 5/6 | 0/6 |
| Q6_K | 5/6 | 6/6 | 4/6 | 0/6 |

All six original probes occur in this adapter's saved training set. These
familiar gains coexist with lower fresh-task accuracy. Fresh and familiar
scores remain separate. The original 24 fresh instances were checked absent
from saved training and validation; they still share several trained task
families. No prompt, adapter scale or grading threshold was tuned in this run.

## Supplementary output-length check

Both unadapted math04 responses were cut off mid-calculation at 384 tokens.
Before rerunning, a separate protocol fixed a four-request check of that same
question at 1024 tokens, with all other settings unchanged.

| Precision / adapter | Longer result | Generated tokens |
|---|---|---:|
| Q4 off | Correct, 11 km/h | 494, EOS |
| Q4 on | Still wrong, 18.5 km/h; further generated task | 1016, EOS |
| Q6 off | Correct, 11 km/h | 437, EOS |
| Q6 on | Same correct 11 km/h, then repeated unrelated summary tasks | 1024, limit |

Each longer output exactly preserves the corresponding primary output as its
prefix. Only the token allowance changed. This identifies a generation-budget
effect in one baseline failure per precision. The primary table remains the
original fixed-budget measurement; no failed result was replaced or hidden.

## Integrity and artifacts

There were 120 new scored completions, eight unscored no-adapter/off-on/off
checks, and four supplementary length-check completions. Both precisions passed
the controls: scale zero matched a separately started no-adapter server,
repeated off matched, and adapter-on changed the output. Every primary response
reported the requested scale and greedy settings; prompt reevaluation and zero
context truncations were checked. All six owned test servers were stopped.

The exact previously verified F16 model, original case/rubric files, F32 adapter
and runtime binaries were rehashed before inference. Standard Q4_K_M and Q6_K
quantization was run directly from F16 with no importance matrix or tensor
overrides. The adapter was applied at runtime, without merging or requantizing.
The runtime and helper code match the earlier Q2/F16 trial.

| Artifact | Complete model bytes | Bytes including unchanged F32 adapter |
|---|---:|---:|
| Q4_K_M | 1,107,408,544 | 1,177,166,272 (1.18 GB) |
| Q6_K | 1,417,754,272 | 1,487,512,000 (1.49 GB) |

The adapter adds 69,757,728 bytes. Complete model-plus-adapter disk footprints
are 65.9% and 56.9% smaller than the 3,447,348,896-byte F16 reference, respectively.
These figures describe disk artifacts, not total runtime memory.

- Q4_K_M SHA256: `95a5620e98f6be1a62e4863a555a01a71f51e7e7787ef6111d4cdd9890b0994a`.
- Q6_K SHA256: `64d9f8242995f3d1e1ac6f3eaa740bbd2adbb4047c58d100906781ef0b54856d`.
- F32 adapter SHA256: `3c99ba50a1c13afdba0e0d8fc2b78a59b38668d4df1fba192976f99effa8b7dc`.
- Runtime commit: `50f068ffffc3e0e4c9c2e4139281c6075224f429`.
- Q4 tensor mix: 168 Q4_K, 29 Q6_K and 113 F32 tensors.
- Q6 tensor mix: 197 Q6_K and 113 F32 tensors.

Substantive review used the frozen keys and rubrics with arm labels withheld.
Eight exactly identical case/first-response texts reused their frozen prior
grades; the other 112 received new review. All grades were saved before opening
the new arm mapping. This was review by the same assistant, not an independent
human assessment. Per-output evidence is available, including contradictory
answers rejected despite containing a correct number. Automatic exact
Answer-field matches are a separate formatting metric (Q4 off 7/24, on 6/24;
Q6 off 9/24, on 11/24) and were not used in place of substantive correctness.

This is a small fixed task set at one adapter scale. The Q6 baseline's higher
score than F16 is a result on these cases, not a general precision ranking.
The measured adapter effect on the fresh set is negative at both Q4 and Q6.

## Receipts

- [Primary protocol](PROTOCOL.md), precommit `c31ba68`.
- [Length-check protocol](LENGTH-CHECK-PROTOCOL.md), precommit `9419e4d`.
- [Scores, paired changes and per-output evidence](results.json).
- [Input checks and model hashes](input-audit.json), [runtime checks and sizes](run-integrity.json).
- [Q4 full raw requests/responses](/home/jesse/Desktop/Projects/atom-quantizer/atom-quantizer/artifacts/q4-q6-lora-2026-10-01/Q4_K_M-outputs.jsonl).
- [Q6 full raw requests/responses](/home/jesse/Desktop/Projects/atom-quantizer/atom-quantizer/artifacts/q4-q6-lora-2026-10-01/Q6_K-outputs.jsonl).
- [Longer-output raw requests/responses](/home/jesse/Desktop/Projects/atom-quantizer/atom-quantizer/artifacts/q4-q6-lora-2026-10-01/length-check/outputs.jsonl).
- [Earlier Q2/F16 report](/home/jesse/Desktop/Projects/atom-quantizer/atom-quantizer/research/q2-lora-2026-10-01/OUTCOME.md).
