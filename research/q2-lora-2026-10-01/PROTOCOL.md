# Local Q2_K structural LoRA evaluation

Frozen before model inference on 2026-10-01. This is a conventional model
evaluation, not an Atom synthetic-emergence experiment or a new quantizer.

## Question and prediction

Does the downloaded structural-primitive-lora-v0-2 improve correct answers from
its exact Qwen3-1.7B-Base backbone after standard Q2_K quantization? Prediction:
the adapter may improve task organization, but success on the six familiar
training probes may overstate fresh-task recovery, and continuation problems
may remain. No numerical performance claim is assumed.

## Identities and controls

- Official base: Qwen/Qwen3-1.7B-Base, revision
  ea980cb0a6c2ae4b936e82123acc929f1cec04c1; original safetensors SHA256
  6df85b39330e5a425ee36253d0f894e4387e4f0a15b9c53cb467d668e6b3a841.
- Downloaded adapter safetensors SHA256
  a910b386ceab3498d93cd03b889ff01f98f9e54f04e048453efc6453842bcc55;
  rank 16, alpha 32, all seven attention/MLP projection types.
- Unmodified local llama.cpp commit
  50f068ffffc3e0e4c9c2e4139281c6075224f429, CUDA build, RTX 5070 Ti.
- Convert original BF16 weights to F16 GGUF, then standard Q2_K with no
  importance matrix or custom tensor overrides. Record actual tensor mixture.
- Convert adapter to F32 GGUF to preserve the original F32 adapter precision.
  Apply it at inference to the Q2 model; do not merge and requantize.
- Four arms: Q2_K/off, Q2_K/on, F16/off, F16/on. Adapter scale is exactly 0 or 1.
  F16 is the higher-precision reference; it is not the original BF16 arithmetic.
- Same raw completion template used during training:
  `### User\n{prompt}\n\n### Assistant\n`.
- Greedy decoding (temperature 0), seed 20261001, max 384 generated tokens,
  context 2048, batch/ubatch 128, one slot, 8 CPU threads, flash attention on,
  28 GPU layers, F16 KV cache, prompt cache disabled, no external stop strings,
  EOS honored, no repetition penalty. No retrieval, memories, tools, grammar,
  few-shot demonstrations, or additional instruction prompt.
- Run one owned local server at a time on an unused loopback port. Leave existing
  user services alone. Alternate off/on order by case; no tuning after scores.
  If a resource/backend failure requires changing these settings, document it
  and use the same corrected settings for every arm, retaining failed receipts.

## Cases and grading, fixed before inference

`cases.json` contains 24 new questions, six each in arithmetic, state tracking,
document boundaries, and discrete reasoning. Exact full prompts must be absent
from both the adapter's saved training and validation sets. These are fresh
instances of several trained task families, not proof of unrelated-task or
pretraining-corpus independence. Their objective answers are fixed in that file.
Check numerical answers independently before inference. All four arms see
identical prompts. The six original Kaggle probes form a separate familiar set;
never pool them into the 24-question score.

Primary task correctness: an explicit, unambiguous correct answer to the actual
question within the first assistant response, consistent with the frozen key.
Do not award correctness for merely mentioning the answer in intermediate work,
listing incompatible alternatives, or giving it only in an invented later task.
Reasoning prose and minor formatting differences are allowed. For fresh cases,
also report automatic exact `Answer:`-field matches separately so format
adherence is not confused with substantive correctness. Save a blinded review
with per-output evidence for substantive grading; do not show arm labels to the
review pass. Ambiguous answers fail. No external model judge.

First assistant response ends at the first generated Markdown role heading
(`### User`, `Assistant`, `Student`, `Teacher`, `Response`, `Human`, or `System`)
or explicit special role token. Save full untrimmed output too. Track separately:
generated role continuation, token-budget exhaustion, and verbatim repetition
(an identical normalized run of at least 12 words repeated in the first answer).
A clean correct answer must be correct, have no detected role continuation or
repetition, and end before the generation token cap. Manual review flags any
additional unmistakable invented second task; store the evidence.

Familiar probes use frozen substantive rubrics derived from the original task,
not the old keyword-count pass rule. Report their accuracy and stopping behavior
separately. No scale sweep, prompt changes, or best-of sampling in this trial.

## Integrity and interpretation

Before scored inference, verify base/adapter tokenizer vocabulary and added IDs,
GGUF tensor counts/types, nonzero adapter payload, successful runtime adapter
loading, and a fixed unscored mechanical probe with scale 0/1/0. It must show
repeatable off behavior and an adapter-induced log-probability or text change.
Compare the same probe to a server started without any adapter to verify the
scale-zero baseline. Record failures rather than scoring a broken setup.

Freeze SHA256 hashes of this protocol and case file before running. Capture
commands, runtime/build version, model/adapter hashes and file sizes, raw HTTP
responses, prompts, run order, stop reasons, and grading. Finite small-suite
success is not proof of broad capability restoration. Report paired wins and
losses and the F16 comparison; if Q2 is not worse than F16 here, do not describe
the measured lift as established recovery of quantization damage.
