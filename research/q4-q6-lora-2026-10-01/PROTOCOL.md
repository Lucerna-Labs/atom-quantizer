# Q4_K_M and Q6_K structural LoRA comparison

User-requested extension on 2026-10-01 of the completed Q2/F16 experiment.
Run Q4_K_M and Q6_K on the same exact Qwen3-1.7B-Base weights, each with the
downloaded structural-primitive-lora-v0-2 at scale 0 and 1. Apply the unchanged
F32 adapter at runtime. Use standard llama.cpp quantization from the previously
verified F16 GGUF, without an importance matrix or tensor overrides.

Reuse the exact 24 fresh prompts, six familiar probes, answer keys, substantive
rubrics, clean-output checks and generation/server settings precommitted in
research/q2-lora-2026-10-01/PROTOCOL.md, cases.json and familiar.json. Those files
and the original raw outputs stay unchanged. Do not change prompts or scales
after inspecting Q4/Q6 results. Keep fresh and familiar scores separate.

Prediction before inference: the unadapted Q4/Q6 models should retain more
capability than the failed Q2 build. Adapter benefit at either precision is
unestablished; the F16 results suggest possible task tradeoffs and continuation
problems. No positive effect or numeric score is assumed.

Four new arms, 30 questions each, 120 scored completions in total. Alternate
off/on order by case exactly as before. At each precision repeat the original
unscored no-adapter and off/on/off integrity checks. Require the scale-zero
output to match the separate no-adapter server, repeated off to match, and the
adapter to change text or probabilities. Save failures and all full responses.

Use the same unmodified local runtime commit
50f068ffffc3e0e4c9c2e4139281c6075224f429 and inference helpers. Check file hashes,
tensor types, requested adapter scales and generation settings. Preserve existing
user services; start and stop only owned loopback test servers. Assess outputs
against the frozen keys with quantization and adapter labels hidden. Report
per-case gains/losses, correct first answers, clean correct answers and complete
file sizes alongside the already completed Q2/F16 references.

This conventional model evaluation makes no Atom synthetic-emergence claim.
It does not train, merge, deploy, publish, push or alter the existing adapter.
