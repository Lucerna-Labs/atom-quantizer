# CPU diagnostic after the primary trial

The primary trial is complete and its 120 blind grades are frozen. Q2_K scored
1/24 without the adapter and 0/24 with it on fresh cases, and 0/6 in both familiar
arms. F16 scored 16/24 in both fresh arms and 4/6 versus 6/6 on familiar probes.

Before interpreting such severe Q2 failure, check whether it depends on the CUDA
backend. Run the same Q2_K GGUF and F32 adapter on CPU only, scale 0 and 1, for
math01 (first fresh question) and old01 (first familiar question). Reuse the full
384-token settings and exact frozen prompt strings; disable GPU devices and
GPU layers. Do not change quantization, scale, prompts, or grading keys. Compare
CPU substantive correctness and first-answer behavior to the saved GPU runs.

This diagnostic is supplementary, not a replacement score or a new benchmark.
Prediction: CPU may differ in token-level rounding, but will not recover correct
answers on these four failed GPU cases. If CPU succeeds, record a backend concern
and investigate before claiming Q2 compression is the cause. Preserve all prior
outcomes regardless. No claim that four CPU requests validate every GPU kernel.
