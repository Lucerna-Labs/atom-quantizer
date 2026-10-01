# Supplementary generation-length check

The primary Q4/Q6 generation runs have finished and blind review is underway.
The two unadapted math04 outputs stop mid-calculation at the fixed 384-token
budget. Keep their primary scores unchanged. To distinguish unfinished output
from inability to solve this question, repeat math04 on Q4_K_M and Q6_K at both
adapter scales 0 and 1, with n_predict increased to 1024 and all other settings
unchanged. Four supplementary requests, no other cases selected or rewritten.

Prediction: the unadapted models may finish their otherwise correct calculation
with 11 km/h. Adapter output may continue to repeat or invent tasks. Report
these supplemental outputs separately; do not replace the original scores or
present the diagnostic as another independent task sample. Grade with the same
frozen key and first-answer criteria. This change is made before running the
longer completions and does not change any model, quantization or adapter scale.
