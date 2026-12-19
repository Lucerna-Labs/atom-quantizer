#!/usr/bin/env python3
"""ATQ-08 Chaos-Fix & Full-Model Thermostate V2 Benchmark Runner (Qwen2.5-0.5B-Instruct).

Executes all 24 precommitted models (1 Original BF16 + 19 2-bit arms + 4 4-bit arms):
- Invokes pure-Rust `target/release/atom-quantizer quantize-thermostate` (ZERO_CUDA_LDD=0)
- Blindly decodes each verified `.atq7` archive to BF16 `model.safetensors`
- Evaluates full 584-chunk (298,424-token) held-out WikiText-2 test PPL on RTX 5070 Ti
- Evaluates exact full-151,936-vocab Logit KL divergence and Top-1 agreement vs Original BF16
- Captures 6 fixed greedy chat generations for headline arms
"""

import csv
import json
import math
import os
import subprocess
import sys
import time
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = "/media/jesse/Disk1/Projects/atom-quantizer"
BIN = os.path.join(REPO, "target/release/atom-quantizer")
MODEL_DIR = "/media/jesse/Disk1/Models/Qwen2.5-0.5B-Instruct"
MODEL_ST = os.path.join(MODEL_DIR, "model.safetensors")
TEST_PATH = "/media/jesse/Disk1/Datasets/wikitext-2-raw/wiki.test.raw"
FLUX_BIN = os.path.join(REPO, "artifacts/atq07-thermostate-2026-12-19/calib_flux.bin")
ART_DIR = os.path.join(REPO, "artifacts/atq08-thermostate-2026-12-19")
OUT_DIR = os.path.join(REPO, "research/atq08-chaos-fix-and-thermostate-v2-2026-12-19")

SEQ_LEN = 512
BATCH_SIZE = 4
KL_CHUNKS = 16  # 16 evenly spaced held-out test chunks = 8,176 exact 151,936-vocab predictions

PROMPTS = [
    ("arithmetic", "What is 17 multiplied by 24? Show the step-by-step calculation and final answer."),
    ("science", "Explain in two clear sentences why ice floats on liquid water."),
    ("coding", "Write a short Python function that returns True if a string is a palindrome."),
    ("logic", "If all bloons are zargs and some zargs are trefs, does it follow that some bloons are trefs? Answer Yes or No and explain briefly."),
    ("factual", "Name the capital of Japan, the capital of Brazil, and the capital of Australia."),
    ("summary", "Summarize the water cycle in three concise bullet points."),
]

# Precommitted 23 quantized arms (19 x 2-bit + 4 x 4-bit)
ARMS = [
    # 2-bit matched budget (exact 2.5000 bpw, 168 transformer matrices = 111,820,800 B payload)
    ("Calib_GPTQ_Classic_2bit", "gptq-classic", 2, False, True, True),
    ("FullThermoV2_DataFree_2bit", "thermo-datafree", 2, False, False, False),
    ("FullThermoV2_OrderA_NoChaos_2bit", "thermo-order-a", 2, False, True, True),
    ("FullThermoV2_OrderB_NoChaos_2bit", "thermo-order-b", 2, False, True, False),
    ("FullThermoV2_OrderC_NoChaos_2bit", "thermo-order-c", 2, False, True, False),
    ("Rule5V2_SingleLogistic_Mid_2bit", "rule5-logistic", 2, False, True, True),
    ("Rule5V2_SingleChirikov_Mid_2bit", "rule5-chirikov", 2, False, True, True),
    ("Rule5V2_DualChaos_Early_2bit", "rule5-dual-early", 2, False, True, False),
    ("Rule5V2_DualChaos_Mid_2bit", "rule5-dual-mid", 2, False, True, True),
    ("Rule5V2_DualChaos_Late_2bit", "rule5-dual-late", 2, False, True, False),
    ("Rule4V2_ClassicalReplace_2bit", "rule4-classical", 2, False, True, False),
    ("Rule4V2_NoBase_2bit", "rule4-nobase", 2, False, True, False),
    ("Rule4V2_BaseOnly_2bit", "rule4-baseonly", 2, False, True, False),
    ("AblateV2_NoMechanics_2bit", "ablate-no-mechanics", 2, False, True, False),
    ("AblateV2_NoThermo_2bit", "ablate-no-thermo", 2, False, True, False),
    ("AblateV2_NoInfo_2bit", "ablate-no-info", 2, False, True, False),
    ("AblateV2_NoChemistry_2bit", "ablate-no-chemistry", 2, False, True, False),
    ("AblateV2_NoCognition_2bit", "ablate-no-cognition", 2, False, True, False),
    ("AblateV2_NoAnneal_T0_2bit", "ablate-no-anneal", 2, False, True, False),
    # 4-bit verification (exact 4.5000 bpw)
    ("Calib_GPTQ_Classic_4bit", "gptq-classic", 4, False, True, False),
    ("FullThermoV2_OrderA_NoChaos_4bit", "thermo-order-a", 4, False, True, True),
    ("Rule5V2_DualChaos_Mid_4bit", "rule5-dual-mid", 4, False, True, True),
    ("FullThermoV2_OrderA_DualChaos_4bit_All169", "rule5-dual-mid", 4, True, True, True),
]

KEEP_ARCHIVES = {
    "FullThermoV2_OrderA_NoChaos_2bit",
    "Rule5V2_SingleLogistic_Mid_2bit",
    "Rule5V2_SingleChirikov_Mid_2bit",
    "Rule5V2_DualChaos_Mid_2bit",
    "FullThermoV2_OrderA_NoChaos_4bit",
    "Rule5V2_DualChaos_Mid_4bit",
    "FullThermoV2_OrderA_DualChaos_4bit_All169",
}


def eval_model_ppl_and_kl(model, chunks, kl_indices, ref_logprobs_cpu, ref_top1_cpu, device):
    t0 = time.time()
    n_chunks = len(chunks)
    nll_sum = 0.0
    n_tok = 0

    with torch.no_grad():
        for start in range(0, n_chunks, BATCH_SIZE):
            batch = torch.stack(chunks[start : start + BATCH_SIZE], dim=0).to(device)
            logits = model(batch).logits[:, :-1, :].float()
            targets = batch[:, 1:]
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                reduction="sum",
            )
            nll_sum += loss.item()
            n_tok += targets.numel()

    ppl = math.exp(nll_sum / n_tok)

    kl_sum = 0.0
    top1_hits = 0
    kl_toks = 0
    if ref_logprobs_cpu is not None:
        with torch.no_grad():
            for idx_pos, ch_idx in enumerate(kl_indices):
                inp = chunks[ch_idx].unsqueeze(0).to(device)
                logits = model(inp).logits[0, :-1, :].float()
                log_q = F.log_softmax(logits, dim=-1)
                top1_q = logits.argmax(dim=-1).cpu()
                top1_hits += (top1_q == ref_top1_cpu[idx_pos]).sum().item()

                log_p = ref_logprobs_cpu[idx_pos].to(device, dtype=torch.float32)
                p = log_p.exp()
                kl_val = (p * (log_p - log_q)).sum(dim=-1).clamp(min=0.0).mean().item()
                kl_sum += kl_val * (SEQ_LEN - 1)
                kl_toks += SEQ_LEN - 1
        mean_kl = kl_sum / kl_toks
        top1_acc = 100.0 * top1_hits / kl_toks
    else:
        mean_kl = 0.0
        top1_acc = 100.0

    return {
        "ppl": ppl,
        "kl_vs_bf16": mean_kl,
        "top1_agree_pct": top1_acc,
        "eval_sec": round(time.time() - t0, 2),
        "n_test_tokens": n_tok,
    }


def run_generations(model, tok, device):
    outs = {}
    with torch.no_grad():
        for tag, prompt in PROMPTS:
            msgs = [{"role": "user", "content": prompt}]
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            enc = tok(text, return_tensors="pt").to(device)
            gen = model.generate(
                **enc,
                max_new_tokens=64,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
            )
            reply = tok.decode(gen[0][enc.input_ids.shape[1] :], skip_special_tokens=True).strip()
            outs[tag] = reply
    return outs


def save_outputs(results, all_gens):
    with open(os.path.join(OUT_DIR, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(OUT_DIR, "generations.json"), "w", encoding="utf-8") as f:
        json.dump(all_gens, f, indent=2)
    if results:
        keys = [
            "arm", "bits", "quant_embed", "true_bpw", "quant_payload_bytes",
            "archive_bytes", "quant_sec", "eval_sec", "ppl", "kl_vs_bf16",
            "top1_agree_pct", "n_test_tokens", "max_energy_err", "max_chem_err",
            "max_trace_err", "max_herm_err", "max_kraus_err", "max_simplex_err",
            "max_momentum_err", "max_chaos_mean_err", "peak_hot_chaos_rms",
            "final_chaos_rms", "final_mean_temp", "final_mean_crystal",
            "final_mean_coherence", "mean_gauge_alpha", "mean_anneal_t0",
            "mean_schur_cond", "archive_sha256",
        ]
        with open(os.path.join(OUT_DIR, "results.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            for r in results:
                w.writerow(r)


def main():
    os.makedirs(ART_DIR, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda:0")

    print("Loading tokenizer and full WikiText-2 test split...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    with open(TEST_PATH, "r", encoding="utf-8") as f:
        test_text = f.read()
    test_ids = tok(test_text, return_tensors="pt").input_ids[0]
    n_chunks = len(test_ids) // SEQ_LEN
    chunks = [test_ids[i * SEQ_LEN : (i + 1) * SEQ_LEN] for i in range(n_chunks)]
    kl_stride = max(1, n_chunks // KL_CHUNKS)
    kl_indices = [i * kl_stride for i in range(KL_CHUNKS)]
    print(f"WikiText-2 test: {n_chunks} chunks ({n_chunks * (SEQ_LEN - 1):,} pred tokens), KL chunks: {len(kl_indices)}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16, local_files_only=True).to(device)
    model.eval()
    ref_eval = eval_model_ppl_and_kl(model, chunks, kl_indices, None, None, device)
    print(f"[00/{len(ARMS)}] Original_BF16: PPL={ref_eval['ppl']:.4f} ({ref_eval['eval_sec']}s)", flush=True)

    ref_logprobs_cpu = []
    ref_top1_cpu = []
    with torch.no_grad():
        for ch_idx in kl_indices:
            inp = chunks[ch_idx].unsqueeze(0).to(device)
            logits = model(inp).logits[0, :-1, :].float()
            ref_top1_cpu.append(logits.argmax(dim=-1).cpu())
            ref_logprobs_cpu.append(F.log_softmax(logits, dim=-1).half().cpu())

    all_gens = {"Original_BF16": run_generations(model, tok, device)}
    results = [
        {
            "arm": "Original_BF16",
            "bits": 16,
            "quant_embed": False,
            "true_bpw": 16.0,
            "quant_payload_bytes": 715653120,
            "archive_bytes": 988097824,
            "quant_sec": 0.0,
            **ref_eval,
            "max_energy_err": 0.0,
            "max_chem_err": 0.0,
            "max_trace_err": 0.0,
            "max_herm_err": 0.0,
            "max_kraus_err": 0.0,
            "max_simplex_err": 0.0,
            "max_momentum_err": 0.0,
            "max_chaos_mean_err": 0.0,
            "peak_hot_chaos_rms": 0.0,
            "final_chaos_rms": 0.0,
            "final_mean_temp": 0.0,
            "final_mean_crystal": 0.0,
            "final_mean_coherence": 0.0,
            "mean_gauge_alpha": 0.0,
            "mean_anneal_t0": 0.0,
            "mean_schur_cond": 0.0,
            "archive_sha256": "",
        }
    ]
    save_outputs(results, all_gens)

    only_arms = set(sys.argv[1:]) if len(sys.argv) > 1 else None
    tmp_st = os.path.join(ART_DIR, "_tmp_decoded.safetensors")

    for idx, (label, cli_arm, bits, q_embed, needs_flux, do_gen) in enumerate(ARMS, start=1):
        if only_arms is not None and label not in only_arms:
            continue
        atq7_path = os.path.join(ART_DIR, f"{label}.atq7")
        cmd = [
            BIN,
            "quantize-thermostate",
            "--model",
            MODEL_ST,
            "--arm",
            cli_arm,
            "--bits",
            str(bits),
            "--out-atq7",
            atq7_path,
            "--out-safetensors",
            tmp_st,
        ]
        if needs_flux:
            cmd.extend(["--flux", FLUX_BIN])
        if q_embed:
            cmd.append("--quant-embed")

        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        receipt = json.loads(proc.stdout)

        sd = load_file(tmp_st, device="cuda:0")
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if unexpected:
            raise RuntimeError(f"unexpected keys in decoded safetensors: {unexpected}")
        if [k for k in missing if k != "lm_head.weight"]:
            raise RuntimeError(f"missing keys in decoded safetensors: {missing}")
        model.tie_weights()
        del sd

        ev = eval_model_ppl_and_kl(model, chunks, kl_indices, ref_logprobs_cpu, ref_top1_cpu, device)
        if do_gen:
            all_gens[label] = run_generations(model, tok, device)

        inv = receipt.get("thermo_invariants") or {}
        row = {
            "arm": label,
            "bits": bits,
            "quant_embed": q_embed,
            "true_bpw": round(receipt["true_bpw"], 6),
            "quant_payload_bytes": receipt["quant_payload_bytes"],
            "archive_bytes": receipt["archive_bytes"],
            "quant_sec": round(receipt["elapsed_sec"], 2),
            **ev,
            "max_energy_err": inv.get("max_energy_err", 0.0),
            "max_chem_err": inv.get("max_chem_err", 0.0),
            "max_trace_err": inv.get("max_trace_err", 0.0),
            "max_herm_err": inv.get("max_herm_err", 0.0),
            "max_kraus_err": inv.get("max_kraus_err", 0.0),
            "max_simplex_err": inv.get("max_simplex_err", 0.0),
            "max_momentum_err": inv.get("max_momentum_err", 0.0),
            "max_chaos_mean_err": inv.get("max_chaos_mean_err", 0.0),
            "peak_hot_chaos_rms": inv.get("peak_hot_chaos_rms", 0.0),
            "final_chaos_rms": inv.get("final_chaos_rms", 0.0),
            "final_mean_temp": inv.get("final_mean_temp", 0.0),
            "final_mean_crystal": inv.get("final_mean_crystal", 0.0),
            "final_mean_coherence": inv.get("final_mean_coherence", 0.0),
            "mean_gauge_alpha": round(receipt["mean_gauge_alpha"], 4),
            "mean_anneal_t0": round(receipt["mean_anneal_t0"], 4),
            "mean_schur_cond": round(receipt["mean_schur_cond"], 4),
            "archive_sha256": receipt["archive_sha256"],
        }
        results.append(row)
        print(
            f"[{idx:02d}/{len(ARMS)}] {label:<42} bpw={row['true_bpw']:.4f}  PPL={row['ppl']:8.4f}  "
            f"KL={row['kl_vs_bf16']:6.4f}  Top1={row['top1_agree_pct']:5.2f}%  "
            f"peakC={row['peak_hot_chaos_rms']:.3f}->{row['final_chaos_rms']:.3f}  "
            f"q={row['quant_sec']:5.1f}s  e={row['eval_sec']:4.1f}s",
            flush=True,
        )

        if os.path.exists(tmp_st):
            os.remove(tmp_st)
        if label not in KEEP_ARCHIVES and os.path.exists(atq7_path):
            os.remove(atq7_path)

        save_outputs(results, all_gens)

    print("DONE. Saved all ATQ-08 receipts to", OUT_DIR, flush=True)


if __name__ == "__main__":
    main()
