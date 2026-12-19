#!/usr/bin/env python3
"""Extract disjoint WikiText-2 train activation flux (x_rms, x_absmax, packed Cholesky L_base)
for all 24 layers of Qwen2.5-0.5B-Instruct into ATQ7FLUX binary format.

Uses standard additive Tikhonov GPTQ damping: H_reg = H + (PERCDAMP * mean(diag(H))) * I
(fixing the multiplicative-damping amplification blowup observed on near-zero dead channels).
Runs in two 12-layer GPU accumulation passes so peak VRAM stays ~2.5 GiB and finishes in ~20s.
"""

import hashlib
import json
import os
import struct
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_DIR = "/media/jesse/Disk1/Models/Qwen2.5-0.5B-Instruct"
TRAIN_PATH = "/media/jesse/Disk1/Datasets/wikitext-2-raw/wiki.train.raw"
TEST_PATH = "/media/jesse/Disk1/Datasets/wikitext-2-raw/wiki.test.raw"
OUT_DIR = "/media/jesse/Disk1/Projects/atom-quantizer/artifacts/atq07-thermostate-2026-12-19"
OUT_BIN = os.path.join(OUT_DIR, "calib_flux.bin")
OUT_META = os.path.join(OUT_DIR, "calib_flux_meta.json")

N_CHUNKS = 64
SEQ_LEN = 512
GROUP_SIZE = 64
PERCDAMP = 0.05  # Standard additive Tikhonov damping for 2-bit stability


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()
    device = torch.device("cuda:0")

    tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, dtype=torch.bfloat16, local_files_only=True
    ).to(device)
    model.eval()

    with open(TRAIN_PATH, "r", encoding="utf-8") as f:
        train_text = f.read()
    train_ids = tok(train_text, return_tensors="pt").input_ids[0]
    stride = len(train_ids) // N_CHUNKS
    chunks = [train_ids[i * stride : i * stride + SEQ_LEN] for i in range(N_CHUNKS)]

    n_layers = len(model.model.layers)
    specs = [
        ("attn_in", 896),
        ("attn_o", 896),
        ("mlp_in", 896),
        ("mlp_down", 4864),
    ]

    max_chol_rel_err = 0.0
    max_amp_seen = 0.0

    with open(OUT_BIN, "wb") as out:
        out.write(b"ATQ7FLUX")
        out.write(struct.pack("<III", 1, n_layers, GROUP_SIZE))

        # Two 12-layer GPU passes (peak VRAM ~2.5 GiB, ~10x faster than CPU copy per chunk)
        for pass_start in range(0, n_layers, 12):
            pass_end = min(n_layers, pass_start + 12)
            acc = {}
            hooks = []

            for l in range(pass_start, pass_end):
                for name, dim in specs:
                    acc[(l, name)] = {
                        "gram": torch.zeros((dim, dim), dtype=torch.float32, device=device),
                        "absmax": torch.zeros((dim,), dtype=torch.float32, device=device),
                        "count": 0,
                    }
                layer = model.model.layers[l]

                def make_hook(li, sn):
                    def _h(_m, inp, _o):
                        x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
                        d = acc[(li, sn)]
                        d["gram"].addmm_(x.T, x)
                        d["absmax"] = torch.maximum(d["absmax"], x.abs().amax(dim=0))
                        d["count"] += x.shape[0]
                    return _h

                hooks.append(layer.self_attn.q_proj.register_forward_hook(make_hook(l, "attn_in")))
                hooks.append(layer.self_attn.o_proj.register_forward_hook(make_hook(l, "attn_o")))
                hooks.append(layer.mlp.gate_proj.register_forward_hook(make_hook(l, "mlp_in")))
                hooks.append(layer.mlp.down_proj.register_forward_hook(make_hook(l, "mlp_down")))

            with torch.no_grad():
                for b_start in range(0, N_CHUNKS, 4):
                    batch = torch.stack(chunks[b_start : b_start + 4], dim=0).to(device)
                    _ = model(batch)

            for h in hooks:
                h.remove()

            print(f"  captured layers {pass_start}..{pass_end-1} ({time.time()-t0:.2f}s)", flush=True)

            for l in range(pass_start, pass_end):
                for name, dim in specs:
                    d = acc.pop((l, name))
                    n_tok = float(d["count"])
                    H = d["gram"].double() / n_tok
                    H = 0.5 * (H + H.T)
                    diag = torch.diagonal(H).clamp(min=1e-10)
                    x_rms = torch.sqrt(diag).float().cpu().numpy()
                    x_absmax = d["absmax"].float().cpu().numpy()

                    # Standard additive Tikhonov GPTQ damping: H + (PERCDAMP * mean_diag) * I
                    mean_diag = diag.mean().item()
                    H_reg = H.clone()
                    H_reg.diagonal().add_(PERCDAMP * mean_diag)

                    # Block-64 descending energy order so small blocks quantize first and large
                    # high-energy blocks absorb error safely without dividing by dead channels!
                    n_blocks = dim // GROUP_SIZE
                    block_energy = diag.reshape(n_blocks, GROUP_SIZE).mean(dim=1)
                    perm_blocks = torch.argsort(block_energy, descending=True)
                    col_idx = torch.cat(
                        [torch.arange(b * GROUP_SIZE, (b + 1) * GROUP_SIZE, device=device) for b in perm_blocks]
                    )
                    H_p = H_reg.index_select(0, col_idx).index_select(1, col_idx)
                    L = torch.linalg.cholesky(H_p)
                    recon = L @ L.T
                    rel_err = (torch.linalg.norm(recon - H_p) / torch.linalg.norm(H_p)).item()
                    max_chol_rel_err = max(max_chol_rel_err, rel_err)

                    ld = torch.diagonal(L)
                    amp = (L.abs() / ld[None, :]).max().item()
                    max_amp_seen = max(max_amp_seen, amp)

                    tril_i, tril_j = torch.tril_indices(dim, dim, device=device)
                    l_packed = L[tril_i, tril_j].float().cpu().numpy()
                    perm_u32 = perm_blocks.to(torch.int32).cpu().numpy()

                    out.write(struct.pack("<II", dim, n_blocks))
                    out.write(x_rms.tobytes())
                    out.write(x_absmax.tobytes())
                    out.write(perm_u32.tobytes())
                    out.write(l_packed.tobytes())
                    del H, H_reg, H_p, L, recon, tril_i, tril_j
            torch.cuda.empty_cache()

    size_mb = os.path.getsize(OUT_BIN) / (1024 * 1024)
    meta = {
        "model_dir": MODEL_DIR,
        "model_safetensors_sha256": sha256_file(os.path.join(MODEL_DIR, "model.safetensors")),
        "train_path": TRAIN_PATH,
        "train_sha256": sha256_file(TRAIN_PATH),
        "test_path": TEST_PATH,
        "test_sha256": sha256_file(TEST_PATH),
        "n_chunks": N_CHUNKS,
        "seq_len": SEQ_LEN,
        "total_calib_tokens": N_CHUNKS * SEQ_LEN,
        "group_size": GROUP_SIZE,
        "percdamp_additive": PERCDAMP,
        "block_order": "descending_block_energy",
        "max_cholesky_rel_err": max_chol_rel_err,
        "max_schur_amp_seen": max_amp_seen,
        "calib_flux_bytes": os.path.getsize(OUT_BIN),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(OUT_META, "w", encoding="utf-8") as mf:
        json.dump(meta, mf, indent=2)

    print(
        f"DONE calib_flux.bin: {size_mb:.2f} MiB, max_chol_rel_err={max_chol_rel_err:.3e}, "
        f"max_amp={max_amp_seen:.2f}x, elapsed={meta['elapsed_sec']}s"
    )


if __name__ == "__main__":
    main()
