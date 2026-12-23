# Nagi-OPKL Inside Native Stock `llama.cpp` 2-Bit GGUFs (`IQ2_XXS` & `Q2_K`)

![Bit-Exact Differentiable 2-Bit llama.cpp GGUFs Results](v0.4.0_2bit_gguf_sota.png)

> **Headline:** End-to-end 50/50 On-Policy Forward KL + `SalientRMSMomentum` discrete code/sub-scale refinement directly inside unmodified stock `llama.cpp` `.gguf` files (zero format changes, zero extra bytes, zero C++ edits):
> 1. **`IQ2_XXS` (`2.319 GiB`, `2.426 bpw`, 5.0 min on 1× H100):** **`+13.87 pp` GSM8K** (`66.57% → 80.44%`), **`+11.80 pp` MATH-500** (`26.00% → 37.80%`), **`+12.84 pp` Avg Math**, **`100.00%` Strict JSON** (`+5.50 pp`), **`5.6×` fewer infinite loops** (`10.20% → 1.83%`), **`-42.53%` held-out KL** (`0.5196 → 0.2986`).
> 2. **`GSQ + Nagi-OPKL Q2_K` (`3.056 GiB`, `3.199 bpw`, 3.4 min on 1× H100):** Stacked on top of Dan Alistarh's lab's April 2026 SOTA [`ISTA-DASLab/Qwen3-8B-GGUF-GSQ`](https://huggingface.co/ISTA-DASLab/Qwen3-8B-GGUF-GSQ) (`arXiv:2604.18556`), achieves **`+2.60 pp` MATH-500** (`49.80% → 52.40%`, +13 solved competition problems), **`+1.22 pp` Avg Math** (`70.58% → 71.80%`), **`-0.20 pp` lower loops** (`1.09% → 0.89%`), **`-4.53%` lower held-out KL** (`0.1117 → 0.1066`), and `100.00%` Strict JSON at byte-identical size.

---

## 1. Full 6-Arm `Qwen/Qwen3-8B` Leaderboard (All 2,019 Greedy Prompts Each)

All models evaluated on the identical full greedy benchmark suite (`temperature=0.0`, `enable_thinking=False`): `1,319/1,319` GSM8K test + `500/500` MATH-500 test + `200/200` Strict JSON-Schema + 16-gram×5 infinite-loop health audit + Top-128+Tail held-out `FineWeb-Edu` forward KL (`32×512`) vs BF16 `Qwen/Qwen3-8B`.

| Arm (Bit-Exact Stock `.gguf`) | Format | Size (`GiB`) | BPW | Held-Out KL | GSM8K (`1,319`) | MATH-500 (`500`) | Avg Math | Strict JSON (`200`) | Infinite Loops |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Stock llama.cpp FW IQ2_XXS` | `IQ2_XXS` | `2.319` | `2.426` | `0.51959` | `66.57%` (`878`) | `26.00%` (`130`) | `46.28%` | `94.50%` | `10.20%` |
| **`Nagi-OPKL IQ2_XXS` (Ours, 5.0m)** | `IQ2_XXS` | `2.319` | `2.426` | **`0.29862` (`-42.5%`)** | **`80.44%` (`1,061`)** | **`37.80%` (`189`)** | **`59.12%` (`+12.84 pp`)** | **`100.00%`** | **`1.83%` (`5.6×`↓)** |
| `Stock llama.cpp FW Q2_K` | `Q2_K` | `3.056` | `3.199` | `0.18100` | `88.32%` (`1,165`) | `48.40%` (`242`) | `68.36%` | `100.00%` | `2.53%` |
| `Nagi-OPKL Q2_K` *(ablation from stock)* | `Q2_K` | `3.056` | `3.199` | `0.16367` (`-9.6%`) | `86.96%` (`1,147`) | `47.60%` (`238`) | `67.28%` | `100.00%` | `1.83%` |
| `ISTA-DASLab GSQ Q2_K` *(04/2026 SOTA)* | `Q2_K` | `3.056` | `3.199` | `0.11168` | `91.36%` (`1,205`)* | `49.80%` (`249`) | `70.58%` | `100.00%` | `1.09%` |
| **`GSQ + Nagi-OPKL Q2_K` (Ours, 3.4m)** | `Q2_K` | `3.056` | `3.199` | **`0.10662` (`-4.5%`)** | `91.21%` (`1,203`) | **`52.40%` (`262`, `+2.60 pp`)** | **`71.80%` (`+1.22 pp`)** | **`100.00%`** | **`0.89%` (`-0.20 pp`)** |

*Cross-engine calibration check:* Stock `llama-server` on `ISTA-DASLab GSQ Q2_K` scored `1,201/1,319 = 91.05%` GSM8K (`475.18s`), agreeing within `0.31 pp` with exact `gguf.quants`-dequantized vLLM (`1,205/1,319 = 91.36%`, `28.99s` — `16.4×` faster). Reference 4-bit ceiling `Stock Q4_K_M` (`4.7 GiB`) held-out KL = `0.018350`.

---

## 2. Three Technical Findings That Made This Work

### Finding 1 — Why `SalientRMSMomentum` + Hysteresis Beats `Lion` and `AdamW` on Discrete STE Quantization
When optimizing discrete integer codes (`q` in `Q2_K`/`Q3_K`), 8D lattice vectors (`IQ2_XXS`), and 4-bit/6-bit integer sub-scales (`sc`, `m`, `ls`) end-to-end with Straight-Through Estimation:
- **`Lion` (`sign(m)`) explodes 2-bit lattices:** Because `sign(m)` moves every weight by the full step `±lr` regardless of gradient magnitude, noisy weights march straight across Voronoi boundaries (`318M` / ~50% of 8D vectors flipped by step 32, blowing KL from `1.73 → 6.28`).
- **`AdamW` on STE integer sub-scales causes a synchronized cliff:** Because `AdamW` also normalizes per-coordinate step size to `≈ ±lr_sub`, millions of 4-bit `Q2_K` `sc`/`m` zero-points simultaneously cross `k ± 0.5` at `step ≈ warmup/2 + 0.5 / lr_sub` (`step 35–36`), triggering an instantaneous `10×` mean-shift spike (`0.115 → 1.733`).
- **Fix (`SalientRMSMomentum` + `0.92` Hysteresis):** Keep `AdamW` exclusively for continuous parameters (scale-invariant relative super-scale multipliers `d_mult`, `dmin_mult`, plus FP32 `RMSNorm`), while updating all discrete parameters (`q`, `w_lat`, `sc`, `m`, `ls`) in FP32 master precision with BF16 post-accumulate grad hooks (`~63–72 GB` peak VRAM on 80 GB H100) using **per-tensor RMS-normalized momentum** `m / rms(m)` clamped to `±4σ`. Combined with a `0.92` squared-error hysteresis threshold inside the closed-form GPU `IQ2_XXS` lattice projector (`reassign_iq2_xxs_codes`), only the top `~1.8%` most KL-salient bytes flip (`323,371` 8D tuples on `IQ2_XXS`, zero cliffs, monotonic KL descent).

### Finding 2 — The `W2A16` vs `W4A4` Rotation Paradox on `Qwen3`
We implemented and verified exact offline zero-overhead QuaRot/SpinQuant `R1 + R2` orthogonal rotation ([`shq_opkl/gguf_rotate.py`](../shq_opkl/gguf_rotate.py): `max_abs_diff = 1.63e-7` in FP64; `heldout_kl_vs_orig = 0.001547` in BF16 on full 36-layer `Qwen3-8B`). Yet quantizing the rotated BF16 model to stock 2-bit GGUFs **hurt held-out KL by `3.3×–3.65×`**:
- `IQ2_XXS`: unrotated `0.51959` vs `R1+R2` rotated **`1.72445` (`3.32×` worse)**
- `Q2_K`: unrotated `0.18100` vs `R1+R2` rotated **`0.66071` (`3.65×` worse)**

*Root cause:* Offline `R1` must fold `RMSNorm` gains `gamma` into the adjacent linear weights `(W * diag(gamma)) @ R1`. On `W4A4` (where activations are quantized), equalizing activations helps; on **`W2A16` weight-only GGUFs**, activations are already FP16/BF16 and `RMSNorm` is already **FP32**. Folding `Qwen3`'s large outlier `gamma` channels into 2-bit weights destroys the FP32 outlier shield and blows up per-row weight dynamic range.

### Finding 3 — Layer-Wise Off-Policy MSE (`GSQ`) and Global On-Policy Forward KL (`Nagi-OPKL`) Are Complementary
- Starting from stock `llama.cpp` `Q2_K` (`0.1810` KL), 95 steps of `Nagi-OPKL` alone reduced held-out KL `-9.6%` (`0.1637`) and loops (`2.53% → 1.83%`), while trading `-1.08 pp` Avg Math (`68.36% → 67.28%`).
- Starting from **`ISTA-DASLab GSQ Q2_K`** (`0.1117` KL — already globally initialized via layer-wise Gumbel-Softmax MSE), just **3.4 minutes (`105` steps) of `Nagi-OPKL`** cut 50/50 reasoning+FineWeb KL by `-58.6%` (`0.1120 → 0.0464`), cut held-out FineWeb KL `-4.53%` (`0.1117 → 0.1066`), cut infinite loops (`1.09% → 0.89%`), and boosted **MATH-500 by `+2.60 pp` (`49.80% → 52.40%`)** at identical byte size.
- Starting from stock `llama.cpp` `IQ2_XXS` (`0.5196` KL — where stock `llama-quantize` breaks down with `10.20%` loops), **5.0 minutes of `Nagi-OPKL`** drove a massive **`+12.84 pp` Avg Math** (`+13.87 pp` GSM8K, `+11.80 pp` MATH-500), **`100.00%` Strict JSON**, and **`5.6×` loop reduction**.

---

## 3. Released Artifacts & Reproducibility

- **Technical Report PDF (5-page LaTeX):** [`paper/gguf_opkl_2bit_paper.pdf`](../paper/gguf_opkl_2bit_paper.pdf) ([LaTeX source](../paper/gguf_opkl_2bit_paper.tex))
- **Hugging Face Checkpoints (Apache-2.0):** [`nagisanzeninz/Qwen3-8B-Nagi-OPKL-GGUF`](https://huggingface.co/nagisanzeninz/Qwen3-8B-Nagi-OPKL-GGUF)
  - `Qwen3-8B-GSQ-OPKL-Q2_K.gguf` (`3.056 GiB`, `3.199 bpw`)
  - `Qwen3-8B-Nagi-OPKL-IQ2_XXS.gguf` (`2.319 GiB`, `2.426 bpw`)

```bash
# Run directly in unmodified stock llama.cpp (zero C++ patches):
llama-cli -hf nagisanzeninz/Qwen3-8B-Nagi-OPKL-GGUF:Qwen3-8B-GSQ-OPKL-Q2_K.gguf
llama-cli -hf nagisanzeninz/Qwen3-8B-Nagi-OPKL-GGUF:Qwen3-8B-Nagi-OPKL-IQ2_XXS.gguf
```

- **Code, Raw Receipts & Unit Tests (`26/26 pytest`, `7/7` GGUF-OPKL):**
  - [`shq_opkl/gguf_codecs.py`](../shq_opkl/gguf_codecs.py): Bit-exact `Q2_K`/`Q3_K`/`IQ2_XXS`/`IQ3_XXS` differentiable codecs, closed-form GPU lattice projector, and in-place binary GGUF patcher.
  - [`shq_opkl/gguf_rotate.py`](../shq_opkl/gguf_rotate.py): Exact `R1+R2` offline orthogonal rotation (preserved for W4A4 / ablation reproducibility).
  - [`shq_opkl/run_gguf_opkl.py`](../shq_opkl/run_gguf_opkl.py): End-to-end 50/50 on-policy forward KL trainer (`SalientRMSMomentum`), sharded GGUF→HF exact evaluator, and stock `llama-server` smoke/full verifier.
  - [`tests/test_gguf_opkl.py`](../tests/test_gguf_opkl.py): 7 unit tests verifying `0.0` float32 diff, `0`-byte roundtrip, exact brute-force lattice optimality, non-reentrant checkpointing gradients, discrete code flipping, and exact sharded GGUF→HF logits.
  - [`results/gguf_opkl_qwen3_8b/`](../results/gguf_opkl_qwen3_8b/): Raw JSON receipts for all 6 arms, `R1+R2` negative ablation, and stock `llama-server` verification.
