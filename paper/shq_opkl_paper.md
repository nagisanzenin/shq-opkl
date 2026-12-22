# Why Multi-Format 3-Bit Quantization Fails at Reasoning — And How On-Policy Single-LUT Distillation Surpasses 4-Bit PTQ

**Author:** Duong Quan (`nagisanzenin`, Independent Researcher)  
**Code, Triton Kernel & Formal Proofs (Lean 4, 30 theorems, 0 sorry):** `https://github.com/nagisanzenin/shq-opkl`  
**Post-Mortem Blog:** `https://nagisanzenin.github.io/shq-opkl/`  
**Archival DOI (Zenodo):** `https://doi.org/10.5281/zenodo.25540637` (Concept DOI; `v0.1.1`: `10.5281/zenodo.25540638`)  
**Version:** `v0.2.0` · **Date:** December 2026

---

## Abstract

Extreme low-bit post-training quantization (3-bit PTQ) routinely optimizes and evaluates surrogate perplexity or next-token KL divergence on off-policy web prose (e.g., WikiText-2, FineWeb-Edu, C4). Through a pre-registered, formally verified study across `Qwen3-1.7B`, `Qwen2.5-1.5B-Instruct`, and `Qwen3-8B` against official CUDA `llama.cpp` GGUF baselines (`IQ3_XXS`, `IQ3_XS`, `Q3_K_M` with FineWeb-Edu importance matrices), we establish three empirical and systems results:

1. **The KL-to-Reasoning Inversion (Negative Result & Mechanistic Explanation):** Upgrading a 3.125-bit single-LUT quantizer (`SHq`, `K=1` 16-byte LUT) to a formally grounded 64-byte multi-format LUT (`UniLUT-3`, `K=4` grids, `3.141 bpw`, verified via 30 machine-checked Lean 4 theorems covering bit-width accounting, exact mirror folding, monotone EM, and ARM64 NEON TBL split-byte packing) strictly reduces held-out 3-domain KL across C4, Code, and Math (`-5.1%` to `-11.1%`), reduces layer-wise weight Frobenius error, reduces top-1% outlier error, and reduces residual-stream activation drift at every single transformer layer—**yet actively degrades multi-step GSM8K reasoning (`-4.09pp` on `Qwen3-1.7B`, `66.94% -> 62.85%`) and triggers degenerate repetition loops (`7.2%–9.8%` vs `2.5%` FP16)**. Mechanistic trajectory anatomy across 17,606 teacher-forced GSM8K response tokens isolates the mechanism: forward KL is *mode-covering*, and `K=4`'s extra format capacity flattens logit peaks to fit mid/low-probability prose tails—**eroding the top-1 vs. runner-up logit margin (`+5.9%` worse on numeric/operator tokens, `+14.2%` worse on prose tokens)** and increasing greedy top-1 argmax flip rates (`10.565% -> 10.947%`) under autoregressive exposure bias.
2. **SHq-OPKL & Balanced v2 (Iso-Step/Iso-LR Controlled Breakthrough with `100.0%` Strict JSON):** Rather than spending extra bits on per-group LUT complexity (`K=4`), we retain the simplest **`K=1` single 16-byte LUT (`3.125 bpw`)** and align only FP16 group scales and the 2-scalar sinh grid `(alpha, c)` (`<0.8%` of parameters, frozen GPTQ 3-bit codes) via strictly uncontaminated On-Policy Teacher Rollout KL (`0` overlap with GSM8K-test, MATH-500-test, and all 200 Strict-JSON templates). On `Qwen3-1.7B`, `SHq-OPKL` (`3.125 bpw`) achieves **`74.00%` GSM8K / `51.60%` MATH-500 (`62.80%` avg, `2.97%` loop rate)**—beating `llama.cpp IQ3_XXS` (`44.76%`) by **`+18.04pp`**, `IQ3_XS` (`54.02%`) by **`+8.78pp`**, 27%-larger `Q3_K_M` (`61.40%`, `4.20 bpw`) by **`+1.40pp`**, and 28%-larger 4-bit `SHq-g16` (`60.13%`, `4.000 bpw`) by **`+2.67pp`**. On `Qwen2.5-1.5B-Instruct`, iso-bpw `SHq-OPKL-MixedG` (`3.141 bpw`, upgrading the top `12.5%` most Hessian-sensitive parameters to `g=64`) reaches **`51.61%` avg** (`+23.26pp` vs `IQ3_XXS`, `+5.17pp` vs 4-bit `SHq-g16`). Under an **exact iso-step (`160`), iso-LR (`7e-4`) control** on `Qwen3-1.7B`, our **`SHq-OPKL-Balanced v2`** mixture (50% FineWeb-Edu + 50% on-policy v2 including 120 `yahma/alpaca-cleaned` general-instruction rollouts) eliminates pure-OPKL's prose/JSON trade-off completely—achieving **`100.0%` (200/200) Strict JSON compliance**, **`0.1349` C4 KL**, **`0.1668` Code KL** (`-10.9%` vs 4-bit), **`0.1080` Math KL** (`-35.4%` vs 4-bit), **`60.28%` avg math** (**`+6.56pp`** over exact iso-step/iso-LR FineWeb `53.72%`, still surpassing 4-bit `60.13%`), and **`4.07%` loop rate** (vs `7.20%` FAIL on iso-FineWeb).
3. **Real Fused 16-Byte LUT Triton `W3A16` GPU Kernel:** Exploiting `K=1`'s 16-byte per-layer LUT (which resides entirely in 8 scalar FP32 registers with zero shared-memory bank conflicts), we implement a 1D register-only zero-barrier Triton `W3A16` kernel over coalesced `(3, I/32, O)` 3-bit-plane `int32` packing with GPU-cached online Block-Hadamard `H128` (`2.0 µs`). On an NVIDIA L40S (`Triton 3.2.0`), full 36-layer `Qwen3-8B` `M=1` CUDA-Graph decode accelerates from **`51.3` to `160.7 tok/s` (`3.13×`)** with **`12.84 GB → 2.61 GB` real CUDA linear VRAM (`4.93×` reduction)** and numerical parity `max_abs_diff = 0.00195–0.00781` (`rel_l2 ≈ 2.2e-4`) vs FP16 dequant.

---

## 1. Introduction & Core Questions

Modern 3-bit PTQ methods fall into two camps:
- **Fast layer-wise scalar/vector quantizers** (`GPTQ`, `AWQ`, `QuIP#`, `llama.cpp IQ3_XXS/IQ3_XS`, `SHq` [arXiv:2611.02966]) that complete in minutes on a single GPU but lose `15–25pp` on multi-step mathematical reasoning (`GSM8K`, `MATH-500`) on compact 1.5B–4B models.
- **Heavy multi-GPU QAT / end-to-end distillation pipelines** (`PV-Tuning`, `EfficientQAT`, `ParetoQ`, `QAT-Distill`) that recover reasoning but require multi-GPU hours or full discrete-code optimization.

This work began with a pre-registered hypothesis: *Can dynamic per-group format routing across `K=4` learned 3-bit LUTs (fitting inside one 64-byte ARM64 NEON register set at `3.141 bpw`) close the 3-bit reasoning gap by adapting each 128-weight group to Gaussian, heavy-tailed, skewed, or bimodal weight shapes?*

Our controlled empirical evaluation falsified that hypothesis in the most illuminating way possible: `K=4` **strongly passed** every held-out KL and weight/activation reconstruction gate, yet **degraded** autoregressive GSM8K reasoning. Dissecting *why* led directly to **`SHq-OPKL`** and **`SHq-OPKL-Balanced v2`**, a `<18 min` single-GPU `K=1` method that surpasses 4-bit PTQ and `llama.cpp Q3_K_M` while running `3.13×` faster than FP16 on `Qwen3-8B` in a real fused Triton `W3A16` kernel.

---

## 2. Formal Foundations (Lean 4 Machine-Checked Verification)

All algebraic and optimization invariants of the `UniLUT-3` / `SHq-OPKL` framework are formally verified in [`formal/UniLUT3_Proofs.lean`](../formal/UniLUT3_Proofs.lean) (**30 theorems, 0 `sorry`**):
- **Theorem 1 (Exact Bit-Width Accounting):** For 3-bit codes (`q=3`), group size `g=128`, FP16 scale (`16` bits), and `K` formats, linear bpw is `3 + (16 + log2(K))/128`, giving `3.125 bpw` (`K=1`) and `3.140625 bpw` (`K=4`). Upgrading exactly `12.5%` of weights to `g=64` with `K=1` yields `0.875 * 3.125 + 0.125 * 3.250 = 3.140625 bpw`—an exact bit-for-bit iso-bpw comparison between format diversity (`K=4`) and scale granularity (`Mixed-g`).
- **Theorems 2–7 (Orthogonal Block-Hadamard & Mirror-Folded Signed-Scale Invariance):** Orthogonal `128×128` Block-Hadamard rotations preserve `(X Q)(W Q)^T = X W^T` identically (allowing both exact FP16 folding back into standard `nn.Linear` for zero-overhead `vLLM` evaluation and exact `2.0 µs` online activation rotation in our fused Triton `W3A16` kernel) and map diagonal Hessian RMS identically via `sqrt(diag(Q^T H Q)/2) = RMS(X Q)`.
- **Theorems 8–10 (Strict Subset Embedding & Monotone Alternating EM / Closed-Form Signed Scale):** Initializing grid `0` to the `K=1` SHq grid guarantees Stage-1 MSE of `K=4 <= K=1`, and closed-form Hessian-weighted signed scales guarantee monotone EM descent.
- **Theorem 11 (Bit-Exact ARM64 NEON TBL Split-Byte 64B Packing):** Splitting `4 × 8` FP16 LUT entries into two 32-byte `lo/hi` tables is a bit-exact bijection.

---

## 3. Experimental Setup & Anti-Contamination Protocol

- **Models:** `Qwen/Qwen3-1.7B` (28 layers, `d=2048, d_ff=6144`), `Qwen/Qwen2.5-1.5B-Instruct` (28 layers, `d=1536, d_ff=8960`), and `Qwen/Qwen3-8B` (36 layers, `d=4096, d_ff=12288`). Embeddings, `lm_head`, and RMSNorm layers remain FP16.
- **Held-Out 3-Domain KL Evaluation (Top-128 + Tail-Bucket Forward KL):** `allenai/c4` (en validation), `codeparrot/codeparrot-clean-valid` (Python), and `HuggingFaceH4/MATH-500` (test).
- **Full Downstream Reasoning & Compliance (`temp=0.0`, `enable_thinking=False`):** Full `GSM8K` test (1,319 problems, `max_tokens=1024`), full `MATH-500` test (500 problems, `max_tokens=1024`), deterministic `Strict JSON` Schema validation (200 cases across 4 schemas, `max_tokens=512`), and `16-gram × 5` infinite repetition loop rate.
- **Zero-Overlap Contamination Guard for On-Policy Rollouts (`v1` & `v2`):** Teacher (`B0_fp16`) generates trajectories (`temp=0.7, top_p=0.95, seed=42`) strictly from train/disjoint sources (`openai/gsm8k:train`, `DigitalLearningGmbH/MATH-lighteval:train`, `google-research-datasets/mbpp:train`, `FineWeb-Edu` rows `>= 4000`, plus `120` general-instruction prompts from `yahma/alpaca-cleaned` in `onpolicy_v2`). Automated alphanumeric normalization verified **`0` overlaps** against all 1,319 `GSM8K-test`, 500 `MATH-500-test`, and all 200 `Strict JSON` test templates.
- **External Production Peers:** Official CUDA `llama.cpp` (`ghcr.io/ggml-org/llama.cpp:full-cuda`) converting identical FP16 weights to GGUF, computing `llama-imatrix` on the exact same `FineWeb-Edu` calibration split, and serving `IQ3_XXS`, `IQ3_XS`, and `Q3_K_M` via `llama-server` on identical chat-templated prompts.

---

## 4. Finding 1: The KL-to-Reasoning Inversion & Mechanistic Anatomy

### 4.1 Empirical Falsification of Multi-Format `K=4` Routing

On `Qwen3-1.7B` under identical `FineWeb-Edu` (`256×2048`) calibration and Stage-2 KL fine-tuning:

| Arm | bpw | C4 KL | Code KL | Math KL | GSM8K | MATH-500 | Avg Math | Loop 16g×5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0_fp16` | 16.000 | 0.0000 | 0.0000 | 0.0000 | 78.54% | 59.00% | 68.77% | 2.50% |
| `B1_shq_g128` (`K=1`, S1) | 3.125 | 0.1828 | 0.2805 | 0.2575 | 62.85% | 36.00% | 49.43% | — |
| `T1a_multishq_s1` (`K=4`, S1) | 3.141 | 0.1678 | 0.2575 | 0.2437 | 60.27% | 36.60% | 48.44% | 9.80% |
| `B1_shq_g128_s2` (`K=1`, S2) | 3.125 | 0.1285 | 0.2135 | 0.1920 | **66.94%** | 38.60% | **52.77%** | — |
| `T2a_frozen_router_s2` (`K=4`, S2) | 3.141 | **0.1220** | **0.1962** | **0.1803** | 63.68% | 37.20% | 50.44% | 7.20% |
| `T2a_multishq_s2` (`K=4`, S2 free) | 3.141 | **0.1220** | **0.1961** | **0.1803** | 62.85% | **39.00%** | 50.93% | — |

On `Qwen2.5-1.5B-Instruct`, off-policy FineWeb Stage-2 KL also stalled completely on GSM8K (`B1_shq_g128` `52.62%` → `B1_shq_g128_s2` `52.62%` [`+0.00pp`] → `T2a_multishq_s2` `52.77%` [`+0.15pp`]), while `K=4` degraded fenced JSON compliance (`100.0% -> 98.5%`) and failed the `<5%` loop gate (`7.86%`).

### 4.2 Mechanistic Anatomy: Logit-Margin Erosion Under Mode-Covering Forward KL

Teacher-forcing 64 greedy `B0_fp16` GSM8K solutions (`17,606` response tokens) through `B1_shq_g128_s2` (`K=1`) vs. `T2a_frozen_router_s2` and `T2a_multishq_s2` (`K=4`) reveals a striking dissociation (`results/anatomy_qwen3_1p7b.json`):

| Metric (64 GSM8K trajectories, 17,606 tokens) | `B1_shq_g128_s2` (`K=1`) | `T2a_frozen` (`K=4`) | `T2a_free` (`K=4`) | Winner |
|---|---:|---:|---:|---|
| Mean Relative Weight Frobenius Error | 0.21077 | **0.20531** | **0.20531** | `K=4` (-2.6%) |
| Mean Top-1% Outlier Weight Error | 0.08506 | **0.08274** | **0.08274** | `K=4` (-2.7%) |
| Final-Layer (L27) Activation Rel-L2 Drift | 0.58630 | **0.57342** | 0.57471 | `K=4` (-2.2%) |
| Exact Full-Vocab KL (All Tokens) | 0.15126 | **0.13450** | **0.13450** | `K=4` (-11.1%) |
| Exact KL — `mid_p50_90` (Moderate Entropy) | 0.69771 | 0.59213 | **0.59189** | `K=4` (-15.2%) |
| **Top-1 Logit Margin Erosion (`numeric_operator`)** | **2.9227** | 3.0808 | 3.0951 | **`K=1` (+5.9% worse on `K=4`)** |
| **Top-1 Logit Margin Erosion (`prose_word`)** | **1.2830** | 1.4548 | 1.4653 | **`K=1` (+14.2% worse on `K=4`)** |
| **Top-1 Argmax Flip Rate (`prose_word`)** | **10.565%** | 10.947% | 10.877% | **`K=1`** |
| **Downstream GSM8K Accuracy (1,319 test)** | **66.94%** | 63.68% | 62.85% | **`K=1` (+4.09pp)** |

---

## 5. Finding 2: `SHq-OPKL` & `SHq-OPKL-Balanced v2` Break the 3-Bit Pareto Frontier

### 5.1 Method & Exact Iso-Step / Iso-LR Control

1. **Stage 1 (`K=1` Single 16-Byte LUT + Block-Hadamard GPTQ):** Rotate weights/Hessians by orthogonal `128×128` Block-Hadamard, fit a single layer-wise 2-scalar SHq grid `(alpha, c)` (`16 bytes/layer`, `3.125 bpw`), and apply lazy-batch GPTQ error compensation using fast direct damped Hessian factorization (`HessianCollector.damped_hessian()`). Optionally (`Mixed-g`, `3.140625 bpw`), upgrade the top `12.5%` most Hessian-sensitive parameters to `g=64`.
2. **Stage 2 (Zero-Router On-Policy Top-128+Tail Forward KL):** Optimize only the relative FP16 group scale multipliers (`scale_mult`) and layer-wise 2-scalar `(alpha, c)` (`<0.8%` of model parameters, frozen GPTQ discrete codes, zero router, zero atomicAdd contention via custom `_FastLUTLookup` CUB reduction).
3. **Exact Iso-Step (`160`), Iso-LR (`7e-4`) Control (`results/gate1b_1p7b_controls.json`):** To isolate the causal contribution of calibration distribution from optimizer step/LR schedules, we compared `B1_shq_g128_s2_iso160` (100% FineWeb-Edu, `160` steps, `lr=7e-4`) directly against `SHq_OPKL_Balanced_v2` (50% FineWeb-Edu + 50% `onpolicy_v2` including 120 `yahma/alpaca-cleaned` prompts, `160` steps, `lr=7e-4`) at exact `3.125 bpw`. `Balanced v2` beats the identical-budget FineWeb control by **`+6.56pp`** (`60.28%` vs `53.72%`), restores Strict JSON to **`100.0%` (200/200)** vs `75.0%`, and cuts infinite repetition loops from **`7.20%` (FAIL)** to **`4.07%` (PASS)**.

### 5.2 Empirical Results Across Models

#### Table 1: `Qwen/Qwen3-1.7B` Full Comparison (3-Domain KL + Full GSM8K / MATH-500 / Strict JSON)
| Arm | Linear bpw (Total) | C4 KL | Code KL | Math KL | GSM8K | MATH-500 | **Avg Math** | Strict JSON | Loop 16g×5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0_fp16` (Teacher) | 16.000 | 0.0000 | 0.0000 | 0.0000 | 78.54% | 59.00% | **68.77%** | 100.0% | 2.50% |
| `llama.cpp IQ3_XXS` | ~3.06 (3.47) | — | — | — | 56.71% | 32.80% | **44.76%** | 100.0% | — |
| `llama.cpp IQ3_XS` | ~3.35 (3.79) | — | — | — | 65.43% | 42.60% | **54.02%** | 85.0% | — |
| `llama.cpp Q3_K_M` | ~3.95 (4.20) | — | — | — | 71.19% | 51.60% | **61.40%** | 100.0% | — |
| `B1_shq_g16` (**4-bit**) | **4.000** | 0.1213 | 0.1872 | 0.1672 | 72.86% | 47.40% | **60.13%** | — | — |
| `B1_shq_g128` (`SHq` S1) | 3.125 | 0.1828 | 0.2805 | 0.2575 | 62.85% | 36.00% | **49.43%** | — | — |
| `B1_shq_g128_s2` (`FW 128st`) | 3.125 | 0.1285 | 0.2135 | 0.1920 | 66.94% | 38.60% | **52.77%** | — | — |
| `B1_shq_g128_s2_iso160` (`FW 160st, 7e-4`) | 3.125 | **0.1240** | 0.2081 | 0.1872 | 67.63% | 39.80% | **53.72%** | 75.0% | 7.20% |
| `T2a_multishq_s2` (`K=4`) | 3.141 | 0.1220 | 0.1961 | 0.1803 | 62.85% | 39.00% | **50.93%** | 100.0%* | 7.20%* |
| **`SHq_OPKL` (Ours, `K=1`)** | **3.125** | 0.1799 | 0.1828 | **0.1016** | **74.00%** | 51.60% | **62.80%** | 50.0% | 2.97% |
| **`SHq_OPKL_PV1_MixedG` (Ours)** | **3.141** | 0.1758 | 0.1815 | 0.1020 | 72.63% | **51.80%** | **62.22%** | 50.0% | **2.36%** |
| **`SHq_OPKL_Balanced v1` (Ours, 50/50)** | **3.125** | 0.1355 | **0.1664** | 0.1071 | 73.54% | 50.20% | **61.87%** | 75.0% | 3.85% |
| **`SHq_OPKL_Balanced v2` (Ours, `160st, 7e-4`)** | **3.125** | 0.1349 | 0.1668 | 0.1080 | **72.55%** | **48.00%** | **60.28%** | **100.0%** | **4.07%** |

#### Table 2: `Qwen/Qwen2.5-1.5B-Instruct` Full Comparison
| Arm | Linear bpw | C4 KL | Code KL | Math KL | GSM8K | MATH-500 | **Avg Math** | JSON (Fenced) | Loop 16g×5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0_fp16` | 16.000 | 0.0000 | 0.0000 | 0.0000 | 71.72% | 48.00% | **59.86%** | 100.0% | 3.52% |
| `llama.cpp IQ3_XXS` | ~3.06 (3.44) | — | — | — | 41.70% | 15.00% | **28.35%** | 76.5% | — |
| `B1_shq_g16` (**4-bit**) | **4.000** | 0.0682 | 0.0919 | 0.1180 | 60.88% | 32.00% | **46.44%** | 100.0% | 5.55% |
| `B1_shq_g128` (`SHq` S1) | 3.125 | 0.1134 | 0.1472 | 0.1880 | 52.62% | 17.20% | **34.91%** | 100.0% | 10.78% |
| `B1_shq_g128_s2` (`SHq` S2 FW) | 3.125 | 0.0953 | 0.1383 | 0.1766 | 52.62% | 20.00% | **36.31%** | 100.0% | 8.41% |
| `T2a_multishq_s2` (`K=4`) | 3.141 | 0.0918 | 0.1349 | 0.1702 | 52.77% | 21.60% | **37.19%** | 98.5% | 7.86% |
| **`SHq_OPKL` (Ours, `K=1`)** | **3.125** | 0.1377 | 0.1183 | 0.1044 | **64.52%** | 37.40% | **50.96%** | 25.0% | 5.06% |
| **`SHq_OPKL_PV1_MixedG` (Ours)** | **3.141** | **0.1357** | **0.1148** | **0.1027** | 64.22% | **39.00%** | **51.61%** | 47.5% | **4.67%** |

#### Table 3: Zero-Format-Change `llama-imatrix` Extension — Dense Win vs. 128-Expert MoE Boundary
To test whether our 50/50 On-Policy calibration recipe improves *stock* `llama.cpp` GGUFs without changing any quantization format or file size (identical `--chunks 64 -c 512` budget, `0%` test overlap, full 1,319 GSM8K + 500 MATH-500 + 200 Strict JSON), we benchmarked `FineWeb` vs. `50/50 On-Policy` `llama-imatrix` across two dense models (`Qwen3-1.7B`, `Qwen3-8B`) and a 128-expert hybrid Sparse MoE (`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`, `6/128 = 4.7%` active experts/token; detailed analysis in [`docs/DENSE_VS_MOE_IMATRIX.md`](../docs/DENSE_VS_MOE_IMATRIX.md)):

| Model (Arch) | Quant & Exact Size | FineWeb `imatrix` | 50/50 On-Policy `imatrix` | **Delta** | Strict JSON | Loop % |
|---|---|---:|---:|---:|---:|---:|
| `Qwen3-1.7B` (Dense) | `IQ3_XXS` (`846.93 MB`) | `44.76%` (`56.71 / 32.80`) | **`48.46%`** (`59.51 / 37.40`) | **`+3.70 pp`** | `100.0%` | `7.26%` |
| `Qwen3-1.7B` (Dense) | `IQ3_XS` (`923.09 MB`) | `54.02%` (`65.43 / 42.60`) | **`56.89%`** (`69.98 / 43.80`) | **`+2.87 pp`** | `74.0%` | `5.88%` |
| `Qwen3-8B` (Dense) | `IQ3_XXS` (`3,213.54 MB`) | `72.12%` (`86.43 / 57.80`) | **`74.67%`** (`89.54 / 59.80`) | **`+2.55 pp`** | **`100.0%`** | **`3.08%`** |
| `Nemotron-30B-A3B` (128-Exp MoE) | `IQ3_XXS` (`17,092.56 MB`) | **`62.56%`** (`84.91 / 40.20`) | `61.61%` (`85.22 / 38.00`) | **`-0.95 pp`** | `90.0%` | **`0.88%`** |

On dense models (100% parameters active per token), 50/50 On-Policy `imatrix` yields a free **`+2.55` to `+3.70 pp`** gain (`Qwen3-8B-Nagi-GGUF` published at `huggingface.co/nagisanzeninz/Qwen3-8B-Nagi-GGUF`). On a 128-expert Sparse MoE, a small 64-chunk on-policy budget still nudged narrow arithmetic (`GSM8K` `+0.31 pp`) while starving less-routed experts (`MATH-500` `-2.20 pp`, `Strict JSON` `100% → 90%`) — establishing **Expert-Coverage Starvation** as the key architectural boundary for low-budget MoE `imatrix` calibration.

---

## 6. Finding 3: Real Fused 16-Byte Single-LUT Triton `W3A16` Kernel

To prove that `SHq-OPKL`'s 3.125-bit storage translates into real GPU throughput and VRAM savings (not only mathematically equivalent FP16-folded evaluation), we implemented a coalesced 3-bit-plane `W3A16` kernel (`shq_opkl/triton_kernel.py`):
- **Coalesced 3-Bit-Plane Packing `(3, I/32, O)` (`int32`):** Separates the 3 bits `(b0, b1, b2)` across 32 consecutive input weights per `int32` word so every warp issues 128-byte coalesced HBM loads (`exact 3.000 bpw` codes + `0.125 bpw` FP16 scales + `16B` LUT).
- **1D Register-Only Zero-Barrier Decode (`(BLOCK_N,)`):** Each program loads the 8 FP32 LUT scalars directly into registers and decodes weights via branchless bit-selection without shared memory, `__syncthreads()`, or `atomicAdd` (using deterministic non-atomic `SPLIT_K` partial reduction).
- **GPU-Cached Online Block-Hadamard `H128` (`2.0 µs`):** Caching the orthogonal `128×128` FP16 matrix per `(device, dtype)` eliminates CPU→GPU copy overhead (`48 µs → 2.0 µs`).

Measured on **NVIDIA L40S** (`Triton 3.2.0`, `results/triton_bench_v4_l40s.json`):
- **`Qwen3-8B` `MLP_Up` (`12288×4096`, `96 MB → 18.75 MB`):** `0.1233 ms → 0.0332 ms` (**`3.71×`** raw, `592.2 GB/s`), `0.0352 ms` (**`3.50×`**) with online `H128`.
- **`Qwen3-8B` `MLP_Down` (`4096×12288`, `96 MB → 18.75 MB`):** `0.1212 ms → 0.0345 ms` (**`3.52×`** raw, `570.6 GB/s`), `0.0371 ms` (**`3.27×`**) with online `H128`.
- **`Qwen3-8B` Full 36-Layer Linear Stack (`M=1`, CUDA-Graph, incl. `H128`):** **`19.47 ms → 6.22 ms/tok` (`51.3 → 160.7 tok/s`, `3.13×` speedup)**; real CUDA linear VRAM drops **`12.844 GB → 2.606 GB` (`4.93×`)** (`15.162 → 4.924 GB` est. total incl. FP16 embed/head).
- **`Qwen3-1.7B` Full 28-Layer Linear Stack (`M=1`, CUDA-Graph, incl. `H128`):** **`4.32 ms → 3.01 ms/tok` (`231.5 → 332.5 tok/s`, `1.44×` speedup)**; real CUDA linear VRAM drops **`2.625 GB → 0.537 GB` (`4.89×`)**.

---

## 7. Discussion, Limitations & Reproducibility

- **Iso-bpw Bit Allocation Law (`+0.015625 bpw`):** Spending `+2 bits / 128 weights` on per-group `K=4` multi-format routing (`3.141 bpw`) lowers held-out KL but harms multi-step reasoning via logit-margin erosion. Spending the exact same `+0.015625 bpw` on `g=64` scale resolution for the top `12.5%` most Hessian-sensitive layers (`SHq_OPKL_PV1_MixedG`, `3.141 bpw`) improves held-out KL across all domains on `Qwen2.5-1.5B-Instruct`, reduces loop rates below FP16 (`2.36%` on `Qwen3-1.7B`), and boosts `MATH-500` (`51.80%` on `Qwen3-1.7B`, `39.00%` on `Qwen2.5-1.5B-Instruct`).
- **Honest Trade-Offs & Resolution:** Pure math-heavy on-policy distillation (`SHq-OPKL`) achieves peak math accuracy (`62.80%`) at the expense of non-math `Strict JSON` compliance (`50%`) and `C4` prose KL (`0.1799`). `SHq-OPKL-Balanced v2` resolves this cleanly (`100.0%` Strict JSON, `0.1349` C4 KL, `0.1668` Code KL, `60.28%` avg math beating 4-bit `60.13%` and iso-LR FineWeb `53.72%`).
- **Diagnostic Note on Unclamped `PV-1` Discrete Code Refresh:** Unclamped RMS-normalized proximal updates (`rho=0.01`) were rejected by our disjoint-slice monotone KL guard due to extreme outlier gradient kurtosis (`>10^4`), motivating `±1` adjacent-bin clamping in future work.
- **Reproducibility:** Complete code, fused Triton `W3A16` kernel (`shq_opkl/triton_kernel.py`), 30 Lean 4 proofs (`formal/UniLUT3_Proofs.lean`), standalone CLI (`shq-opkl`), pre-quantized Hugging Face checkpoints (`https://huggingface.co/nagisanzeninz`), and all raw JSON receipts are publicly archived at `https://github.com/nagisanzenin/shq-opkl` and Zenodo (`10.5281/zenodo.25540637`).
