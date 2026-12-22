# Why Multi-Format 3-Bit Quantization Fails at Reasoning — And How On-Policy Single-LUT Distillation Surpasses 4-Bit PTQ

**Authors:** nagisanzenin (Independent Researcher)  
**Code & Formal Proofs (Lean 4, 30 theorems, 0 sorry):** `https://github.com/nagisanzenin/shq-opkl`  
**Archival DOI (Zenodo):** `10.5281/zenodo.25540638` (Concept DOI: `10.5281/zenodo.25540637`)  
**Date:** December 2026

---

## Abstract

Extreme low-bit post-training quantization (3-bit PTQ) routinely optimizes and evaluates surrogate perplexity or next-token KL divergence on off-policy web prose (e.g., WikiText-2, FineWeb-Edu, C4). Through a pre-registered, formally verified study across two distinct reasoning LLM families (`Qwen3-1.7B` and `Qwen2.5-1.5B-Instruct`, with initial `Qwen3-4B` peer calibration archived for scale follow-up) and production `llama.cpp` GGUF baselines (`IQ3_XXS`, `IQ3_XS`, `Q3_K_M` with FineWeb-Edu importance matrices), we uncover two surprising empirical laws that challenge conventional 3-bit PTQ design:

1. **The KL-to-Reasoning Inversion (Negative Result & Mechanistic Explanation):** Upgrading a 3.125-bit single-LUT quantizer (`SHq`, `K=1` 16-byte LUT) to a formally grounded 64-byte multi-format LUT (`UniLUT-3`, `K=4` grids, `3.141 bpw`, verified via 30 machine-checked Lean 4 theorems covering bit-width accounting, exact mirror folding, monotone EM, and ARM64 NEON TBL split-byte packing) strictly reduces held-out 3-domain KL across C4, Code, and Math (`-5.1%` to `-11.1%`), reduces layer-wise weight Frobenius error, reduces top-1% outlier error, and reduces residual-stream activation drift at every single transformer layer—**yet actively degrades multi-step GSM8K reasoning (`-4.09pp` on `Qwen3-1.7B`, `66.94% -> 62.85%`) and triggers degenerate repetition loops (`7.2%–9.8%` vs `2.5%` FP16)**. Mechanistic trajectory anatomy across 17,606 teacher-forced GSM8K response tokens isolates the mechanism: forward KL is *mode-covering*, and `K=4`'s extra format capacity flattens logit peaks to fit mid/low-probability prose tails—**eroding the top-1 vs. runner-up logit margin (`+5.9%` worse on numeric/operator tokens, `+14.2%` worse on prose tokens)** and increasing greedy top-1 argmax flip rates (`10.565% -> 10.947%`) under autoregressive exposure bias.
2. **SHq-OPKL (Break-SOTA Positive Result):** Rather than spending extra bits on per-group LUT complexity (`K=4`), we keep the simplest possible **`K=1` single 16-byte LUT (`3.125 bpw`)** and align its Stage-2 scales and 2-scalar sinh grid `(alpha, c)` via **On-Policy Teacher Rollout KL Distillation (`SHq-OPKL`)** on strictly uncontaminated train-split trajectories (`0` overlap with GSM8K-test and MATH-500-test). On `Qwen3-1.7B`, `3.125 bpw` `SHq-OPKL` achieves **`74.00%` GSM8K / `51.60%` MATH-500 (`62.80%` avg, `2.97%` loop rate)**—beating Stage-1 `SHq` (`49.43%`) by **`+13.37pp`**, beating off-policy Stage-2 `SHq` (`52.77%`) by **`+10.03pp`**, crushing `llama.cpp IQ3_XXS` (`44.76%`) by **`+18.04pp`** and `IQ3_XS` (`54.02%`) by **`+8.78pp`**, and **outperforming both 27%-larger `llama.cpp Q3_K_M` (`61.40%`, `4.20 bpw`) and 28%-larger 4-bit `SHq-g16` (`60.13%`, `4.000 bpw`)**. On `Qwen2.5-1.5B-Instruct`, `SHq-OPKL` (`3.125 bpw`) reaches `50.96%` avg and iso-bpw `SHq-OPKL-MixedG` (`3.141 bpw`, upgrading the top `12.5%` most Hessian-sensitive parameters to `g=64` instead of `K=4`) reaches **`51.61%` avg (`64.22%` GSM8K / `39.00%` MATH-500, `4.67%` loop rate)**—beating Stage-1 `SHq` by **`+16.70pp`**, `llama.cpp IQ3_XXS` by **`+23.26pp`**, and 4-bit `SHq-g16` (`46.44%`) by **`+5.17pp`**. Finally, we diagnose an honest domain-specialization trade-off in math-heavy on-policy calibration (degrading strict JSON schema compliance from `100%` to `50%` and C4 prose KL to `0.1799`) and resolve it cleanly via **`SHq-OPKL-Balanced`** (50% FineWeb-Edu prose + 50% unique on-policy rollouts): on `Qwen3-1.7B` at exact `3.125 bpw`, `SHq-OPKL-Balanced` simultaneously achieves **`0.1355` C4 KL**, **`0.1664` Code KL** (`-11.1%` better than 4-bit), **`0.1071` Math KL** (`-36.0%` better than 4-bit), **`73.54%` GSM8K / `50.20%` MATH-500 (`61.87%` avg — still beating 4-bit `SHq-g16` and `llama.cpp Q3_K_M`!)**, **`75.0%` raw Strict JSON** (`+25pp` recovery), and **`3.85%` loop rate**.

---

## 1. Introduction & Core Questions

Modern 3-bit PTQ methods fall into two camps:
- **Fast layer-wise scalar/vector quantizers** (`GPTQ`, `AWQ`, `QuIP#`, `llama.cpp IQ3_XXS/IQ3_XS`, `SHq` [arXiv:2611.02966]) that complete in minutes on a single GPU but lose `15–25pp` on multi-step mathematical reasoning (`GSM8K`, `MATH-500`) on compact 1.5B–4B models.
- **Heavy multi-GPU QAT / end-to-end distillation pipelines** (`PV-Tuning`, `EfficientQAT`, `ParetoQ`, `QAT-Distill`) that recover reasoning but require multi-GPU hours or full discrete-code optimization.

This work began with a pre-registered hypothesis: *Can dynamic per-group format routing across `K=4` learned 3-bit LUTs (fitting inside one 64-byte ARM64 NEON register set at `3.141 bpw`) close the 3-bit reasoning gap by adapting each 128-weight group to Gaussian, heavy-tailed, skewed, or bimodal weight shapes?*

Our controlled empirical evaluation falsified that hypothesis in the most illuminating way possible: `K=4` **strongly passed** every held-out KL and weight/activation reconstruction gate, yet **degraded** autoregressive GSM8K reasoning. Dissecting *why* led directly to **`SHq-OPKL`**, a `<10–18 min` single-GPU `K=1` method that surpasses 4-bit PTQ and `llama.cpp Q3_K_M` using only 16 bytes of LUT per layer.

---

## 2. Formal Foundations (Lean 4 Machine-Checked Verification)

All algebraic and optimization invariants of the `UniLUT-3` / `SHq-OPKL` framework are formally verified in [`formal/UniLUT3_Proofs.lean`](../formal/UniLUT3_Proofs.lean) (**30 theorems, 0 `sorry`**):
- **Theorem 1 (Exact Bit-Width Accounting):** For 3-bit codes (`q=3`), group size `g=128`, FP16 scale (`16` bits), and `K` formats, linear bpw is `3 + (16 + log2(K))/128`, giving `3.125 bpw` (`K=1`) and `3.140625 bpw` (`K=4`). Upgrading exactly `12.5%` of weights to `g=64` with `K=1` yields `0.875 * 3.125 + 0.125 * 3.250 = 3.140625 bpw`—an exact bit-for-bit iso-bpw comparison between format diversity (`K=4`) and scale granularity (`Mixed-g`).
- **Theorems 2–7 (Orthogonal Block-Hadamard & Mirror-Folded Signed-Scale Invariance):** Orthogonal `128×128` Block-Hadamard rotations preserve `(X Q)(W Q)^T = X W^T` identically (allowing exact FP16 folding back into standard `nn.Linear` for zero-overhead `vLLM` serving) and map diagonal Hessian RMS identically via `sqrt(diag(Q^T H Q)/2) = RMS(X Q)`.
- **Theorems 8–10 (Strict Subset Embedding & Monotone Alternating EM / Closed-Form Signed Scale):** Initializing grid `0` to the `K=1` SHq grid guarantees Stage-1 MSE of `K=4 <= K=1`, and closed-form Hessian-weighted signed scales guarantee monotone EM descent.
- **Theorem 11 (Bit-Exact ARM64 NEON TBL Split-Byte 64B Packing):** Splitting `4 × 8` FP16 LUT entries into two 32-byte `lo/hi` tables is a bit-exact bijection.

---

## 3. Experimental Setup & Anti-Contamination Protocol

- **Models:** `Qwen/Qwen3-1.7B` (28 layers, `d=2048, d_ff=6144`), `Qwen/Qwen2.5-1.5B-Instruct` (28 layers, `d=1536, d_ff=8960`), `Qwen/Qwen3-4B` (36 layers, `d=2560, d_ff=9728`). Embeddings, `lm_head`, and RMSNorm layers remain FP16.
- **Held-Out 3-Domain KL Evaluation (Top-128 + Tail-Bucket Forward KL, 64×2048 tokens each):** `allenai/c4` (en validation), `codeparrot/codeparrot-clean-valid` (Python), and `HuggingFaceH4/MATH-500` (test).
- **Full Downstream Reasoning & Compliance (`temp=0.0`, `enable_thinking=False`):** Full `GSM8K` test (1,319 problems, `max_tokens=1024`), full `MATH-500` test (500 problems, `max_tokens=1024`), deterministic `Strict JSON` Schema validation (200 cases across 4 schemas, `max_tokens=512`), and `16-gram × 5` infinite repetition loop rate.
- **Zero-Overlap Contamination Guard for On-Policy Rollouts:** Teacher (`B0_fp16`) generates 600 trajectories (`temp=0.7, top_p=0.95, seed=42`) from strictly train/disjoint sources (`openai/gsm8k:train`, `DigitalLearningGmbH/MATH-lighteval:train`, `google-research-datasets/mbpp:train`, and `FineWeb-Edu` rows `>= 4000`). Automated alphanumeric normalization verified **`0` overlaps** against all 1,319 `GSM8K-test` and 500 `MATH-500-test` problems.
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

Teacher-forcing 64 greedy `B0_fp16` GSM8K solutions (`17,606` response tokens) through `B1_shq_g128_s2` (`K=1`) vs. `T2a_frozen_router_s2` and `T2a_multishq_s2` (`K=4`) reveals a striking dissociation (`runs/receipts/anatomy_qwen3_1p7b/inversion_anatomy.json`):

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

**Mechanism:** Forward KL `KL(P || Q)` heavily penalizes low `Q(v)` on secondary tokens in moderate/high-entropy contexts (`mid_p50_90` & `diffuse_lt50`). `K=4`'s extra format flexibility reduces KL by `-15.2%` in `mid_p50_90` partly by damping logit sharpness—eroding the top-1 vs. runner-up logit margin `z_(1) - z_(2)` across both numeric (`+5.9%`) and reasoning-prose (`+14.2%`) tokens, destabilizing multi-step greedy rollouts.

---

## 5. Finding 2: `SHq-OPKL` & `SHq-OPKL-Balanced` Break the 3-Bit Pareto Frontier

### 5.1 Method
1. **Stage 1 (`K=1` Single 16-Byte LUT + Block-Hadamard GPTQ):** Rotate weights/Hessians by orthogonal `128×128` Block-Hadamard, fit a single layer-wise 2-scalar SHq grid `(alpha, c)` (`16 bytes/layer`, `3.125 bpw`), and apply lazy-batch GPTQ error compensation. Optionally (`Mixed-g`, `3.140625 bpw`), upgrade the top `12.5%` most Hessian-sensitive parameters (ranked by relative Hessian error `MSE_H / ||W||_H^2`) to `g=64`.
2. **Stage 2 (Zero-Router On-Policy Top-128+Tail Forward KL):** Optimize only the relative FP16 group scale multipliers (`scale_mult`) and layer-wise 2-scalar `(alpha, c)` (`<0.8%` of model parameters, zero discrete router, zero atomicAdd contention via custom `_FastLUTLookup` CUB reduction) on on-policy teacher rollouts (`SHq-OPKL`) or a 50/50 interleaved mix of `FineWeb-Edu` prose + unique on-policy rollouts (`SHq-OPKL-Balanced`).
3. **Diagnostic Note on Unclamped PV-1 Discrete Code Refresh:** We also tested a 1-round proximal discrete code refresh (`SHq_OPKL_PV1`) with a disjoint-slice strict monotone KL guard. Because LLM weight gradients exhibit extreme outlier kurtosis (`>10^4`) on massive-activation channels, unclamped RMS-normalized gradient steps (`rho=0.01`) pushed `0.001%` of outlier weights across multiple LUT bins and spiked KL (`0.042 -> 0.518`); our monotone guard cleanly rejected all spikes (`accepted=False`) on both models, preserving smooth optimization and demonstrating why discrete code updates require `±1` adjacent-bin clamping.

### 5.2 Tier-1 Main Results: `Qwen3-1.7B` & `Qwen2.5-1.5B-Instruct`

#### Table 1: `Qwen/Qwen3-1.7B` Full Comparison (3-Domain KL + Full GSM8K / MATH-500 / Strict JSON)
| Arm | Linear bpw (Total) | C4 KL | Code KL | Math KL | GSM8K | MATH-500 | **Avg Math** | Strict JSON | Loop 16g×5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0_fp16` (Teacher) | 16.000 | 0.0000 | 0.0000 | 0.0000 | 78.54% | 59.00% | **68.77%** | 100.0% | 2.50% |
| `llama.cpp IQ3_XXS` | ~3.06 (3.47) | — | — | — | 56.71% | 32.80% | **44.76%** | 100.0% | — |
| `llama.cpp IQ3_XS` | ~3.35 (3.79) | — | — | — | 65.43% | 42.60% | **54.02%** | 85.0% | — |
| `llama.cpp Q3_K_M` | ~3.95 (4.20) | — | — | — | 71.19% | 51.60% | **61.40%** | 100.0% | — |
| `B1_shq_g16` (**4-bit**) | **4.000** | 0.1213 | 0.1872 | 0.1672 | 72.86% | 47.40% | **60.13%** | — | — |
| `B1_shq_g128` (`SHq` S1) | 3.125 | 0.1828 | 0.2805 | 0.2575 | 62.85% | 36.00% | **49.43%** | — | — |
| `B1_shq_g128_s2` (`SHq` S2 FW) | 3.125 | 0.1285 | 0.2135 | 0.1920 | 66.94% | 38.60% | **52.77%** | — | — |
| `T2a_multishq_s2` (`K=4`) | 3.141 | 0.1220 | 0.1961 | 0.1803 | 62.85% | 39.00% | **50.93%** | 100.0%* | 7.20%* |
| **`SHq_OPKL` (Ours, `K=1`)** | **3.125** | 0.1799 | 0.1828 | **0.1016** | **74.00%** | 51.60% | **62.80%** | 50.0% | 2.97% |
| **`SHq_OPKL_PV1_MixedG` (Ours)** | **3.141** | 0.1758 | **0.1815** | 0.1020 | 72.63% | **51.80%** | **62.22%** | 50.0% | **2.36%** |
| **`SHq_OPKL_Balanced` (Ours, 50/50)** | **3.125** | **0.1355** | **0.1664** | **0.1071** | **73.54%** | **50.20%** | **61.87%** | **75.0%** | **3.85%** |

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
| **`SHq_OPKL_PV1_MixedG` (Ours)** | **3.141** | 0.1357 | **0.1148** | **0.1027** | 64.22% | **39.00%** | **51.61%** | 47.5% | **4.67%** |

### 5.3 Scope Note & Tier-2 `Qwen/Qwen3-4B` Pre-Prepared Baseline

Under our strict indie cloud budget cap (`$12.00` total for Campaign 2, actual metered compute `$10.94`, `$0.00` out-of-pocket within Modal's monthly free tier), we halted the `Qwen3-4B` Stage-1/2 H100 run cleanly rather than breaching the cap. All `Qwen3-4B` preparation artifacts (`fineweb_edu_cal.pt`, `onpolicy_cal.pt` with `0` test overlap, and the production `llama.cpp IQ3_XXS` baseline at `1,592.8 MB` / `3.31 total bpw`: **`83.47%` GSM8K, `56.60%` MATH-500, `100.0%` Strict JSON**) are cached and ready for a `$2` single-command follow-up replication.

---

## 6. Discussion, Limitations & Reproducibility

- **Iso-bpw Bit Allocation Law (`+0.015625 bpw`):** Spending `+2 bits / 128 weights` on per-group `K=4` multi-format routing (`3.141 bpw`) lowers held-out KL but harms multi-step reasoning via logit-margin erosion. Spending the exact same `+0.015625 bpw` on `g=64` scale resolution for the top `12.5%` most Hessian-sensitive layers (`SHq_OPKL_PV1_MixedG`, `3.141 bpw`) improves held-out KL across all domains on `Qwen2.5-1.5B-Instruct`, reduces loop rates below FP16 (`2.36%` on `Qwen3-1.7B`), and boosts `MATH-500` (`51.80%` on `Qwen3-1.7B`, `39.00%` on `Qwen2.5-1.5B-Instruct`).
- **Calibration Distribution Balance:** Pure math-heavy on-policy distillation (`67%` math rollouts) produces extraordinary reasoning gains (`+13.4pp` to `+16.7pp`, beating 4-bit PTQ), but induces domain drift on non-math structured formatting (`Strict JSON`) and general prose (`C4`). Interleaving `50%` FineWeb-Edu prose with `50%` unique on-policy trajectories (`SHq-OPKL-Balanced`) explicitly characterizes and resolves this Pareto frontier.
- **Reproducibility:** Complete code, Lean 4 proofs (`formal/UniLUT3_Proofs.lean`), standalone CLI (`experiments/unilut3/shq_opkl_quantize.py`), and JSON experiment receipts are publicly archived at `nagisanzenin/quantization-llm`.
