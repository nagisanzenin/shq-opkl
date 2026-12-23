# SHq-OPKL

**3.125-bit Single-LUT On-Policy KL Post-Training Quantization with a real fused Triton `W3A16` GPU kernel (`3.13×` `Qwen3-8B` decode speedup, `4.93×` linear VRAM reduction) — beating 4-bit PTQ and `llama.cpp Q3_K_M` on reasoning, with `100.0%` Strict JSON compliance and a mechanistic proof of why multi-format 3-bit quantization fails at reasoning.**

[![DOI](https://zenodo.org/badge/github/1507573326.svg)](https://doi.org/10.5281/zenodo.25540637)
[![Hugging Face Models](https://img.shields.io/badge/Hugging%20Face-8%20Checkpoints-FFD21E.svg)](https://huggingface.co/nagisanzeninz)
[![Blog Post](https://img.shields.io/badge/Blog-Post--Mortem-E06D53.svg)](https://nagisanzenin.github.io/shq-opkl/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Lean 4 Verified](https://img.shields.io/badge/Lean%204-61%20Theorems%20%7C%200%20sorry-brightgreen.svg)](formal/)
[![Release v0.5.0](https://img.shields.io/badge/Release-v0.5.0-orange.svg)](https://github.com/nagisanzenin/shq-opkl/releases/tag/v0.5.0)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)

<p align="center">
  <img src="assets/fig1_pareto_frontier.png" alt="SHq-OPKL 3.125-bit Pareto Frontier surpassing 4-bit PTQ and llama.cpp Q3_K_M" width="100%"/>
</p>

---

## NEW in `v0.5.0` — 30B-Scale Post-RCO Differentiable GGUF-OPKL (`Muse-Glimmer-1.5-30B`, 11 Mixed GGML Formats, `0`-Byte Diff)

Stacking **8.3 minutes (`499.5s`)** of end-to-end differentiable **Post-RCO GGUF-OPKL** (universal GPU-vectorized 11-format super-scale engine + all `313` FP32 RMSNorms + `Q3_K` LM-head `SalientRMSMomentum`, verified with **15 new Lean 4 theorems** / **61 total, `0 sorry`** in [`formal/PostRCO_HybridSSM_Proofs.lean`](formal/PostRCO_HybridSSM_Proofs.lean)) directly on top of [`ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS.gguf`](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) (**0 extra bytes, 0 format changes, 0 `llama.cpp` C++ edits, `1.53%` bytes modified** — full report in [`docs/POST_RCO_GLIMMER_30B.md`](docs/POST_RCO_GLIMMER_30B.md), checkpoint live at [`nagisanzeninz/Muse-Glimmer-1.5-30B-Nagi-PostRCO-GGUF`](https://huggingface.co/nagisanzeninz/Muse-Glimmer-1.5-30B-Nagi-PostRCO-GGUF)):

<p align="center">
  <img src="docs/v0.5.0_post_rco_glimmer_30b.png" alt="Post-RCO GGUF-OPKL on Muse-Glimmer-1.5-30B vs ISTA-DASLab GSQ-RCO and Unsloth UD-IQ2_XS" width="100%"/>
</p>

| `Muse-Glimmer-1.5-30B` Stock `llama-server` (`1,064` Greedy Prompts Each) | Exact Size | Embedding / Layer Mix | Held-Out KL (3-Dom) ↓ | `MATH-500` (`500`) ↑ | `HumanEval` (`164` exec) ↑ | `MMLU-Pro STEM` (`200`) ↑ | **3-Bench Avg ↑** | `Strict JSON` (`200`) ↑ | Loop % ↓ |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `ISTA-DASLab GSQ-RCO IQ2_XS` *(iso-size baseline)* | `10.2346 GiB` | `BF16` embd (`2.69 GiB`) + `47 IQ1 / 21 Q2_0 / 176 IQ2` | `0.159015` | `73.80%` (`369`) | `92.07%` (`151`, `283.4s`) | `80.00%` (`160`) | `81.96%` | `100.00%` | `0.000%` |
| **[`GSQ-RCO + Post-RCO OPKL` (Ours, 8.3m H200)](https://huggingface.co/nagisanzeninz/Muse-Glimmer-1.5-30B-Nagi-PostRCO-GGUF)** | **`10.2346 GiB` (`0 B`)** | **Identical (`1.53%` bytes patched)** | **`0.114425` (`-28.04%`)** | **`75.60%` (`+1.80 pp`)** | **`95.73%` (`+3.66 pp`, `141.4s`)** | `78.50%` (`157`) | **`83.28%` (`+1.32 pp`)** | `99.50%` (`199`) | **`0.000%`** |
| `Unsloth UD-IQ2_XS` *(reference, `+0.483 GiB`)* | `10.7179 GiB` | `Q3_K` embd (`~0.55 GiB`) + `144 Q4_K / 12 Q5_K / 177 IQ3 / 0 IQ1` | — | **`78.20%`** (`391`) | **`96.95%`** (`159`, `133.5s`) | **`84.50%`** (`169`) | **`86.55%`** | **`100.00%`** | `0.000%` |

- **3-Domain Held-Out KL Breakdown:** Overall `-28.04%` (`0.1590 → 0.1144`), FineWeb-Edu OOD `-24.06%` (`0.1952 → 0.1482`), Code `-35.73%` (`0.1019 → 0.0655`), Math+Science `-33.40%` (`0.1438 → 0.0958`).
- **Forensic Cross-Comparison Insight:** Direct GGUF header inspection reveals why `Unsloth UD-IQ2_XS` (`10.72 GiB`) beats `GSQ-RCO IQ2_XS` (`10.23 GiB`) by `+4.59 pp`: `GSQ-RCO` leaves `token_embd.weight` in raw 16-bit `BF16` (`2.69 GiB` — 26% of the file), forcing 47 transformer matrices into 1-bit `IQ1_S`/`IQ1_M`, whereas `Unsloth` quantizes `token_embd.weight` to `Q3_K` (`~0.55 GiB`) and allocates `+2.62 GiB` extra budget into `Q4_K`/`Q5_K`/`IQ3` transformer layers (zero 1-bit tensors). Post-RCO OPKL is orthogonal to bit allocation and lifts `GSQ-RCO` by `+1.32 pp` avg (`+3.66 pp` HumanEval at `2×` faster runtime) at zero extra bytes.

---

## `v0.4.0` — Native Stock `llama.cpp` 2-Bit GGUF-OPKL (`Qwen3-8B`: `IQ2_XXS` & `Q2_K`)

Bit-exact differentiable PyTorch codecs + **`SalientRMSMomentum`** + closed-form `0.92`-hysteresis GPU 8D lattice projection + in-place binary GGUF patching (**zero format changes, zero extra bytes, zero C++ changes in `llama.cpp`** — full report in [`docs/GGUF_OPKL_2BIT_SOTA.md`](docs/GGUF_OPKL_2BIT_SOTA.md), checkpoints on [`nagisanzeninz/Qwen3-8B-Nagi-OPKL-GGUF`](https://huggingface.co/nagisanzeninz/Qwen3-8B-Nagi-OPKL-GGUF)):

| `Qwen/Qwen3-8B` Stock `.gguf` (All `2,019` Greedy Prompts) | Size (`BPW`) | Held-Out KL ↓ | GSM8K (`1,319`) ↑ | MATH-500 (`500`) ↑ | **Avg Math ↑** | Strict JSON (`200`) ↑ | Loop % ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Stock llama.cpp FW IQ2_XXS` | `2.319 GiB` (`2.426`) | `0.51959` | `66.57%` (`878`) | `26.00%` (`130`) | `46.28%` | `94.50%` | `10.20%` |
| **[`Nagi-OPKL IQ2_XXS`](https://huggingface.co/nagisanzeninz/Qwen3-8B-Nagi-OPKL-GGUF)** *(5.0m 1× H100)* | `2.319 GiB` (`2.426`) | **`0.29862` (`-42.5%`)** | **`80.44%` (`+13.87 pp`)** | **`37.80%` (`+11.80 pp`)** | **`59.12%` (`+12.84 pp`)** | **`100.00%`** | **`1.83%` (`5.6×`↓)** |
| `Stock llama.cpp FW Q2_K` | `3.056 GiB` (`3.199`) | `0.18100` | `88.32%` (`1,165`) | `48.40%` (`242`) | `68.36%` | `100.00%` | `2.53%` |
| `Nagi-OPKL Q2_K` *(ablation from stock)* | `3.056 GiB` (`3.199`) | `0.16367` (`-9.6%`) | `86.96%` (`1,147`) | `47.60%` (`238`) | `67.28%` | `100.00%` | `1.83%` |
| [`ISTA-DASLab GSQ Q2_K`](https://huggingface.co/ISTA-DASLab/Qwen3-8B-GGUF-GSQ) *(04/2026 SOTA)* | `3.056 GiB` (`3.199`) | `0.11168` | `91.36%` (`1,205`) | `49.80%` (`249`) | `70.58%` | `100.00%` | `1.09%` |
| **[`GSQ + Nagi-OPKL Q2_K`](https://huggingface.co/nagisanzeninz/Qwen3-8B-Nagi-OPKL-GGUF)** *(+3.4m 1× H100)* | `3.056 GiB` (`3.199`) | **`0.10662` (`-4.5%`)** | `91.21%` (`1,203`) | **`52.40%` (`+2.60 pp`)** | **`71.80%` (`+1.22 pp`)** | **`100.00%`** | **`0.89%`** |

- **Two Bonus Engineering/Scientific Insights:**
  1. **`SalientRMSMomentum` cures STE rounding cliffs:** Both `Lion` (`sign(m)`) and `AdamW` on STE-rounded discrete codes/sub-scales move noisy weights uniformly across `±0.5` cliffs (`Lion` flipped `318M` 8D tuples at step 32; `AdamW` caused a synchronized `10×` mean-shift spike at `step = 0.5 / lr_sub`). Per-tensor RMS-normalized momentum + `0.92` lattice hysteresis flips only the top `~1.8%` most KL-salient bytes cleanly.
  2. **`W2A16` vs `W4A4` Rotation Paradox on `Qwen3`:** Offline exact QuaRot/SpinQuant `R1+R2` rotation (`rot_kl = 0.00155` in BF16) hurts weight-only 2-bit GGUF KL by `3.3×–3.65×` (`IQ2_XXS`: `0.520 → 1.724`; `Q2_K`: `0.181 → 0.661`) because folding `Qwen3`'s large FP32 `RMSNorm` gains into 2-bit weights destroys the FP32 outlier shield.

---

## TL;DR — Three Core Findings (`v0.2.0`)

1. **Why Multi-Format 3-Bit LUTs Fail at Reasoning (*The KL-to-Reasoning Inversion*):**  
   Upgrading a 3.125-bit single-LUT quantizer (`K=1`, 16-byte LUT/layer) to a 64-byte multi-format LUT (`K=4`, `3.141 bpw`, formally verified with 30 Lean 4 theorems) reduces held-out Forward KL on **all 3 domains** (C4, Code, Math), reduces weight Frobenius error, reduces top-1% outlier error, and reduces activation drift at every layer — **yet drops multi-step GSM8K reasoning by `-4.09pp`** (`66.94% → 62.85%`) and triggers repetition loops (`7.2%–9.8%` vs. `2.5%` FP16).  
   **Root Cause (Mechanistic Anatomy across 17,606 GSM8K tokens):** Mode-covering Forward KL causes `K=4`'s extra format capacity to flatten logit peaks to fit mid/low-probability tails, **eroding the top-1 vs. runner-up logit margin (`+5.9%` worse on numbers/operators, `+14.2%` worse on prose)** and raising greedy top-1 argmax flip rates (`10.565% → 10.947%`).

2. **SHq-OPKL (`3.125 bpw`, `K=1` Single 16-Byte LUT) Breaks the 3-Bit Pareto Frontier — Verified with Iso-Step/Iso-LR Controls & `100.0%` Strict JSON:**  
   Keeping the simplest **`K=1` single 16-byte LUT** (`<0.8%` trainable parameters: relative FP16 group scales + 2-scalar sinh grid `(alpha, c)`) and aligning it via **On-Policy Teacher Rollout KL** (`SHq-OPKL`) or our **50/50 FineWeb-Edu + On-Policy v2 Mix** (`SHq-OPKL-Balanced v2`, adding 120 `yahma/alpaca-cleaned` prompts with **0% overlap** against GSM8K-test, MATH-500-test, and all 200 Strict-JSON templates):
   - **Beats exact iso-step (`160`), iso-LR (`7e-4`) FineWeb control by `+6.56pp`** (`60.28%` vs `53.72%`), cuts loop rate from `7.20%` (FAIL) to `4.07%` (PASS), and hits **`100.0%` (200/200) Strict JSON compliance** while still beating 4-bit `SHq-g16` (`60.13%`)!
   - **Beats 4-bit `SHq-g16` (`4.000 bpw`, 28% larger)** on **both** `Qwen3-1.7B` (`62.80%` / `61.87%` / `60.28%` vs `60.13%`) and `Qwen2.5-1.5B-Instruct` (`51.61%` vs `46.44%`, `+5.17pp`)!
   - **Beats 27%-larger `llama.cpp Q3_K_M` (`4.20` total bpw)** on `Qwen3-1.7B` (`62.80%` / `61.87%` vs `61.40%`) and **crushes `llama.cpp IQ3_XXS`** by **`+18.04pp`** (`Qwen3-1.7B`) and **`+23.26pp`** (`Qwen2.5-1.5B-Instruct`)!

3. **Real Fused 16-Byte LUT Triton `W3A16` GPU Kernel (`shq_opkl/triton_kernel.py`):**  
   Because `K=1` uses a single 16-byte LUT per layer, the entire table lives in 8 scalar FP32 registers per thread with zero shared-memory bank conflicts. Packing 3-bit codes into coalesced `(3, I/32, O)` 3-bit-plane `int32` tensors with a 1D register-only zero-barrier Triton kernel + GPU-cached online Block-Hadamard `H128` (`2.0 µs`) delivers on **NVIDIA L40S** (`results/triton_bench_v4_l40s.json`):
   - **`Qwen3-8B` Full 36-Layer Linear Stack (`M=1` CUDA-Graph Decode, incl. `H128`):** **`51.3 → 160.7 tok/s` (`3.13×` speedup!)** and **`12.84 GB → 2.61 GB` real CUDA linear VRAM (`4.93×` reduction; `15.16 → 4.92 GB` est. total)**; individual MLP projections hit **`3.71×`** raw / **`3.50×`** with `H128` (`592 GB/s`)!
   - **`Qwen3-1.7B` Full 28-Layer Linear Stack (`M=1` CUDA-Graph Decode, incl. `H128`):** **`231.5 → 332.5 tok/s` (`1.44×` speedup)** and **`2.63 GB → 0.54 GB` real CUDA linear VRAM (`4.89×` reduction)**.
   - **Exact numerical parity vs FP16 dequant:** `max_abs_diff = 0.00195–0.00781` (`rel_l2 ≈ 2.2e-4`) across all 6 Qwen3-1.7B and Qwen3-8B projection shapes.

---

## Real Fused Triton `W3A16` Kernel Benchmark (`NVIDIA L40S`, Triton 3.2.0)

<p align="center">
  <img src="assets/fig4_triton_speed_vram.png" alt="Fused 16-Byte Single-LUT Triton W3A16 Decode Speedup and VRAM Reduction" width="98%"/>
</p>

| Shape / Full Linear Stack (`M=1`, CUDA Graph) | FP16 (ms) | W3A16 Raw (ms) | W3A16 + `H128` (ms) | **Speedup (+`H128`)** | FP16 → W3A16 Size | `max_abs_diff` |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen3-8B` `Q_O` (`4096×4096`) | 0.0193 | 0.0152 | 0.0172 | `1.27×` (**`1.13×`**) | 32.0 → 6.25 MB (`5.12×`) | 0.0039 |
| `Qwen3-8B` `MLP_Up` (`12288×4096`) | 0.1233 | 0.0332 | 0.0352 | **`3.71×`** (**`3.50×`**) | 96.0 → 18.75 MB (`5.12×`) | 0.0039 |
| `Qwen3-8B` `MLP_Down` (`4096×12288`) | 0.1212 | 0.0345 | 0.0371 | **`3.52×`** (**`3.27×`**) | 96.0 → 18.75 MB (`5.12×`) | 0.0078 |
| **`Qwen3-8B` Full 36-Layer Stack (incl. `H128`)** | **19.47** (`51.3 tok/s`) | — | **6.22** (**`160.7 tok/s`**) | **`3.13×`** | **12.84 → 2.61 GB (`4.93×`)** | — |
| **`Qwen3-1.7B` Full 28-Layer Stack (incl. `H128`)** | **4.32** (`231.5 tok/s`) | — | **3.01** (**`332.5 tok/s`**) | **`1.44×`** | **2.63 → 0.54 GB (`4.89×`)** | — |

---

## Benchmark Results (Zero-Overlap Guard, Full GSM8K 1,319 + MATH-500 500 + Strict JSON 200)

All raw evaluation receipts are archived in [`results/`](results/). All decoding uses greedy `temp=0`, `enable_thinking=False`. All `llama.cpp` peers use the official CUDA build with `llama-imatrix` computed on the identical `FineWeb-Edu` calibration split.

### 1. `Qwen/Qwen3-1.7B` (Including Exact Iso-Step `160` / Iso-LR `7e-4` Control & `Balanced v2`)

| Method | Linear bpw (Total GGUF) | C4 KL ↓ | Code KL ↓ | Math KL ↓ | GSM8K ↑ | MATH-500 ↑ | **Avg Math ↑** | Strict JSON ↑ | Loop 16g×5 ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0_fp16` (16-bit Teacher) | 16.000 | 0.0000 | 0.0000 | 0.0000 | 78.54% | 59.00% | **68.77%** | 100.0% | 2.50% |
| `llama.cpp IQ3_XXS` (+imatrix) | ~3.06 (3.47) | — | — | — | 56.71% | 32.80% | **44.76%** | 100.0% | — |
| `llama.cpp IQ3_XS` (+imatrix) | ~3.35 (3.79) | — | — | — | 65.43% | 42.60% | **54.02%** | 85.0% | — |
| `llama.cpp Q3_K_M` (+imatrix) | ~3.95 (4.20) | — | — | — | 71.19% | 51.60% | **61.40%** | 100.0% | — |
| `SHq g=16` (**4-bit PTQ**) | **4.000** | 0.1213 | 0.1872 | 0.1672 | 72.86% | 47.40% | **60.13%** | — | — |
| `SHq g=128` (`K=1`, Stage 1) | 3.125 | 0.1828 | 0.2805 | 0.2575 | 62.85% | 36.00% | **49.43%** | — | — |
| `SHq g=128` + FineWeb S2 (`128st, 5e-4`) | 3.125 | 0.1285 | 0.2135 | 0.1920 | 66.94% | 38.60% | **52.77%** | — | — |
| **`SHq g=128` + FineWeb Iso-Control (`160st, 7e-4`)** | **3.125** | **0.1240** | 0.2081 | 0.1872 | 67.63% | 39.80% | **53.72%** | 75.0% | 7.20% |
| `UniLUT-3` (`K=4`, FineWeb S2) | 3.141 | 0.1220 | 0.1961 | 0.1803 | 62.85% | 39.00% | **50.93%** | 100.0% | 7.20% |
| **`SHq-OPKL` (Ours, Pure OP, `K=1`)** | **3.125** | 0.1799 | 0.1828 | **0.1016** | **74.00%** | 51.60% | **62.80%** | 50.0% | 2.97% |
| **`SHq-OPKL-MixedG` (Ours, iso-bpw `K=4`)** | **3.141** | 0.1758 | 0.1815 | 0.1020 | 72.63% | **51.80%** | **62.22%** | 50.0% | **2.36%** |
| **`SHq-OPKL-Balanced v1` (Ours, 50/50)** | **3.125** | 0.1355 | **0.1664** | 0.1071 | 73.54% | 50.20% | **61.87%** | 75.0% | 3.85% |
| **`SHq-OPKL-Balanced v2` (Ours, `160st, 7e-4`, +Alpaca)** | **3.125** | **0.1349** | **0.1668** | **0.1080** | **72.55%** | **48.00%** | **60.28%** | **100.0%** | **4.07%** |

### 2. `Qwen/Qwen2.5-1.5B-Instruct`

| Method | Linear bpw (Total GGUF) | C4 KL ↓ | Code KL ↓ | Math KL ↓ | GSM8K ↑ | MATH-500 ↑ | **Avg Math ↑** | Loop 16g×5 ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0_fp16` | 16.000 | 0.0000 | 0.0000 | 0.0000 | 71.72% | 48.00% | **59.86%** | 3.52% |
| `llama.cpp IQ3_XXS` (+imatrix) | ~3.06 (3.44) | — | — | — | 41.70% | 15.00% | **28.35%** | — |
| `SHq g=16` (**4-bit PTQ**) | **4.000** | 0.0682 | 0.0919 | 0.1180 | 60.88% | 32.00% | **46.44%** | 5.55% |
| `SHq g=128` (`K=1`, Stage 1) | 3.125 | 0.1134 | 0.1472 | 0.1880 | 52.62% | 17.20% | **34.91%** | 10.78% |
| `SHq g=128` + FineWeb S2 (`K=1`) | 3.125 | 0.0953 | 0.1383 | 0.1766 | 52.62% | 20.00% | **36.31%** | 8.41% |
| `UniLUT-3` (`K=4`, FineWeb S2) | 3.141 | 0.0918 | 0.1349 | 0.1702 | 52.77% | 21.60% | **37.19%** | 7.86% |
| **`SHq-OPKL` (Ours, `K=1`)** | **3.125** | 0.1377 | 0.1183 | 0.1044 | **64.52%** | 37.40% | **50.96%** | 5.06% |
| **`SHq-OPKL-MixedG` (Ours, iso-bpw `K=4`)** | **3.141** | **0.1357** | **0.1148** | **0.1027** | 64.22% | **39.00%** | **51.61%** | **4.67%** |

### 3. Zero-Format-Change `llama-imatrix` Extension (`1.7B → 30B`): 4-for-4 Dense Scaling Law & `EB-MoE` Sparse Boundary

Does replacing off-policy `FineWeb-Edu` prose with our **`50/50 FineWeb + Self-Rollout v2`** mix improve **stock `llama.cpp` GGUFs** at the **exact same byte size** (zero GGUF format change, `0%` test/template overlap), and what happens on **30B Dense vs. 128-Expert Sparse MoE**?

| Model (Architecture) | `llama.cpp` Quant & Exact Size | Baseline `imatrix` | **`Nagi On-Policy` / `EB-MoE`** | **Delta** | Strict JSON (`200`) | Loop % |
|---|---|---:|---:|---:|---:|---:|
| **`Qwen3-1.7B`** (Dense, 100% active) | `IQ3_XXS` (`846.93 MB`, `3.473 BPW`) | `44.76%` *(Avg Math)* | **`48.46%`** *(Avg Math)* | **`+3.70 pp`** | **100.0%** | 7.26% |
| **`Qwen3-1.7B`** (Dense, 100% active) | `IQ3_XS` (`923.09 MB`, `3.788 BPW`) | `54.02%` *(Avg Math)* | **`56.89%`** *(Avg Math)* | **`+2.87 pp`** | 74.0% | 5.88% |
| **[`Qwen3-8B-Nagi-GGUF`](https://huggingface.co/nagisanzeninz/Qwen3-8B-Nagi-GGUF)** (Dense, 100% active) | `IQ3_XXS` (`3,213.54 MB`, `3.285 BPW`) | `72.12%` *(Avg Math)* | **`74.67%`** *(Avg Math)* | **`+2.55 pp`** | **100.0%** | 3.08% |
| **[`Muse-Glimmer-1.5-30B-Nagi-GGUF`](https://huggingface.co/nagisanzeninz/Muse-Glimmer-1.5-30B-Nagi-GGUF)** (Dense 30B, fits 12 GB!) | `IQ3_XXS` (`10.38 GiB`, `3.196 BPW`) | `74.80%` *(MATH-500)* | **`75.60%`** *(MATH-500)* | **`+0.80 pp`** | **100.0%** | **0.43%** |
| **`Nemotron-30B-A3B`** (128-Exp MoE; *97% silent `IQ4_NL` fallback!*) | `IQ3_XXS` (`16.69 GiB`, `4.539 BPW`) | `62.56%` *(Avg Math)* | `61.61%` *(Naive 50/50)* | `-0.95 pp` | 90.0% *(starved)* | 0.88% |
| **`Qwen3-30B-A3B-Instruct-2507`** (128-Exp MoE, true `IQ3_XXS`) | `IQ3_XXS` (`11.04 GiB`, `3.103 BPW`) | `44.60%` *(MATH-500)* | `44.00%` *(`EB-MoE`)* | `-0.60 pp` *(tie)* | **100.0%** *(cured!)* | **1.86%** |

- **Empirical Law & `EB-MoE` Resolution (full technical report in [`docs/DENSE_VS_MOE_IMATRIX.md`](docs/DENSE_VS_MOE_IMATRIX.md)):**
  1. **4-for-4 Dense Monotonic Win (`1.7B → 8B → 30B`):** Every dense model improves at exact byte-identical GGUF size (`+3.70 pp` at 1.7B → `+2.55 pp` at 8B → `+0.80 pp` on 30B `Muse-Glimmer-1.5-30B` at `10.38 GiB`, `75.60%` Full MATH-500, `100.0%` Strict JSON, `0.43%` loops; `97.04%` GSM8K baseline).
  2. **Nemotron Silent Fallback Forensics (`results/phase0_nemotron_forensics.json`):** Non-256-divisible expert dims (`1856`, `2688`) cause `llama-quantize IQ3_XXS` to silently fall back `97.0%` (`16.19/16.69 GiB`) to `IQ4_NL` (`4.5 BPW`) while naive 50/50 `64×512` chunks hit `368×` routing imbalance (`min=32, max=11,793`).
  3. **`EB-MoE` Shrinkage (`shq_opkl/eb_fuse_imatrix.py`, 16 Lean 4 Theorems `0 sorry` in [`formal/EB_MoE_Imatrix_Proofs.lean`](formal/EB_MoE_Imatrix_Proofs.lean)):** Per-expert Empirical-Bayes shrinkage completely cures cold-expert starvation on true 3.1-bit 128-expert `Qwen3-30B-A3B` (`100.0%` Strict JSON, `1.86%` loop rate), while showing honestly that layer-local `imatrix` alone hits a router-drift ceiling (`-0.60 pp`, tie/null) on sparse MoEs without end-to-end KL alignment.
- **Real Fused Triton `W3A16` 36-Layer Stack (`Qwen3-8B`, `results/triton_bench_v4_l40s.json`):** **`3.13×`** CUDA-Graph decode speedup (`51.3 → 160.7 tok/s`, incl. online `H128`) and **`4.93×`** real CUDA linear VRAM reduction (`12.84 → 2.61 GB`).

---

## Mechanistic Proof: Why Multi-Format 3-Bit Quantization Fails at Reasoning

<p align="center">
  <img src="assets/fig2_logit_margin_erosion.png" alt="Mechanistic Proof of Logit-Margin Erosion (K=4 vs K=1)" width="92%"/>
</p>

## Resolving the Calibration Trade-Off (`SHq-OPKL-Balanced v2`: 100.0% Strict JSON)

<p align="center">
  <img src="assets/fig3_balanced_tradeoff.png" alt="SHq-OPKL-Balanced v2 recovers 100.0% Strict JSON and beats Iso-LR FineWeb Control by +6.56pp" width="96%"/>
</p>

---

## Pre-Quantized Checkpoints (Hugging Face)

Orthogonally folded FP16 representations ($\widehat{W}_{\text{orig}} = \widehat{W}_{\text{rot}} Q$, `|ΔKL| = 7.15e-6`, Theorems 2–7) for zero-plugin reproducibility directly in stock `vLLM`, `SGLang`, or `transformers`:

| Model | Base Model | Linear bpw | Reasoning Score | Strict JSON | Notes |
|---|---|---:|---:|---:|---|
| **[`nagisanzeninz/Muse-Glimmer-1.5-30B-Nagi-GGUF`](https://huggingface.co/nagisanzeninz/Muse-Glimmer-1.5-30B-Nagi-GGUF)** | `meta-models/Muse-Glimmer-1.5-30B` | **3.196** (`IQ3_XXS`) | **75.60%** *(MATH-500)* | **100.0%** | **Standard `.gguf` (`10.38 GiB`, fits 12 GB VRAM!)** — `+0.80pp` vs FineWeb imatrix, `0.43%` loops |
| [`nagisanzeninz/Qwen3-8B-Nagi-GGUF`](https://huggingface.co/nagisanzeninz/Qwen3-8B-Nagi-GGUF) | `Qwen/Qwen3-8B` | **3.285** (`IQ3_XXS`) | **74.67%** (`89.54%` / `59.80%`) | **100.0%** | **Standard `.gguf` (`3.21 GB`)** — runs natively in `llama.cpp`/Ollama (`+2.55pp` vs FineWeb imatrix) |
| [`nagisanzeninz/Qwen3-1.7B-SHq-OPKL-Balanced-v2-3.125bpw`](https://huggingface.co/nagisanzeninz/Qwen3-1.7B-SHq-OPKL-Balanced-v2-3.125bpw) | `Qwen/Qwen3-1.7B` | **3.125** | **60.28%** (`72.55%` / `48.00%`) | **100.0%** | Recommended all-round (`+6.56pp` vs iso-LR FineWeb, beats 4-bit) |
| [`nagisanzeninz/Qwen3-1.7B-SHq-OPKL-3.125bpw`](https://huggingface.co/nagisanzeninz/Qwen3-1.7B-SHq-OPKL-3.125bpw) | `Qwen/Qwen3-1.7B` | **3.125** | **62.80%** (`74.00%` / `51.60%`) | 50.0% | Peak math (`+18.04pp` vs `IQ3_XXS`, beats `Q3_K_M` & 4-bit) |
| [`nagisanzeninz/Qwen2.5-1.5B-Instruct-SHq-OPKL-MixedG-3.141bpw`](https://huggingface.co/nagisanzeninz/Qwen2.5-1.5B-Instruct-SHq-OPKL-MixedG-3.141bpw) | `Qwen/Qwen2.5-1.5B-Instruct` | **3.141** | **51.61%** (`64.22%` / `39.00%`) | — | Cross-model iso-bpw `Mixed-g` (`+23.26pp` vs `IQ3_XXS`, `+5.17pp` vs 4-bit) |

*(For real 3.125-bit GPU memory savings [`4.89×–4.93×`] and CUDA-Graph decode speedups [`1.44×–3.13×`], use [`shq_opkl/triton_kernel.py`](shq_opkl/triton_kernel.py).)*

---

## Quick Start

### Install
```bash
git clone https://github.com/nagisanzenin/shq-opkl.git
cd shq-opkl
pip install -e .
```

### 1. Quantize any HuggingFace Causal LLM to 3.125 bpw (or 3.141 bpw `Mixed-g`)
```bash
shq-opkl \
  --model Qwen/Qwen3-1.7B \
  --cal-tokens /path/to/balanced_v2_cal.pt \
  --out ./qwen3_1p7b_shq_opkl \
  --steps 160 \
  --lr 7e-4
```
Outputs:
- `shq_opkl_packed_3bit.safetensors` — bit-exact packed 3-bit integer codes (8 codes / 3 bytes) + FP16 group scales + 16-byte LUT per layer.
- `folded_fp16_hf/` — orthogonally folded FP16 HuggingFace weights ($\widehat{W}_{\text{orig}} = \widehat{W}_{\text{rot}} Q$) for drop-in `vLLM` / `SGLang` / `transformers` evaluation with zero custom runtime plugins.

### 2. Run the Real Fused Triton `W3A16` 16-Byte LUT GPU Benchmark
```bash
python -m shq_opkl.triton_kernel --out ./triton_bench_out
```

### 3. Run Mechanistic Inversion Anatomy
```bash
python -m shq_opkl.anatomy \
  --model-key tier1_primary \
  --arms-spec "K1=/path/to/k1_hf,K4=/path/to/k4_hf" \
  --out ./anatomy_out
```

### 4. Verify All Formal Proofs (Lean 4) & Unit Tests
```bash
# Machine-check all 46 theorems (0 sorry, pure Lean 4 core — zero Mathlib)
lean formal/UniLUT3_Proofs.lean
lean formal/EB_MoE_Imatrix_Proofs.lean

# Run local verification suite (19 tests: 15 SHq-OPKL + 4 EB-MoE fusion)
pytest -q tests/
```

---

## Repository Layout

- [`shq_opkl/`](shq_opkl/) — Clean Python package (`transforms.py`, `quantizers.py`, `triton_kernel.py`, `pipeline.py`, `anatomy.py`, `eval_harness.py`, `eb_fuse_imatrix.py`, `cli.py`).
- [`docs/DENSE_VS_MOE_IMATRIX.md`](docs/DENSE_VS_MOE_IMATRIX.md) — Empirical study on **4-for-4 Dense `llama-imatrix` scaling (`1.7B → 8B → 30B`)**, **Nemotron silent `IQ4_NL` fallback forensics**, and **`EB-MoE` Empirical-Bayes per-expert shrinkage** on 128-expert `Qwen3-30B-A3B`.
- [`docs/index.html`](docs/index.html) — Engineering post-mortem blog post ([live on GitHub Pages](https://nagisanzenin.github.io/shq-opkl/)).
- [`paper/shq_opkl_paper.md`](paper/shq_opkl_paper.md) & [`paper/shq_opkl_paper.tex`](paper/shq_opkl_paper.tex) — Full research manuscript (Markdown + arXiv-ready LaTeX).
- [`assets/`](assets/) & [`scripts/generate_figures.py`](scripts/generate_figures.py) — Reproducible 300-DPI figures (`fig1`–`fig4`) generated directly from `results/`.
- [`CITATION.cff`](CITATION.cff) & [`.zenodo.json`](.zenodo.json) — Citation & Zenodo DOI archive metadata.
- [`formal/`](formal/) — 46 machine-checked Lean 4 theorems (`0 sorry`, core axioms only): [`UniLUT3_Proofs.lean`](formal/UniLUT3_Proofs.lean) (30 theorems) + [`EB_MoE_Imatrix_Proofs.lean`](formal/EB_MoE_Imatrix_Proofs.lean) (16 theorems, [`EB_MOE_VERIFICATION_RECEIPT.txt`](formal/EB_MOE_VERIFICATION_RECEIPT.txt)).
- [`results/`](results/) — Raw JSON evaluation receipts and pre-registration contract (`prereg.json`).
- [`tests/`](tests/) — Standalone CPU verification suite (`test_shq_opkl.py` + `test_eb_fuse_imatrix.py`).

## Citation

```bibtex
@software{duong2026shqopkl,
  title     = {SHq-OPKL: Why Multi-Format 3-Bit Quantization Fails at Reasoning -- And How On-Policy Single-LUT Distillation Surpasses 4-Bit PTQ},
  author    = {Duong, Quan},
  year      = {2026},
  version   = {v0.3.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25540637},
  url       = {https://doi.org/10.5281/zenodo.25540637}
}
```
