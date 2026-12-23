# Post-RCO End-to-End Differentiable GGUF-OPKL at 30B Scale (`Muse-Glimmer-1.5-30B`)

![Post-RCO GGUF-OPKL on Muse-Glimmer-1.5-30B](v0.5.0_post_rco_glimmer_30b.png)

> **Executive Summary:** Stacking **8.3 minutes (`499.5s`)** of end-to-end differentiable **Post-RCO GGUF-OPKL** directly on top of [`ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS.gguf`](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) (`10.2346 GiB`, 11 mixed GGML formats across 52 layers, **0 extra bytes, 0 format changes, 0 `llama.cpp` C++ edits, only `1.53%` of tensor bytes modified**):
> - Cuts 3-domain held-out BF16 Teacher KL by **`-28.04%`** (`0.159015 → 0.114425`: FineWeb-Edu `-24.06%`, Code `-35.73%`, Math+Science `-33.40%`).
> - Lifts unmodified stock `llama-server` **`MATH-500`** by **`+1.80 pp`** (`73.80% → 75.60%`, `+9` problems solved — matching our 3-bit `10.38 GiB` `IQ3_XXS` score in a smaller file).
> - Lifts executable **`HumanEval`** by **`+3.66 pp`** (`92.07% → 95.73%`, `+6` solved, **2.0× faster generation**: `141.4s` vs `283.4s`).
> - Lifts **3-Benchmark Macro Avg** by **`+1.32 pp`** (`81.96% → 83.28%`; weighted across 864 problems: `78.70% → 80.09%`, `+12` solved) with `0.000%` infinite loops.
> - **Forensic Cross-Comparison Finding:** Head-to-head evaluation against `Unsloth UD-IQ2_XS` (`10.7179 GiB`, `86.55%` avg) reveals why `Unsloth` outperforms `GSQ-RCO` (`81.96%`): `GSQ-RCO` spends `2.69 GiB` (26% of the file) on raw `BF16` `token_embd.weight` and pushes 47 transformer tensors into 1-bit `IQ1_S`/`IQ1_M`, whereas `Unsloth` quantizes `token_embd.weight` to `Q3_K` (`~0.55 GiB`) and allocates the freed `+2.62 GiB` into `144 Q4_K + 12 Q5_K + 177 IQ3` layers with **zero** 1-bit tensors.

---

## 1. Complete 3-Way Stock `llama-server` Leaderboard (`1,064` Greedy Prompts Each)

All evaluations executed on unmodified `ghcr.io/ggml-org/llama.cpp:full-cuda` `llama-server` (`-ngl 999 -fa on --jinja`, `reasoning_effort=low`, greedy `temperature=0.0, top_k=1, top_p=1.0`, `parallel=32`). Raw JSON receipts live in [`results/post_rco_glimmer_30b/`](../results/post_rco_glimmer_30b/).

| Checkpoint (`Muse-Glimmer-1.5-30B`) | Exact Size | Embedding / Transformer Mix | Held-Out KL ↓ | `MATH-500` (500) ↑ | `HumanEval` (164 exec) ↑ | `MMLU-Pro STEM` (200) ↑ | **3-Bench Avg ↑** | `Strict JSON` (200) ↑ | Loop % ↓ |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `ISTA-DASLab GSQ-RCO IQ2_XS` | `10.2346 GiB` | `BF16` embd (`2.69 GiB`); `47 IQ1 + 21 Q2_0 + 176 IQ2 + 69 Q2_K/IQ3/Q3_K` | `0.159015` | `73.80%` (369) | `92.07%` (151) | `80.00%` (160) | `81.96%` | `100.00%` | `0.000%` |
| **[`GSQ-RCO + Post-RCO OPKL` (Ours)](https://huggingface.co/nagisanzeninz/Muse-Glimmer-1.5-30B-Nagi-PostRCO-GGUF)** | **`10.2346 GiB` (`0 B diff`)** | **Identical (`1.53%` bytes patched in-place)** | **`0.114425` (`-28.04%`)** | **`75.60%` (`+1.80 pp`)** | **`95.73%` (`+3.66 pp`)** | `78.50%` (157) | **`83.28%` (`+1.32 pp`)** | `99.50%` (199) | **`0.000%`** |
| `Unsloth UD-IQ2_XS` *(+0.483 GiB)* | `10.7179 GiB` | `Q3_K` embd (`~0.55 GiB`); `144 Q4_K + 12 Q5_K + 177 IQ3 + 84 IQ2 + 0 IQ1` | — | **`78.20%`** (391) | **`96.95%`** (159) | **`84.50%`** (169) | **`86.55%`** | **`100.00%`** | `0.000%` |

---

## 2. Formal Theory & Architecture Parity

1. **Lean 4 Formal Verification (`0 sorry`, `0 custom axioms`, Lean `4.37.1`):**
   [`formal/PostRCO_HybridSSM_Proofs.lean`](../formal/PostRCO_HybridSSM_Proofs.lean) (receipt: [`POST_RCO_VERIFICATION_RECEIPT.txt`](../formal/POST_RCO_VERIFICATION_RECEIPT.txt)) formally verifies 6 theorem families (15 theorems):
   - Hybrid-SSM / deep-layer horizon compounding bounds,
   - Cross-layer stitching & exact FP16 super-scale dominance over frozen-norm layer-wise PTQ,
   - Multi-turn Bernoulli success-probability collapse under per-step logit drift,
   - Exact positive homogeneity (`W(d) = (d/d_0) W(d_0)`) and bi-homogeneity (`Q2_K`) across all 11 GGML formats,
   - `SalientRMSMomentum` Markov selectivity bound (`flip_fraction <= eta^2 / tau^2`), `0.92` lattice hysteresis no-oscillation, and `W2A16` RMSNorm-folding blowup.
2. **Bit-Exact 11-Format GPU Dequantizer & Step-0 Parity Gate:**
   - [`shq_opkl/post_rco_codecs.py`](../shq_opkl/post_rco_codecs.py) implements zero-crash GGUF v2/v3 binary parsing (supporting newer GGML ID `Q2_0 = 42`, `(64, 18)` block size verified against `dequantize_row_q2_0` in `ggml-quants.c`) and chunked GPU-vectorized PyTorch dequantizers across all 11 formats (`0.0` FP32 diff vs `gguf.quants`, loading the full 30B GGUF in `10.1s` on H200).
   - Pure-PyTorch port of `muse-glimmer.cpp` (`LLAMA_ROPE_TYPE_NORM`, unweighted `embd_norm`, `SWA=2048` on `il % 4 != 3`, NoPE global on `il % 4 == 3`, `sigmoid` attn gate, `post_norm_eps=1e-8`, `logit_scale`, `softcap=20`) passed Step-0 verification against stock `llama-server` with **`3/3` exact top-1 token matches** and **`max_lp_diff = 0.0052`** (`0.0002` code, `0.0019` math, `0.0052` prose).
3. **Training Trajectory (`1× H200`, `499.5s` training, `70.24 GB` peak VRAM):**
   - Trainable set: all `313` FP32 RMSNorms (`lr=3e-4`), all `417` FP16 super-scales (`lr=8e-4`), plus `output.weight` (`Q3_K`) 6-bit sub-scales via `SalientRMSMomentum` (`lr=0.04`).
   - Strictly uncontaminated 221-sequence training set (`149` FineWeb-Edu + `72` BF16 teacher self-rollouts across Code/Math/Science/Instruct) + 32 strictly disjoint held-out validation sequences:
     - Step 0: `overall=0.159015` (`fw=0.195179, code=0.101893, math_sci=0.143809`)
     - Step 30: `overall=0.129017` (`-18.9%`)
     - Step 60: `overall=0.120329` (`-24.3%`)
     - Step 90: `overall=0.116983` (`-26.4%`)
     - Step 120: `overall=0.114885` (`-27.8%`)
     - Step 140 (after 20-step continuous polish): **`overall=0.114425` (`-28.04%`)**, `fw=0.148220` (`-24.06%`), `code=0.065486` (`-35.73%`), `math_sci=0.095773` (`-33.40%`).

---

## 3. Released Artifacts

- **Hugging Face Flagship Checkpoint:** [`nagisanzeninz/Muse-Glimmer-1.5-30B-Nagi-PostRCO-GGUF`](https://huggingface.co/nagisanzeninz/Muse-Glimmer-1.5-30B-Nagi-PostRCO-GGUF)
- **Code & Tests (`28/28` pytest):** [`shq_opkl/post_rco_codecs.py`](../shq_opkl/post_rco_codecs.py), [`shq_opkl/run_post_rco.py`](../shq_opkl/run_post_rco.py), [`tests/test_post_rco.py`](../tests/test_post_rco.py)
- **Raw Receipts:** [`results/post_rco_glimmer_30b/`](../results/post_rco_glimmer_30b/)
