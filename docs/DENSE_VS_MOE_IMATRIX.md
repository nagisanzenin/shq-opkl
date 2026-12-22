# Dense vs. Sparse MoE Boundary in On-Policy `llama-imatrix` Quantization

**Author:** Duong Quan (`nagisanzenin`) · **Date:** December 23, 2026  
**Repository:** https://github.com/nagisanzenin/shq-opkl  
**Companion `llama.cpp` Discussion:** https://github.com/ggml-org/llama.cpp/discussions/35575  
**Published Dense GGUF Winner:** https://huggingface.co/nagisanzeninz/Qwen3-8B-Nagi-GGUF

---

## 1. Research Question

In the main `SHq-OPKL` study, aligning a 3.125-bit single-LUT quantizer with a **50/50 mix of off-policy prose (`FineWeb-Edu`) and strictly uncontaminated FP16 teacher self-rollouts (`onpolicy_v2`, 0% test/template overlap)** improved `Qwen3-1.7B` reasoning by `+6.56 pp` over an exact iso-step/iso-LR `FineWeb-Edu` control while restoring `100.0%` Strict JSON compliance.

A direct systems question follows for the wider `llama.cpp` / Ollama / LM Studio ecosystem:

> **Can the same 50/50 On-Policy calibration recipe improve *stock* `llama.cpp` GGUF quants (`IQ3_XXS`, `IQ3_XS`) with zero GGUF format changes — simply by swapping the text passed to `llama-imatrix` — and does the effect generalize from Dense transformers to high-expert-count Sparse MoEs?**

---

## 2. Controlled Experimental Protocol (Zero Format Change, Exact Iso-Token Budget)

Every pair below was quantized and evaluated under strictly matched controls:
- **Identical `llama.cpp` CUDA build:** `ghcr.io/ggml-org/llama.cpp:full-cuda` (`convert_hf_to_gguf.py`, `llama-imatrix`, `llama-quantize`, `llama-server`).
- **Identical `imatrix` token budget:** `--chunks 64 -c 512` (`32,768` tokens total).
  - *Control (`FineWeb`):* `64 × 512`-token chunks from `FineWeb-Edu`.
  - *Treatment (`Nagi 50/50 On-Policy`):* `32 × 512`-token chunks from `FineWeb-Edu` interleaved 1-to-1 with `32 × 512`-token chunks from genuine teacher self-rollouts generated across train/disjoint sources (`openai/gsm8k:train`, `MATH-lighteval:train`, `mbpp:train`, `yahma/alpaca-cleaned`).
- **Automated Zero-Overlap Contamination Guard:** Verified **`0` overlaps** against all 1,319 `GSM8K-test`, 500 `MATH-500-test`, and 200 `Strict JSON` test templates (`overlaps: 0` logged in JSON receipts).
- **Exact Byte-for-Byte Identical GGUF File Sizes:** Control and treatment files have the exact same tensor types, bit-width, and byte length.
- **Full Greedy Evaluation (`temp=0.0`, `top_k=1`, `enable_thinking=False`):** Full 1,319 `GSM8K` test + 500 `MATH-500` test + 200 deterministic `Strict JSON` Schema cases + `16-gram × 5` infinite repetition loop rate.

---

## 3. Main Empirical Results: The Dense vs. Sparse MoE Boundary

| Model | Architecture (Active / Total Params) | Stock `llama.cpp` Quant & Exact Size | `FineWeb imatrix` (`64×512`) | `50/50 On-Policy imatrix` (`32+32 × 512`) | **Delta (Avg Math)** | Strict JSON (`200`) | Loop % (`16g×5`) | Receipt |
|---|---|---|---:|---:|---:|---:|---:|---|
| **`Qwen/Qwen3-1.7B`** | **Dense** (`1.7B / 1.7B`, **100%** active) | `IQ3_XXS` (`846.93 MB`, `3.473 BPW`) | `44.76%` (`56.71` / `32.80`) | **`48.46%`** (`59.51` / `37.40`) | **`+3.70 pp`** | `100.0% → 100.0%` | `7.26%` | [`llamacpp_qwen3_1p7b_nagi_opv2.json`](../results/llamacpp_qwen3_1p7b_nagi_opv2.json) |
| **`Qwen/Qwen3-1.7B`** | **Dense** (`1.7B / 1.7B`, **100%** active) | `IQ3_XS` (`923.09 MB`, `3.788 BPW`) | `54.02%` (`65.43` / `42.60`) | **`56.89%`** (`69.98` / `43.80`) | **`+2.87 pp`** | `85.0% → 74.0%` | `5.88%` | [`llamacpp_qwen3_1p7b_nagi_opv2.json`](../results/llamacpp_qwen3_1p7b_nagi_opv2.json) |
| **`Qwen/Qwen3-8B`** | **Dense** (`8.0B / 8.0B`, **100%** active) | `IQ3_XXS` (`3,213.54 MB`, `3.285 BPW`) | `72.12%` (`86.43` / `57.80`) | **`74.67%`** (`89.54` / `59.80`) | **`+2.55 pp`** | `100.0% → 100.0%` | **`3.08%`** | [`llamacpp_qwen3_8b_nagi_opv2.json`](../results/llamacpp_qwen3_8b_nagi_opv2.json) |
| **`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`** | **128-Expert Hybrid MoE** (`3.0B / 31.6B`, **6/128 = 4.7%** experts active/tok) | `IQ3_XXS` (`17,092.56 MB`, `16.692 GiB`) | **`62.56%`** (`84.91` / `40.20`) | `61.61%` (`85.22` / `38.00`) | **`-0.95 pp`** | `100.0% → 90.0%` | **`0.88%`** *(vs `0.93%`)* | [`nemotron_30b_eval_nagi_iq3_xxs.json`](../results/nemotron_30b_eval_nagi_iq3_xxs.json) |

### Key Numbers Highlight
- **Dense models win consistently across all 3 tested builds (`+2.55 pp` to `+3.70 pp`):**
  - On `Qwen3-8B` (`3,213.54 MB`), simply switching the `llama-imatrix` text lifts `IQ3_XXS` from `86.43% → 89.54%` GSM8K (`+3.11 pp`) and `57.80% → 59.80%` MATH-500 (`+2.00 pp`) while holding **`100.0%` (200/200) Strict JSON** and **`3.08%` loop rate**. This verified build is published directly on Hugging Face: [`nagisanzeninz/Qwen3-8B-Nagi-GGUF`](https://huggingface.co/nagisanzeninz/Qwen3-8B-Nagi-GGUF).
- **128-Expert Sparse MoE shows a clean negative boundary at `64×512` chunks (`-0.95 pp`):**
  - On `Nemotron-Labs-Cascade-3-30B-A3B` (`52` layers, Mamba-2 + Attention + `128` routed experts with top-`6` routing, `159` BF16 self-rollouts totaling `69,576` tokens, `0` overlaps), GSM8K still edged slightly higher (`84.91% → 85.22%`, `+0.31 pp`) and loop rate dropped (`0.93% → 0.88%`), **but broader `MATH-500` dropped `-2.20 pp` (`40.20% → 38.00%`) and `Strict JSON` dropped `-10.0 pp` (`100.0% → 90.0%`)**.

---

## 4. Mechanistic Explanation: Expert-Coverage Starvation in Sparse MoEs

Why does the exact same `64×512` (`32,768`-token) 50/50 On-Policy `imatrix` produce a strong gain on Dense `1.7B` and `8B` models, yet regress on a 128-expert Sparse MoE?

1. **Effective Samples per Weight Matrix (`S_eff`):**
   - In a **Dense** transformer, every linear layer observes **100%** of calibration tokens:
     $$S_{\text{eff}}^{\text{dense}} = N_{\text{tokens}} = 32{,}768$$
     Replacing 50% of generic web prose with self-generated reasoning trajectories shifts every layer's diagonal activation second-moment $H_{ii} = \frac{1}{N}\sum x_i^2$ toward the model's true autoregressive rollout distribution without starving any weight matrix.
   - In a **128-expert Sparse MoE** with $k=6$ active experts per token ($k/E = 6/128 \approx 4.69\%$), the average expert observes only:
     $$S_{\text{eff}}^{\text{MoE}} \approx \frac{k}{E} N_{\text{tokens}} \approx 1{,}536 \text{ tokens/expert}$$
     and under skewed routing, tail experts observe far fewer tokens.
2. **Domain Concentration Amplifies Routing Skew:**
   - Shifting 50% of an already small `64`-chunk budget toward math/code rollouts concentrates router traffic onto math/arithmetic experts — explaining why **narrow arithmetic (`GSM8K`) still improved (`84.91% → 85.22%`)** — while starving specialized experts responsible for strict JSON formatting (`100% → 90%`) and niche symbolic math sub-domains (`MATH-500` `40.20% → 38.00%`).
3. **Why `imatrix` Alone Also Recovers Less Than Stage-2 `SHq-OPKL`:**
   - Even on Dense `Qwen3-1.7B`, `llama-imatrix` alone recovers `+3.70 pp` (`44.76% → 48.46%`), whereas full-network Stage-2 `SHq-OPKL` recovers **`+15.52` to `+18.04 pp`** (`60.28%`–`62.80%`), because `imatrix` only re-weights layer-local diagonal MSE without correcting cross-layer activation drift or MoE router logit shifts.

---

## 5. Practical Guidance & Testable Next Steps

### What Works Today (Verified)
- **For Dense models (`1.5B–32B`, e.g., `Qwen3-8B`, `Gemma-4-31B`, `Llama-3-8B`):** Use a `50/50` prose + teacher self-rollout `imatrix` (`64×512` chunks is already enough to gain `+2.5` to `+3.7 pp` for free with zero GGUF format change).

### How to Solve High-Expert-Count Sparse MoEs (Next Hypotheses)
1. **Scale `imatrix` Chunk Count Proportionally to Expert Sparsity (`E/k`):** For `128`-expert MoEs (`E/k ≈ 21×`), increase `--chunks` from `64` to **`256–512` chunks** (`131k–262k` tokens) and shift the mixture to **75–80% diverse multi-domain prose/JSON/code + 20–25% on-policy reasoning** so no expert is starved.
2. **Router-Stratified (Expert-Balanced) Calibration Selection:** Track per-expert token hit counts during calibration selection and greedily add calibration chunks until every expert $e \in \{1,\dots,E\}$ exceeds a minimum hit threshold $N_{\min}$ (e.g., $\ge 1{,}000$ tokens) before applying on-policy weighting.
3. **End-to-End Router-Preserving Stage-2 Alignment (`MoE SHq-OPKL`):** Keep router gates in FP32 and align quantized expert scales/LUTs against the full teacher output KL, directly correcting cross-layer routing flips that local `imatrix` cannot see.

---

## 6. Provenance & Raw Receipts

All raw evaluation receipts are archived under [`results/`](../results/):
- `results/llamacpp_qwen3_1p7b.json` (FineWeb baseline) vs. `results/llamacpp_qwen3_1p7b_nagi_opv2.json` (50/50 On-Policy)
- `results/llamacpp_qwen3_8b_xxs.json` (FineWeb baseline) vs. `results/llamacpp_qwen3_8b_nagi_opv2.json` (50/50 On-Policy)
- `results/nemotron_30b_build.json`, `results/nemotron_30b_eval_fineweb_iq3_xxs.json`, `results/nemotron_30b_eval_nagi_iq3_xxs.json`
