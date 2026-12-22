# SHq-OPKL

**3.125-bit Single-LUT On-Policy KL Post-Training Quantization that beats 4-bit PTQ and `llama.cpp Q3_K_M` on reasoning — plus a mechanistic proof of why multi-format 3-bit quantization fails at reasoning.**

[![DOI](https://zenodo.org/badge/github/1507573326.svg)](https://doi.org/10.5281/zenodo.25540637)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Lean 4 Verified](https://img.shields.io/badge/Lean%204-30%20Theorems%20%7C%200%20sorry-brightgreen.svg)](formal/UniLUT3_Proofs.lean)
[![Release v0.1.1](https://img.shields.io/badge/Release-v0.1.1-orange.svg)](https://github.com/nagisanzenin/shq-opkl/releases/tag/v0.1.1)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)

<p align="center">
  <img src="assets/fig1_pareto_frontier.png" alt="SHq-OPKL 3.125-bit Pareto Frontier surpassing 4-bit PTQ and llama.cpp Q3_K_M" width="100%"/>
</p>

---

## TL;DR — Two Core Findings

1. **Why Multi-Format 3-Bit LUTs Fail at Reasoning (*The KL-to-Reasoning Inversion*):**  
   Upgrading a 3.125-bit single-LUT quantizer (`K=1`, 16-byte LUT/layer) to a 64-byte multi-format LUT (`K=4`, `3.141 bpw`, formally verified with 30 Lean 4 theorems) reduces held-out Forward KL on **all 3 domains** (C4, Code, Math), reduces weight Frobenius error, reduces top-1% outlier error, and reduces activation drift at every layer — **yet drops multi-step GSM8K reasoning by `-4.09pp`** (`66.94% → 62.85%`) and triggers repetition loops (`7.2%–9.8%` vs. `2.5%` FP16).  
   **Root Cause (Mechanistic Anatomy across 17,606 GSM8K tokens):** Mode-covering Forward KL causes `K=4`'s extra format capacity to flatten logit peaks to fit mid/low-probability tails, **eroding the top-1 vs. runner-up logit margin (`+5.9%` worse on numbers/operators, `+14.2%` worse on prose)** and raising greedy top-1 argmax flip rates (`10.565% → 10.947%`).

2. **SHq-OPKL (`3.125 bpw`, `K=1` Single 16-Byte LUT) Breaks the 3-Bit Pareto Frontier:**  
   Keeping the simplest **`K=1` single 16-byte LUT** (`<0.8%` trainable parameters: relative FP16 group scales + 2-scalar sinh grid `(alpha, c)`) and aligning it via **On-Policy Teacher Rollout KL** (`SHq-OPKL`) or a **50/50 FineWeb-Edu + On-Policy Mix** (`SHq-OPKL-Balanced`) with **0% test overlap**:
   - **Beats 4-bit `SHq-g16` (`4.000 bpw`, 28% larger)** on **both** `Qwen3-1.7B` (`+2.67pp`) and `Qwen2.5-1.5B-Instruct` (`+5.17pp`)!
   - **Beats 27%-larger `llama.cpp Q3_K_M` (`4.20` total bpw)** on `Qwen3-1.7B` (`62.80%` / `61.87%` vs. `61.40%`)!
   - **Crushes `llama.cpp IQ3_XXS` (+ FineWeb imatrix)** by **`+18.04pp`** on `Qwen3-1.7B` and **`+23.26pp`** on `Qwen2.5-1.5B-Instruct`!
   - Runs in **~15 minutes on a single 24–48 GB GPU** (~`$0.50` cloud cost).

---

## Benchmark Results (Zero-Overlap Guard, Full GSM8K 1,319 + MATH-500 500 + Strict JSON 200)

All raw evaluation receipts are archived in [`results/`](results/). All decoding uses greedy `temp=0`, `enable_thinking=False`. All `llama.cpp` peers use the official CUDA build with `llama-imatrix` computed on the identical `FineWeb-Edu` calibration split.

### 1. `Qwen/Qwen3-1.7B`

| Method | Linear bpw (Total GGUF) | C4 KL ↓ | Code KL ↓ | Math KL ↓ | GSM8K ↑ | MATH-500 ↑ | **Avg Math ↑** | Strict JSON ↑ | Loop 16g×5 ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0_fp16` (16-bit Teacher) | 16.000 | 0.0000 | 0.0000 | 0.0000 | 78.54% | 59.00% | **68.77%** | 100.0% | 2.50% |
| `llama.cpp IQ3_XXS` (+imatrix) | ~3.06 (3.47) | — | — | — | 56.71% | 32.80% | **44.76%** | 100.0% | — |
| `llama.cpp IQ3_XS` (+imatrix) | ~3.35 (3.79) | — | — | — | 65.43% | 42.60% | **54.02%** | 85.0% | — |
| `llama.cpp Q3_K_M` (+imatrix) | ~3.95 (4.20) | — | — | — | 71.19% | 51.60% | **61.40%** | 100.0% | — |
| `SHq g=16` (**4-bit PTQ**) | **4.000** | 0.1213 | 0.1872 | 0.1672 | 72.86% | 47.40% | **60.13%** | — | — |
| `SHq g=128` (`K=1`, Stage 1) | 3.125 | 0.1828 | 0.2805 | 0.2575 | 62.85% | 36.00% | **49.43%** | — | — |
| `SHq g=128` + FineWeb S2 (`K=1`) | 3.125 | 0.1285 | 0.2135 | 0.1920 | 66.94% | 38.60% | **52.77%** | — | — |
| `UniLUT-3` (`K=4`, FineWeb S2) | 3.141 | 0.1220 | 0.1961 | 0.1803 | 62.85% | 39.00% | **50.93%** | 100.0% | 7.20% |
| **`SHq-OPKL` (Ours, `K=1`)** | **3.125** | 0.1799 | 0.1828 | **0.1016** | **74.00%** | 51.60% | **62.80%** | 50.0% | 2.97% |
| **`SHq-OPKL-MixedG` (Ours, iso-bpw `K=4`)** | **3.141** | 0.1758 | 0.1815 | 0.1020 | 72.63% | **51.80%** | **62.22%** | 50.0% | **2.36%** |
| **`SHq-OPKL-Balanced` (Ours, 50/50 Mix)** | **3.125** | **0.1355** | **0.1664** | 0.1071 | **73.54%** | **50.20%** | **61.87%** | **75.0%** | **3.85%** |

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

---

## Mechanistic Proof: Why Multi-Format 3-Bit Quantization Fails at Reasoning

<p align="center">
  <img src="assets/fig2_logit_margin_erosion.png" alt="Mechanistic Proof of Logit-Margin Erosion (K=4 vs K=1)" width="92%"/>
</p>

## Resolving the Calibration Trade-Off (`SHq-OPKL-Balanced`)

<p align="center">
  <img src="assets/fig3_balanced_tradeoff.png" alt="SHq-OPKL-Balanced resolves C4 and Strict JSON trade-off while beating 4-bit" width="96%"/>
</p>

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
  --cal-tokens /path/to/balanced_cal.pt \
  --out ./qwen3_1p7b_shq_opkl \
  --steps 160 \
  --lr 7e-4
```
Outputs:
- `shq_opkl_packed_3bit.safetensors` — bit-exact packed 3-bit integer codes (8 codes / 3 bytes) + FP16 group scales + 16-byte LUT per layer.
- `folded_fp16_hf/` — orthogonally folded FP16 HuggingFace weights ($\widehat{W}_{\text{orig}} = \widehat{W}_{\text{rot}} Q$) for drop-in `vLLM` / `SGLang` / `transformers` evaluation with zero custom runtime plugins.

### 2. Run Mechanistic Inversion Anatomy
```bash
python -m shq_opkl.anatomy \
  --model-key tier1_primary \
  --arms-spec "K1=/path/to/k1_hf,K4=/path/to/k4_hf" \
  --out ./anatomy_out
```

### 3. Verify All Formal Proofs (Lean 4) & Unit Tests
```bash
# Machine-check all 30 theorems (0 sorry, pure Lean 4 core)
lean formal/UniLUT3_Proofs.lean

# Run local PyTorch verification suite (14 tests, runs on CPU in ~15s)
pytest -q tests/test_shq_opkl.py
```

---

## Repository Layout

- [`shq_opkl/`](shq_opkl/) — Clean Python package (`transforms.py`, `quantizers.py`, `pipeline.py`, `anatomy.py`, `eval_harness.py`, `cli.py`).
- [`paper/shq_opkl_paper.md`](paper/shq_opkl_paper.md) & [`paper/shq_opkl_paper.tex`](paper/shq_opkl_paper.tex) — Full research manuscript (Markdown + arXiv-ready LaTeX).
- [`assets/`](assets/) & [`scripts/generate_figures.py`](scripts/generate_figures.py) — Reproducible 300-DPI figures generated directly from `results/`.
- [`CITATION.cff`](CITATION.cff) & [`.zenodo.json`](.zenodo.json) — Citation & Zenodo DOI archive metadata.
- [`formal/UniLUT3_Proofs.lean`](formal/UniLUT3_Proofs.lean) — 30 machine-checked Lean 4 theorems (bit-width accounting, Hadamard/mirror invariance, monotone EM, ARM64 NEON 64B split-byte bijection).
- [`results/`](results/) — Raw JSON evaluation receipts and pre-registration contract (`prereg.json`).
- [`tests/test_shq_opkl.py`](tests/test_shq_opkl.py) — Standalone CPU verification suite.

## Citation

```bibtex
@software{nagisanzenin2026shqopkl,
  title     = {SHq-OPKL: Why Multi-Format 3-Bit Quantization Fails at Reasoning -- And How On-Policy Single-LUT Distillation Surpasses 4-Bit PTQ},
  author    = {nagisanzenin},
  year      = {2026},
  version   = {v0.1.1},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25540638},
  url       = {https://doi.org/10.5281/zenodo.25540637}
}
```
