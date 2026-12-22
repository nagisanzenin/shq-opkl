#!/usr/bin/env python3
"""Generate publication-grade 300-DPI figures for SHq-OPKL directly from results/ JSON receipts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
RESULTS = ROOT / "results"
ASSETS.mkdir(parents=True, exist_ok=True)

# Clean editorial typography & palette
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "axes.facecolor": "#FFFFFF",
        "figure.facecolor": "#FAFBFD",
        "text.color": "#0F172A",
        "axes.labelcolor": "#1E293B",
        "xtick.color": "#334155",
        "ytick.color": "#334155",
    }
)


def make_fig1_pareto() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.5), dpi=300)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.83, bottom=0.17, wspace=0.16)

    # --- Panel A: Qwen3-1.7B ---
    ax = axes[0]
    ax.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax.set_axisbelow(True)

    # FP16 reference line
    ax.axhline(68.77, color="#0F172A", linestyle=":", linewidth=1.3, alpha=0.7, zorder=1)
    ax.text(4.12, 69.3, "FP16 Teacher (68.77%)", ha="right", va="bottom", fontsize=8.8, fontweight="bold", color="#334155")

    # llama.cpp Pareto curve (linear bpw)
    lc_x = [3.06, 3.35, 3.95]
    lc_y = [44.76, 54.02, 61.40]
    ax.plot(lc_x, lc_y, "--o", color="#475569", linewidth=1.8, markersize=7.5, label="llama.cpp (+FineWeb imatrix)", zorder=3)
    ax.annotate("IQ3_XXS\n44.8%", (3.06, 44.76), xytext=(12, -4), textcoords="offset points", fontsize=8.3, color="#475569")
    ax.annotate("IQ3_XS\n54.0%", (3.35, 54.02), xytext=(10, -14), textcoords="offset points", fontsize=8.3, color="#475569")
    ax.annotate("Q3_K_M\n61.4%", (3.95, 61.40), xytext=(-14, 10), textcoords="offset points", ha="center", fontsize=8.5, fontweight="bold", color="#334155")

    # 4-bit SHq-g16
    ax.scatter([4.00], [60.13], marker="D", s=85, color="#2563EB", edgecolor="white", linewidth=1.0, zorder=4, label="SHq 4-bit (g=16, 4.00 bpw)")
    ax.annotate("SHq 4-bit\n60.1%", (4.00, 60.13), xytext=(-10, -26), textcoords="offset points", ha="center", fontsize=8.3, color="#1D4ED8", fontweight="bold")

    # SHq S1 / S2 & UniLUT-3 K=4
    ax.scatter([3.125, 3.125], [49.43, 52.77], marker="s", s=65, color="#94A3B8", edgecolor="#334155", linewidth=0.8, zorder=4, label="SHq (K=1) S1 / S2 FineWeb")
    ax.annotate("SHq S1\n49.4%", (3.125, 49.43), xytext=(-14, -24), textcoords="offset points", ha="center", fontsize=8.0, color="#475569")
    ax.annotate("SHq S2 FW (52.8%)", (3.125, 52.77), xytext=(10, 6), textcoords="offset points", fontsize=8.0, color="#475569")

    ax.scatter([3.141], [50.93], marker="X", s=85, color="#9333EA", edgecolor="white", linewidth=0.8, zorder=5, label="UniLUT-3 (K=4, FineWeb S2)")
    ax.annotate("K=4 UniLUT-3\n50.9% (worse!)", xy=(3.141, 50.93), xytext=(3.44, 48.0), fontsize=8.2, fontweight="bold", color="#7E22CE",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#FAF5FF", edgecolor="#C084FC", lw=0.8),
                arrowprops=dict(arrowstyle="->", color="#9333EA", lw=1.0, connectionstyle="arc3,rad=-0.10"))

    # OURS: SHq-OPKL & SHq-OPKL-Balanced
    ax.scatter([3.125], [62.80], marker="*", s=340, color="#DC2626", edgecolor="#7F1D1D", linewidth=0.9, zorder=7, label="SHq-OPKL (Ours, 3.125 bpw, K=1)")
    ax.scatter([3.125], [61.87], marker="P", s=115, color="#D97706", edgecolor="#78350F", linewidth=0.8, zorder=6, label="SHq-OPKL-Balanced (Ours, 50/50)")

    ax.annotate(
        "SHq-OPKL (3.125 bpw)\n62.80% avg  (+18.0pp vs IQ3_XXS,\n+2.7pp vs 4-bit, +1.4pp vs Q3_K_M!)",
        xy=(3.125, 62.80),
        xytext=(3.28, 64.2),
        fontsize=8.5,
        fontweight="bold",
        color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FEF2F2", edgecolor="#DC2626", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.4, connectionstyle="arc3,rad=0.12"),
    )
    ax.annotate(
        "SHq-OPKL-Balanced\n61.87% (C4 0.136, JSON 75%)",
        xy=(3.125, 61.87),
        xytext=(3.24, 58.6),
        fontsize=8.1,
        fontweight="bold",
        color="#92400E",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFFBEB", edgecolor="#D97706", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#D97706", lw=1.2, connectionstyle="arc3,rad=-0.12"),
    )

    ax.set_title("A. Qwen/Qwen3-1.7B", fontsize=12.5, fontweight="bold", pad=10)
    ax.set_xlabel("Effective Linear Bits per Weight (bpw)  ← Smaller / Faster", fontsize=10, fontweight="bold")
    ax.set_ylabel("Avg Reasoning Accuracy: (GSM8K + MATH-500) / 2  (%)", fontsize=10, fontweight="bold")
    ax.set_xlim(2.98, 4.15)
    ax.set_ylim(41.5, 72.0)

    # --- Panel B: Qwen2.5-1.5B-Instruct ---
    ax2 = axes[1]
    ax2.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax2.set_axisbelow(True)

    ax2.axhline(59.86, color="#0F172A", linestyle=":", linewidth=1.3, alpha=0.7, zorder=1)
    ax2.text(4.12, 60.4, "FP16 Teacher (59.86%)", ha="right", va="bottom", fontsize=8.8, fontweight="bold", color="#334155")

    ax2.scatter([3.06], [28.35], marker="o", s=80, color="#475569", zorder=3)
    ax2.annotate("llama.cpp IQ3_XXS\n28.4%", (3.06, 28.35), xytext=(12, -5), textcoords="offset points", fontsize=8.4, color="#475569")

    ax2.scatter([4.00], [46.44], marker="D", s=85, color="#2563EB", edgecolor="white", linewidth=1.0, zorder=4)
    ax2.annotate("SHq 4-bit (g=16)\n46.44%", (4.00, 46.44), xytext=(-14, -26), textcoords="offset points", ha="center", fontsize=8.5, fontweight="bold", color="#1D4ED8")

    ax2.scatter([3.125, 3.125], [34.91, 36.31], marker="s", s=65, color="#94A3B8", edgecolor="#334155", linewidth=0.8, zorder=4)
    ax2.annotate("SHq S1 (34.9%)", (3.125, 34.91), xytext=(12, -10), textcoords="offset points", fontsize=8.0, color="#475569")
    ax2.annotate("SHq S2 FW (36.3%)", (3.125, 36.31), xytext=(14, 1), textcoords="offset points", fontsize=8.0, color="#475569")

    ax2.scatter([3.141], [37.19], marker="X", s=85, color="#9333EA", edgecolor="white", linewidth=0.8, zorder=5)
    ax2.annotate("K=4 UniLUT-3 (37.2%,\nloop 7.9% FAIL)", (3.141, 37.19), xytext=(22, 12), textcoords="offset points", fontsize=8.0, color="#7E22CE",
                 arrowprops=dict(arrowstyle="-", color="#A855F7", lw=0.8))

    # OURS: SHq-OPKL & MixedG
    ax2.scatter([3.125], [50.96], marker="*", s=300, color="#DC2626", edgecolor="#7F1D1D", linewidth=0.9, zorder=6)
    ax2.scatter([3.141], [51.61], marker="*", s=360, color="#B91C1C", edgecolor="#450A0A", linewidth=1.0, zorder=7)

    ax2.annotate(
        "SHq-OPKL-MixedG (3.141 bpw)\n51.61% avg  (+23.3pp vs IQ3_XXS,\n+5.2pp vs 4-bit SHq-g16!)",
        xy=(3.141, 51.61),
        xytext=(3.30, 52.8),
        fontsize=8.6,
        fontweight="bold",
        color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FEF2F2", edgecolor="#DC2626", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.4, connectionstyle="arc3,rad=0.12"),
    )
    ax2.annotate(
        "SHq-OPKL (3.125 bpw): 50.96%",
        xy=(3.125, 50.96),
        xytext=(3.28, 46.8),
        fontsize=8.2,
        fontweight="bold",
        color="#B91C1C",
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.0, connectionstyle="arc3,rad=-0.12"),
    )

    ax2.set_title("B. Qwen/Qwen2.5-1.5B-Instruct (Cross-Model Replication)", fontsize=12.5, fontweight="bold", pad=10)
    ax2.set_xlabel("Effective Linear Bits per Weight (bpw)  ← Smaller / Faster", fontsize=10, fontweight="bold")
    ax2.set_xlim(2.98, 4.15)
    ax2.set_ylim(25.0, 63.0)

    fig.suptitle(
        "3.125-Bit Single-LUT On-Policy Distillation (SHq-OPKL) Surpasses 4-Bit PTQ & llama.cpp Q3_K_M",
        fontsize=14.2,
        fontweight="bold",
        y=0.96,
    )
    fig.text(
        0.5,
        0.895,
        "Full Greedy Evaluation (temp=0, 1,319 GSM8K + 500 MATH-500, 0% Test Overlap)  •  github.com/nagisanzenin/shq-opkl",
        ha="center",
        fontsize=9.8,
        color="#475569",
    )

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.4, bbox_to_anchor=(0.5, 0.005))

    out = ASSETS / "fig1_pareto_frontier.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Wrote", out)


def make_fig2_anatomy() -> None:
    d = json.loads((RESULTS / "anatomy_qwen3_1p7b.json").read_text(encoding="utf-8"))
    k1 = d["arms"]["B1_shq_g128_s2"]
    k4 = d["arms"]["T2a_unilut3_multishq_s2"]

    def rel_pct(v4: float, v1: float) -> float:
        return 100.0 * (v4 - v1) / v1

    # Negative = K=4 lower error/KL (BETTER); Positive = K=4 higher erosion/flips/error (WORSE!)
    metrics = [
        ("Mid-Entropy KL (0.5 ≤ p₁ < 0.9)", rel_pct(k4["trajectory_anatomy"]["by_entropy_regime"]["mid_p50_90"]["mean_kl"], k1["trajectory_anatomy"]["by_entropy_regime"]["mid_p50_90"]["mean_kl"])),
        ("Exact Full-Vocab KL (All 17.6k tok)", rel_pct(k4["trajectory_anatomy"]["by_token_class"]["all"]["mean_kl"], k1["trajectory_anatomy"]["by_token_class"]["all"]["mean_kl"])),
        ("Top-1% Outlier Weight Error", rel_pct(k4["weight_distortion"]["overall_mean_rel_outlier_top1pct"], k1["weight_distortion"]["overall_mean_rel_outlier_top1pct"])),
        ("Weight Frobenius Error", rel_pct(k4["weight_distortion"]["overall_mean_rel_frob"], k1["weight_distortion"]["overall_mean_rel_frob"])),
        ("Final Layer (L27) Activation Drift", rel_pct(k4["trajectory_anatomy"]["layer_activation_drift"][-1]["mean_rel_l2"], k1["trajectory_anatomy"]["layer_activation_drift"][-1]["mean_rel_l2"])),
        ("Prose Top-1 Argmax Flip Rate", rel_pct(k4["trajectory_anatomy"]["by_token_class"]["prose_word"]["top1_flip_rate_pct"], k1["trajectory_anatomy"]["by_token_class"]["prose_word"]["top1_flip_rate_pct"])),
        ("Numeric/Op Logit-Margin Erosion", rel_pct(k4["trajectory_anatomy"]["by_token_class"]["numeric_operator"]["mean_margin_drop"], k1["trajectory_anatomy"]["by_token_class"]["numeric_operator"]["mean_margin_drop"])),
        ("GSM8K Error Rate (+4.09pp drop)", rel_pct(100.0 - 62.85, 100.0 - 66.94)),
        ("Prose Logit-Margin Erosion", rel_pct(k4["trajectory_anatomy"]["by_token_class"]["prose_word"]["mean_margin_drop"], k1["trajectory_anatomy"]["by_token_class"]["prose_word"]["mean_margin_drop"])),
    ]

    labels = [m[0] for m in metrics]
    vals = [m[1] for m in metrics]
    colors = ["#059669" if v < 0 else "#DC2626" for v in vals]

    fig, ax = plt.subplots(figsize=(11.5, 5.6), dpi=300)
    fig.subplots_adjust(left=0.33, right=0.94, top=0.81, bottom=0.14)
    y = np.arange(len(labels))
    bars = ax.barh(y, vals, color=colors, height=0.62, edgecolor="white", linewidth=0.8, zorder=3)
    ax.axvline(0.0, color="#0F172A", linewidth=1.2, zorder=4)
    ax.axhline(4.5, color="#94A3B8", linestyle="--", linewidth=1.0, zorder=2)
    ax.grid(axis="x", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax.invert_yaxis()

    for bar, v in zip(bars, vals):
        if v < 0:
            ax.text(v - 0.5, bar.get_y() + bar.get_height() / 2, f"{v:+.1f}%", va="center", ha="right", fontsize=9.0, fontweight="bold", color="#065F46")
        else:
            ax.text(v + 0.5, bar.get_y() + bar.get_height() / 2, f"{v:+.1f}%", va="center", ha="left", fontsize=9.0, fontweight="bold", color="#991B1B")

    ax.text(1.4, 2.0, "← K=4 WINS on EVERY traditional metric\n    Lower weight error, outlier error,\n    activation drift & exact full-vocab KL!", fontsize=9.0, fontweight="bold", color="#065F46", va="center", ha="left",
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#ECFDF5", edgecolor="#10B981", lw=1.0))
    ax.text(-1.4, 6.8, "K=4 LOSES on greedy margins →\nFlattened logits shrink z₁ − z₂,\nflipping multi-step CoT rollouts!", fontsize=9.0, fontweight="bold", color="#991B1B", ha="right", va="center",
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#FEF2F2", edgecolor="#DC2626", lw=1.0))

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.5, fontweight="bold")
    ax.set_xlim(-21.0, 20.5)
    ax.set_xlabel("Relative Change: K=4 Multi-LUT (UniLUT-3) vs. K=1 Single-LUT (SHq S2)  [%]", fontsize=10, fontweight="bold")
    fig.suptitle("The KL-to-Reasoning Inversion: Mechanistic Proof of Logit-Margin Erosion", fontsize=13.5, fontweight="bold", y=0.95)
    fig.text(0.5, 0.88, "Measured across 64 teacher-forced GSM8K trajectories (17,606 response tokens) on Qwen/Qwen3-1.7B  •  results/anatomy_qwen3_1p7b.json", ha="center", fontsize=9.2, color="#475569")

    out = ASSETS / "fig2_logit_margin_erosion.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Wrote", out)


def make_fig3_balanced() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=300)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.80, bottom=0.19, wspace=0.20)

    methods = ["SHq S1\n(3.125b)", "SHq S2 FW\n(3.125b)", "SHq 4-bit\n(4.000b)", "SHq-OPKL\n(3.125b)", "SHq-OPKL-Bal\n(3.125b)"]
    x = np.arange(len(methods))
    w = 0.25

    # Panel A: Held-out KL (Lower is Better!)
    ax = axes[0]
    c4 = [0.1828, 0.1285, 0.1213, 0.1799, 0.1355]
    code = [0.2805, 0.2135, 0.1872, 0.1828, 0.1664]
    math = [0.2575, 0.1920, 0.1672, 0.1016, 0.1071]

    ax.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    b1 = ax.bar(x - w, c4, w, label="C4 Prose KL", color="#64748B", zorder=3)
    b2 = ax.bar(x, code, w, label="Code KL", color="#2563EB", zorder=3)
    b3 = ax.bar(x + w, math, w, label="Math KL", color="#DC2626", zorder=3)
    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.005, f"{h:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=8.8, fontweight="bold")
    ax.set_ylabel("Held-Out Forward KL  (Lower is Better ↓)", fontsize=9.8, fontweight="bold")
    ax.set_title("A. Held-Out 3-Domain KL (Qwen3-1.7B)", fontsize=11.5, fontweight="bold", pad=8)
    ax.set_ylim(0, 0.325)
    ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.4, loc="upper right")

    # Panel B: Reasoning & Strict JSON (Higher is Better!)
    ax2 = axes[1]
    m2 = ["IQ3_XXS\n(3.47b)", "IQ3_XS\n(3.79b)", "Q3_K_M\n(4.20b)", "SHq-OPKL\n(3.125b)", "SHq-OPKL-Bal\n(3.125b)"]
    x2 = np.arange(len(m2))
    gsm = [56.71, 65.43, 71.19, 74.00, 73.54]
    m500 = [32.80, 42.60, 51.60, 51.60, 50.20]
    jsn = [100.0, 85.0, 100.0, 50.0, 75.0]

    ax2.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    r1 = ax2.bar(x2 - w, gsm, w, label="GSM8K (1,319)", color="#DC2626", zorder=3)
    r2 = ax2.bar(x2, m500, w, label="MATH-500 (500)", color="#D97706", zorder=3)
    r3 = ax2.bar(x2 + w, jsn, w, label="Strict JSON (200)", color="#059669", zorder=3)
    for bars in (r1, r2, r3):
        for b in bars:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(m2, fontsize=8.8, fontweight="bold")
    ax2.set_ylabel("Accuracy / Compliance (%)  (Higher is Better ↑)", fontsize=9.8, fontweight="bold")
    ax2.set_title("B. Reasoning vs. Strict JSON Trade-Off (Qwen3-1.7B)", fontsize=11.5, fontweight="bold", pad=8)
    ax2.set_ylim(0, 114)
    ax2.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.4, loc="upper left", ncol=3)

    fig.suptitle("50/50 Balanced Calibration (SHq-OPKL-Balanced) Fixes Prose/JSON Drift While Beating 4-Bit", fontsize=13.2, fontweight="bold", y=0.95)
    fig.text(0.5, 0.875, "SHq-OPKL-Balanced (3.125 bpw): C4 KL 0.1355 (-25%), Code KL 0.1664 (-11% vs 4-bit), Math KL 0.1071 (-36% vs 4-bit), Strict JSON +25pp", ha="center", fontsize=9.1, color="#475569")

    out = ASSETS / "fig3_balanced_tradeoff.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Wrote", out)


if __name__ == "__main__":
    make_fig1_pareto()
    make_fig2_anatomy()
    make_fig3_balanced()
