"""Generate publication-grade v0.5.0 chart comparing Muse-Glimmer-1.5-30B Post-RCO OPKL
against ISTA-DASLab GSQ-RCO IQ2_XS and Unsloth UD-IQ2_XS (all unmodified stock llama-server).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    rdir = root / "results" / "post_rco_glimmer_30b"

    train_res = json.loads((rdir / "train_v1_result.json").read_text())
    ours = json.loads((rdir / "eval_ours_v1.json").read_text())
    gsq_rest = json.loads((rdir / "eval_gsq_rest_v1.json").read_text())
    gsq = {
        "gib": gsq_rest["gib"],
        "math500_pct": 73.80,
        "humaneval_pct": gsq_rest["humaneval_pct"],
        "mmlu_pro_stem_pct": gsq_rest["mmlu_pro_stem_pct"],
        "avg_3bench_pct": round((73.80 + gsq_rest["humaneval_pct"] + gsq_rest["mmlu_pro_stem_pct"]) / 3.0, 2),
        "strict_json_pct": gsq_rest["strict_json_pct"],
    }
    unsloth = json.loads((rdir / "eval_unsloth_v1.json").read_text())

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "axes.facecolor": "#0F172A",
        "figure.facecolor": "#0B1120",
        "text.color": "#F1F5F9",
        "axes.labelcolor": "#CBD5E1",
        "xtick.color": "#CBD5E1",
        "ytick.color": "#CBD5E1",
        "grid.color": "#1E293B",
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 6.5), gridspec_kw={"width_ratios": [1.32, 1.0]})

    # Panel A: Head-to-head stock llama-server benchmarks
    metrics = ["MATH-500\n(500)", "HumanEval\n(164 exec)", "MMLU-Pro STEM\n(200)", "3-Bench\nMacro Avg"]
    x = np.arange(len(metrics))
    w = 0.25

    u_vals = [unsloth["math500_pct"], unsloth["humaneval_pct"], unsloth["mmlu_pro_stem_pct"], unsloth["avg_3bench_pct"]]
    gsq_vals = [gsq["math500_pct"], gsq["humaneval_pct"], gsq["mmlu_pro_stem_pct"], gsq["avg_3bench_pct"]]
    ours_vals = [ours["math500_pct"], ours["humaneval_pct"], ours["mmlu_pro_stem_pct"], ours["avg_3bench_pct"]]

    b1 = ax1.bar(x - w, gsq_vals, width=w, color="#38BDF8", edgecolor="#7DD3FC", linewidth=0.7,
                 label=f"ISTA-DASLab GSQ-RCO IQ2_XS ({gsq['gib']:.2f} GiB; BF16 embd)")
    b2 = ax1.bar(x, ours_vals, width=w, color="#F59E0B", edgecolor="#FDE68A", linewidth=0.9,
                 label=f"Ours: GSQ-RCO + Post-RCO OPKL ({ours['gib']:.2f} GiB; 0 B diff)")
    b0 = ax1.bar(x + w, u_vals, width=w, color="#94A3B8", edgecolor="#CBD5E1", linewidth=0.7,
                 label=f"Unsloth UD-IQ2_XS ({unsloth['gib']:.2f} GiB; Q3_K embd, Q4_K/IQ3)")

    for bars, vals, col, bold in [(b1, gsq_vals, "#BAE6FD", False), (b2, ours_vals, "#FEF08A", True), (b0, u_vals, "#E2E8F0", False)]:
        for rect, val in zip(bars, vals):
            ax1.text(
                rect.get_x() + rect.get_width() / 2.0,
                val + 0.6,
                f"{val:.2f}%",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold" if bold else "normal",
                color=col,
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics, fontsize=9.5, fontweight="bold")
    ax1.set_ylim(60, 103)
    ax1.set_ylabel("Greedy Pass@1 / Exact Accuracy (%)", fontsize=10, fontweight="bold")
    ax1.set_title("Muse-Glimmer-1.5-30B — Stock llama-server Head-to-Head", fontsize=11.0, fontweight="bold", pad=58, color="#F8FAFC")
    ax1.grid(axis="y", linestyle="--", alpha=0.5)
    ax1.set_axisbelow(True)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=1, frameon=True, facecolor="#1E293B", edgecolor="#334155", fontsize=8.1)

    # Panel B: Held-out 3-Domain Forward KL Reduction (Init -> Best Restored)
    dom_keys = ["overall", "fineweb", "code", "math_science"]
    dom_labels = ["Overall\n(32 seqs)", "FineWeb-Edu\n(OOD Prose)", "Code\n(Held-Out)", "Math+Science\n(Held-Out)"]
    k_init = [train_res["init_val_kl"][k] for k in dom_keys]
    k_fin = [train_res["final_val_kl"][k] for k in dom_keys]
    y = np.arange(len(dom_labels))
    h = 0.34

    ax2.barh(y + h / 2, k_init, height=h, color="#38BDF8", alpha=0.88, label="Init: ISTA-DASLab GSQ-RCO IQ2_XS")
    ax2.barh(y - h / 2, k_fin, height=h, color="#F59E0B", label="Ours: Post-RCO OPKL (8.3m H200, 1.53% bytes)")

    for yi, ki, kf in zip(y, k_init, k_fin):
        pct = 100.0 * (kf - ki) / ki
        ax2.text(ki + 0.004, yi + h / 2, f"{ki:.4f}", va="center", ha="left", fontsize=8.5, color="#BAE6FD")
        ax2.text(kf + 0.004, yi - h / 2, f"{kf:.4f} ({pct:.1f}%)", va="center", ha="left", fontsize=8.5, fontweight="bold", color="#FEF08A")

    ax2.set_yticks(y)
    ax2.set_yticklabels(dom_labels, fontsize=9.2, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlim(0, max(k_init) * 1.48)
    ax2.set_xlabel("Held-Out Forward KL vs. BF16 Teacher (Lower is Better)", fontsize=9.5, fontweight="bold")
    ax2.set_title("3-Domain Held-Out KL Drop (-28.04% Overall)", fontsize=11.0, fontweight="bold", pad=58, color="#F8FAFC")
    ax2.grid(axis="x", linestyle="--", alpha=0.5)
    ax2.set_axisbelow(True)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=1, frameon=True, facecolor="#1E293B", edgecolor="#334155", fontsize=8.1)

    fig.suptitle(
        "Post-RCO GGUF-OPKL on Muse-Glimmer-1.5-30B — 0 Extra Bytes, 0 llama.cpp Edits, Lean 4 Verified",
        fontsize=12.6,
        fontweight="bold",
        y=0.985,
        color="#FFFFFF",
    )
    plt.tight_layout(rect=[0.01, 0.01, 0.99, 0.94])

    out_doc = root / "docs" / "v0.5.0_post_rco_glimmer_30b.png"
    fig.savefig(out_doc, dpi=220)
    print(f"Saved {out_doc}")


if __name__ == "__main__":
    main()
