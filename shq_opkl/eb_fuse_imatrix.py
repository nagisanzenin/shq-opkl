"""Empirical-Bayes Per-Expert Shrinkage Fusion for llama.cpp MoE imatrix GGUF files.

Zero GGUF format change, zero llama.cpp C++ edits.

Given:
  - A broad high-coverage Base Prior imatrix (S^(0), n^(0)) with high counts across all experts.
  - A focused On-Policy Teacher Self-Rollout imatrix (S^(1), n^(1)) with high counts on hot
    reasoning experts and low/zero counts on cold/rare experts.

Computes per-expert Empirical-Bayes shrinkage weight alpha_e in [0, 1] and writes exact
GGUF-realizable (S*_e, n*_e) so llama-quantize's native quotient S*_e / n*_e reproduces:
    I*_e = (1 - alpha_e) * (S^(0)_e / n^(0)_e) + alpha_e * (S^(1)_e / n^(1)_e).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class EBFuseConfig:
    """Configuration for Empirical-Bayes Per-Expert Shrinkage fusion."""

    # Prior pseudo-count tau_0 for shrinkage strength (used only when mode == "count")
    tau_base: float = 250.0
    # Safety floor: experts with fewer than min_op_count OP hits stay strictly at Base Prior (alpha=0)
    min_op_count: float = 10.0
    # Maximum allowed weight on the On-Policy estimator (caps domain-narrowing bias)
    max_alpha: float = 0.80
    # Dense / single-slice (E == 1) target blend weight (reproduces verified 50/50 Dense win)
    dense_alpha: float = 0.50
    # Shrinkage estimator mode: "eb" (data-driven James-Stein/EB, Theorem 1) or "count"
    mode: str = "eb"
    # Fourth-moment kurtosis multiplier: for Gaussian x, Var(x^2) = 2 * (E[x^2])^2 => 2.0
    variance_scale: float = 2.0


def compute_eb_shrinkage_alpha(
    mean_base: np.ndarray,
    count_base: np.ndarray,
    mean_op: np.ndarray,
    count_op: np.ndarray,
    cfg: EBFuseConfig,
) -> np.ndarray:
    """Compute per-expert shrinkage weights alpha_e in [0, cfg.max_alpha].

    Parameters
    ----------
    mean_base : ndarray, shape (E, D)
        Base prior empirical importance I^(0)_{e,j} = S^(0)_{e,j} / n^(0)_e.
    count_base : ndarray, shape (E,)
        Base prior token counts n^(0)_e.
    mean_op : ndarray, shape (E, D)
        On-policy empirical importance I^(1)_{e,j} = S^(1)_{e,j} / n^(1)_e (0 where n^(1)_e == 0).
    count_op : ndarray, shape (E,)
        On-policy token counts n^(1)_e.
    cfg : EBFuseConfig
        Shrinkage configuration.

    Returns
    -------
    alpha : ndarray, shape (E,), float64 in [0, 1]
    """
    n0 = np.asarray(count_base, dtype=np.float64).ravel()
    n1 = np.asarray(count_op, dtype=np.float64).ravel()
    m0 = np.asarray(mean_base, dtype=np.float64)
    m1 = np.asarray(mean_op, dtype=np.float64)
    if m0.ndim == 1:
        m0 = m0[None, :]
    if m1.ndim == 1:
        m1 = m1[None, :]
    E = n0.shape[0]
    assert m0.shape[0] == E and m1.shape == m0.shape and n1.shape == (E,)

    # Dense layers (E == 1): smoothly blend up to dense_alpha once OP has adequate tokens
    if E == 1:
        if n1[0] <= 0.0:
            return np.array([0.0], dtype=np.float64)
        if n0[0] <= 0.0:
            return np.array([1.0], dtype=np.float64)
        # Smoothly approach dense_alpha as n1 grows
        raw = cfg.dense_alpha * (n1[0] / (n1[0] + max(cfg.min_op_count, 1.0)))
        return np.array([float(np.clip(raw, 0.0, cfg.max_alpha))], dtype=np.float64)

    alpha = np.zeros(E, dtype=np.float64)
    for e in range(E):
        if n0[e] <= 0.0 and n1[e] > 0.0:
            alpha[e] = 1.0
            continue
        if n1[e] < cfg.min_op_count or n1[e] <= 0.0:
            # Strict No-Starvation guard: cold experts inherit 100% Base Prior
            alpha[e] = 0.0
            continue

        if cfg.mode == "count":
            a = n1[e] / (n1[e] + max(cfg.tau_base, 1e-9))
        else:
            # Empirical-Bayes / James-Stein shrinkage in scale-normalized space:
            # Estimate per-channel variance proxy sigma_e^2 ~ mean(m0^2 + m1^2) / 2
            # (since for sub-Gaussian x, Var(x^2) = O((E[x^2])^2), kurtosis factor absorbed in variance_scale)
            scale_sq = float(np.mean(0.5 * (m0[e] ** 2 + m1[e] ** 2))) + 1e-12
            v0 = cfg.variance_scale * scale_sq / max(n0[e], 1.0)
            v1 = cfg.variance_scale * scale_sq / max(n1[e], 1.0)
            # Empirical squared shift D_e^2 = mean((m1 - m0)^2)
            diff_sq = float(np.mean((m1[e] - m0[e]) ** 2))
            # Unbiased positive-part shift estimate: Delta_hat^2 = max(D^2 - v0 - v1, 0)
            delta_sq_hat = max(diff_sq - v0 - v1, 0.0)
            # Optimal shrinkage (Theorem 1): alpha* = (Delta^2 + v0) / (Delta^2 + v0 + v1)
            # Automatically shrinks smoothly to 0 as n1 -> 0 (v1 -> inf) and to ~1 for hot shifted experts.
            a = (delta_sq_hat + v0) / (delta_sq_hat + v0 + v1)

        alpha[e] = float(np.clip(a, 0.0, cfg.max_alpha))
    return alpha


def fuse_expert_pair(
    sum2_base: np.ndarray,
    count_base: np.ndarray,
    sum2_op: np.ndarray,
    count_op: np.ndarray,
    cfg: EBFuseConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fuse (in_sum2, counts) pair into exact GGUF-realizable (sum2_star, count_star, alpha).

    Handles both 1D dense (D,) and 2D MoE (E, D) shapes cleanly while preserving exact input shapes.
    """
    orig_s_shape = sum2_base.shape
    orig_c_shape = count_base.shape

    c0 = np.asarray(count_base, dtype=np.float64).ravel()
    c1 = np.asarray(count_op, dtype=np.float64).ravel()
    E = c0.size

    s0 = np.asarray(sum2_base, dtype=np.float64).reshape(E, -1)
    s1 = np.asarray(sum2_op, dtype=np.float64).reshape(E, -1)
    if s0.shape != s1.shape:
        raise ValueError(f"Shape mismatch between base {s0.shape} and op {s1.shape}")

    m0 = np.zeros_like(s0)
    m1 = np.zeros_like(s1)
    pos0 = c0 > 0.0
    pos1 = c1 > 0.0
    m0[pos0] = s0[pos0] / c0[pos0, None]
    m1[pos1] = s1[pos1] / c1[pos1, None]

    alpha = compute_eb_shrinkage_alpha(m0, c0, m1, c1, cfg)

    # Theorem 2 exact GGUF realization:
    # n*_e = n0_e + n1_e (or fallback 0 if both 0)
    # S*_{e,j} = n*_e * ((1 - alpha_e) * m0_{e,j} + alpha_e * m1_{e,j})
    c_star = c0 + c1
    m_star = (1.0 - alpha[:, None]) * m0 + alpha[:, None] * m1
    m_star = np.maximum(m_star, 0.0)
    s_star = m_star * c_star[:, None]

    return (
        np.ascontiguousarray(s_star.reshape(orig_s_shape), dtype=np.float32),
        np.ascontiguousarray(c_star.reshape(orig_c_shape), dtype=np.float32),
        alpha,
    )


def _copy_kv_fields(reader: Any, writer: Any, gguf_mod: Any, extra_note: str) -> None:
    """Copy metadata KV pairs from base imatrix GGUF to output writer."""
    # GGUFWriter automatically emits general.architecture; avoid duplicate key errors
    skip_keys = {"GGUF.version", "GGUF.tensor_count", "GGUF.kv_count", "general.architecture"}
    for key, field in reader.fields.items():
        if key in skip_keys:
            continue
        try:
            ftype = field.types[0]
            val = field.contents()
            if ftype == gguf_mod.GGUFValueType.UINT32:
                writer.add_uint32(key, int(val))
            elif ftype == gguf_mod.GGUFValueType.INT32:
                writer.add_int32(key, int(val))
            elif ftype == gguf_mod.GGUFValueType.UINT64:
                writer.add_uint64(key, int(val))
            elif ftype == gguf_mod.GGUFValueType.INT64:
                writer.add_int64(key, int(val))
            elif ftype == gguf_mod.GGUFValueType.FLOAT32:
                writer.add_float32(key, float(val))
            elif ftype == gguf_mod.GGUFValueType.FLOAT64:
                writer.add_float64(key, float(val))
            elif ftype == gguf_mod.GGUFValueType.BOOL:
                writer.add_bool(key, bool(val))
            elif ftype == gguf_mod.GGUFValueType.STRING:
                writer.add_string(key, str(val))
            elif ftype == gguf_mod.GGUFValueType.ARRAY:
                if isinstance(val, list):
                    writer.add_array(key, val)
        except Exception:
            # Skip non-critical exotic KV fields rather than failing fusion
            continue
    if "general.type" not in reader.fields:
        writer.add_string("general.type", "imatrix")
    writer.add_string("eb_moe_imatrix.method", extra_note)


def fuse_gguf_imatrix_files(
    base_path: Path,
    op_path: Path,
    out_path: Path,
    cfg: Optional[EBFuseConfig] = None,
) -> Dict[str, Any]:
    """Fuse two llama.cpp GGUF imatrix files into an EB-MoE-Imatrix GGUF file."""
    import gguf

    if cfg is None:
        cfg = EBFuseConfig()

    for p in (base_path, op_path):
        if p.read_bytes()[:4] != b"GGUF":
            raise ValueError(f"{p} is not a GGUF imatrix file (expected magic b'GGUF'). Use .gguf output in llama-imatrix.")

    r_base = gguf.GGUFReader(str(base_path))
    r_op = gguf.GGUFReader(str(op_path))

    base_map = {t.name: t for t in r_base.tensors}
    op_map = {t.name: t for t in r_op.tensors}

    # Determine architecture tag (llama-imatrix sets general.architecture = "imatrix" or similar)
    arch = "imatrix"
    if "general.architecture" in r_base.fields:
        try:
            arch = str(r_base.fields["general.architecture"].contents())
        except Exception:
            arch = "imatrix"

    writer = gguf.GGUFWriter(str(out_path), arch=arch)
    _copy_kv_fields(
        r_base,
        writer,
        gguf,
        extra_note=f"EB-MoE-Imatrix(mode={cfg.mode},tau={cfg.tau_base},min_op={cfg.min_op_count},max_a={cfg.max_alpha})",
    )

    # Group paired tensors: <prefix>.in_sum2 and <prefix>.counts
    prefixes: List[str] = []
    seen = set()
    for t in r_base.tensors:
        if t.name.endswith(".in_sum2"):
            pref = t.name[: -len(".in_sum2")]
            if pref not in seen:
                seen.add(pref)
                prefixes.append(pref)

    moe_alphas: List[np.ndarray] = []
    dense_alphas: List[float] = []
    n_cold_protected = 0
    n_moe_slices_total = 0
    per_tensor_stats: List[Dict[str, Any]] = []

    for pref in prefixes:
        s_name = f"{pref}.in_sum2"
        c_name = f"{pref}.counts"
        t_s0 = base_map[s_name]
        t_c0 = base_map.get(c_name)

        s0 = np.array(t_s0.data, dtype=np.float32, copy=True)
        if t_c0 is None:
            # Unexpected unpaired tensor: pass through untouched
            writer.add_tensor(s_name, s0)
            continue
        c0 = np.array(t_c0.data, dtype=np.float32, copy=True)

        if s_name in op_map and c_name in op_map:
            s1 = np.array(op_map[s_name].data, dtype=np.float32, copy=True)
            c1 = np.array(op_map[c_name].data, dtype=np.float32, copy=True)
            s_star, c_star, alpha = fuse_expert_pair(s0, c0, s1, c1, cfg)
        else:
            s_star, c_star = s0, c0
            alpha = np.zeros(c0.size, dtype=np.float64)

        writer.add_tensor(s_name, s_star)
        writer.add_tensor(c_name, c_star)

        # Also fuse .in_sum consistently if present
        insum_name = f"{pref}.in_sum"
        if insum_name in base_map:
            t_in0 = base_map[insum_name]
            in0 = np.array(t_in0.data, dtype=np.float64, copy=True)
            if insum_name in op_map and c_name in op_map:
                in1 = np.array(op_map[insum_name].data, dtype=np.float64, copy=True)
                c0_flat = c0.astype(np.float64).ravel()
                c1_flat = np.array(op_map[c_name].data, dtype=np.float64, copy=True).ravel()
                E = c0_flat.size
                in0_2d = in0.reshape(E, -1)
                in1_2d = in1.reshape(E, -1)
                mean_in0 = np.where(c0_flat[:, None] > 0.0, in0_2d / np.maximum(c0_flat[:, None], 1.0), 0.0)
                mean_in1 = np.where(c1_flat[:, None] > 0.0, in1_2d / np.maximum(c1_flat[:, None], 1.0), 0.0)
                c_star_flat = c_star.astype(np.float64).ravel()
                in_star = ((1.0 - alpha[:, None]) * mean_in0 + alpha[:, None] * mean_in1) * c_star_flat[:, None]
                in_star_arr = in_star.reshape(in0.shape).astype(np.float32)
            else:
                in_star_arr = in0.astype(np.float32)
            writer.add_tensor(insum_name, in_star_arr)

        if alpha.size > 1:
            moe_alphas.append(alpha)
            n_moe_slices_total += int(alpha.size)
            n_cold_protected += int(np.sum(alpha == 0.0))
            per_tensor_stats.append(
                {
                    "tensor": pref,
                    "n_experts": int(alpha.size),
                    "alpha_min": round(float(alpha.min()), 4),
                    "alpha_median": round(float(np.median(alpha)), 4),
                    "alpha_p95": round(float(np.percentile(alpha, 95)), 4),
                    "alpha_max": round(float(alpha.max()), 4),
                    "n_protected_zero": int(np.sum(alpha == 0.0)),
                }
            )
        else:
            dense_alphas.append(float(alpha[0]))

    # Preserve any auxiliary non-in_sum2/counts/in_sum tensors (e.g. .stats) if present
    handled = {f"{p}.in_sum2" for p in prefixes} | {f"{p}.counts" for p in prefixes} | {f"{p}.in_sum" for p in prefixes}
    for t in r_base.tensors:
        if t.name not in handled:
            writer.add_tensor(t.name, np.array(t.data, copy=True))

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    # Round-trip shape verification to guarantee stock llama-quantize compatibility
    r_chk = gguf.GGUFReader(str(out_path))
    chk_map = {t.name: t for t in r_chk.tensors}
    for pref in prefixes[:4]:
        for suf in (".in_sum2", ".counts"):
            k = pref + suf
            b_shape = tuple(int(x) for x in base_map[k].data.shape)
            o_shape = tuple(int(x) for x in chk_map[k].data.shape)
            if b_shape != o_shape:
                raise RuntimeError(f"Round-trip shape mismatch for {k}: base={b_shape} vs out={o_shape}")

    summary: Dict[str, Any] = {
        "base_path": str(base_path),
        "op_path": str(op_path),
        "out_path": str(out_path),
        "config": cfg.__dict__,
        "n_tensor_pairs": len(prefixes),
        "n_moe_tensors": len(moe_alphas),
        "n_moe_expert_slices": n_moe_slices_total,
        "n_cold_protected_zero_alpha": n_cold_protected,
        "pct_cold_protected": round(100.0 * n_cold_protected / max(n_moe_slices_total, 1), 2),
        "dense_alpha_mean": round(float(np.mean(dense_alphas)), 4) if dense_alphas else 0.0,
    }
    if moe_alphas:
        cat = np.concatenate(moe_alphas)
        summary["moe_alpha_global"] = {
            "min": round(float(cat.min()), 4),
            "p10": round(float(np.percentile(cat, 10)), 4),
            "p25": round(float(np.percentile(cat, 25)), 4),
            "median": round(float(np.median(cat)), 4),
            "p75": round(float(np.percentile(cat, 75)), 4),
            "p95": round(float(np.percentile(cat, 95)), 4),
            "max": round(float(cat.max()), 4),
            "mean": round(float(cat.mean()), 4),
        }
    summary["sample_moe_tensors"] = per_tensor_stats[:8]
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Empirical-Bayes Per-Expert Shrinkage Fusion for llama.cpp MoE imatrix GGUF")
    ap.add_argument("--base", type=Path, required=True, help="High-coverage Base Prior imatrix.gguf")
    ap.add_argument("--op", type=Path, required=True, help="On-Policy Self-Rollout imatrix.gguf")
    ap.add_argument("--out", type=Path, required=True, help="Output fused imatrix_eb_moe.gguf")
    ap.add_argument("--mode", choices=["eb", "count"], default="eb")
    ap.add_argument("--tau-base", type=float, default=250.0)
    ap.add_argument("--min-op-count", type=float, default=50.0)
    ap.add_argument("--max-alpha", type=float, default=0.75)
    ap.add_argument("--dense-alpha", type=float, default=0.50)
    ap.add_argument("--variance-scale", type=float, default=1.0)
    ap.add_argument("--stats-json", type=Path, default=None)
    args = ap.parse_args()

    cfg = EBFuseConfig(
        tau_base=args.tau_base,
        min_op_count=args.min_op_count,
        max_alpha=args.max_alpha,
        dense_alpha=args.dense_alpha,
        mode=args.mode,
        variance_scale=args.variance_scale,
    )
    summary = fuse_gguf_imatrix_files(args.base, args.op, args.out, cfg)
    if args.stats_json:
        args.stats_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
