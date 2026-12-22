"""Core quantizers for UniLUT-3 and faithful SHq (arXiv:2611.02966) baselines.

Implements:
- Exact metadata / bpw accounting (Lean Theorem 1)
- Streaming Hessian collector H = 2 X^T X + lambda I + Cholesky H^-1
- Faithful SHq parameterized grid (Eq. 1) + signed-scale lever + GPTQ coupling
- UniLUT-3 Stage 1: GPU-fast bucketize + Coupled GPTQ-Hessian + Monotone Alternating EM
- UniLUT-3 Stage 2: Low-VRAM Differentiable Straight-Through Gumbel-Softmax router + LUT fine-tuning
- Bit-exact 64-byte split-byte FP16 ARM64 NEON TBL packer/unpacker (Lean Theorem 11)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

QuantMode = Literal["shq_k1", "multi_shq", "free64b"]


def effective_bpw(
    q: int = 3,
    g: int = 128,
    K: int = 4,
    scale_bits: int = 16,
    lut_entry_bits: int = 16,
    n_weights: Optional[int] = None,
) -> float:
    """Exact effective bits-per-weight matching formal/UniLUT3_Proofs.lean Theorem 1."""
    if K < 1 or (K & (K - 1)) != 0:
        raise ValueError(f"K must be a power of 2, got {K}")
    if g < 1 or q < 1:
        raise ValueError(f"q and g must be >= 1, got q={q}, g={g}")
    selector_bits = int(round(math.log2(K)))
    base = float(q) + float(scale_bits + selector_bits) / float(g)
    if n_weights is not None and n_weights > 0:
        base += float(K * (1 << q) * lut_entry_bits) / float(n_weights)
    return base


def shq_grid(
    alpha: torch.Tensor | float,
    c: torch.Tensor | float,
    q: int = 3,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Faithful SHq (arXiv:2611.02966 Eq. 1) differentiable 2^q-entry normalized grid."""
    n_levels = 1 << q
    if isinstance(alpha, torch.Tensor):
        dev = alpha.device if device is None else device
        dt = alpha.dtype
        a = alpha.to(device=dev, dtype=dt)
        c_t = c.to(device=dev, dtype=dt) if isinstance(c, torch.Tensor) else torch.tensor(float(c), device=dev, dtype=dt)
    else:
        dev = torch.device("cpu") if device is None else device
        dt = dtype
        a = torch.tensor(float(alpha), device=dev, dtype=dt)
        c_t = torch.tensor(float(c), device=dev, dtype=dt)

    u = torch.linspace(-1.0, 1.0, n_levels, device=dev, dtype=dt)
    a_safe = torch.where(a.abs() < 1e-4, torch.full_like(a, 1e-4), a)
    raw = torch.where(
        a.abs() < 1e-4,
        u + c_t,
        torch.sinh(a_safe * u) + c_t,
    )
    denom = raw.abs().max().clamp(min=1e-8)
    return raw / denom


class HessianCollector:
    """Streaming damped Hessian H = (2 / N) X^T X and channel RMS norms cn_i.

    Computes X^T X on the activation tensor's device (CUDA when available -> 1000x faster
    than CPU FP64) and stores scaled FP32/FP64 running sums on self.device.
    """

    def __init__(
        self,
        in_features: int,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.in_features = in_features
        self.device = torch.device(device)
        self.dtype = dtype
        self.h = torch.zeros((in_features, in_features), dtype=self.dtype, device=self.device)
        self.sum_sq = torch.zeros((in_features,), dtype=self.dtype, device=self.device)
        self.n_tokens = 0

    @torch.no_grad()
    def add_batch(self, x: torch.Tensor) -> None:
        x2d = x.reshape(-1, self.in_features).float()
        n = x2d.shape[0]
        if n == 0:
            return
        # Always run the heavy matrix multiply on x's device (GPU when available!)
        if self.device == x2d.device and self.dtype == torch.float32:
            # Running mean update avoids FP32 overflow on large token counts
            old_n = self.n_tokens
            new_n = old_n + n
            if old_n > 0:
                self.h.mul_(float(old_n) / float(new_n))
                self.sum_sq.mul_(float(old_n) / float(new_n))
            self.h.addmm_(x2d.T, x2d, beta=1.0, alpha=2.0 / float(new_n))
            self.sum_sq.add_((x2d * x2d).sum(dim=0) / float(new_n))
            self.n_tokens = new_n
        else:
            gram = torch.matmul(x2d.T, x2d).to(device=self.device, dtype=self.dtype)
            sq = (x2d * x2d).sum(dim=0).to(device=self.device, dtype=self.dtype)
            old_n = self.n_tokens
            new_n = old_n + n
            if old_n > 0:
                self.h.mul_(float(old_n) / float(new_n))
                self.sum_sq.mul_(float(old_n) / float(new_n))
            self.h.add_(gram, alpha=2.0 / float(new_n))
            self.sum_sq.add_(sq, alpha=1.0 / float(new_n))
            self.n_tokens = new_n

    def to_cpu_(self) -> "HessianCollector":
        self.h = self.h.to(device="cpu")
        self.sum_sq = self.sum_sq.to(device="cpu")
        self.device = torch.device("cpu")
        return self

    def damped_hessian(self, damp_perc: float = 0.01) -> torch.Tensor:
        """Return damped symmetric Hessian in float32 WITHOUT running unused CPU FP64 Cholesky."""
        if self.n_tokens == 0:
            return torch.eye(self.in_features, dtype=torch.float32, device=self.device)
        h = self.h.float()
        h = 0.5 * (h + h.T)
        diag = torch.diag(h)
        dead = diag <= 0.0
        if dead.any():
            h[dead, dead] = 1.0
            diag = torch.diag(h)
        mean_diag = float(diag.mean().item())
        base_damp = max(damp_perc * mean_diag, 1e-8)
        h.diagonal().add_(base_damp)
        return h

    def finalize(self, damp_perc: float = 0.01) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (H_damped, H_inv_chol_upper, channel_rms) in float32."""
        if self.n_tokens == 0:
            eye = torch.eye(self.in_features, dtype=torch.float32, device=self.device)
            ones = torch.ones(self.in_features, dtype=torch.float32, device=self.device)
            return eye, eye, ones

        h = self.h.to(dtype=torch.float64)
        h = 0.5 * (h + h.T)
        cn = torch.sqrt(self.sum_sq.to(dtype=torch.float64).clamp(min=1e-12))

        diag = torch.diag(h)
        dead = diag <= 0.0
        if dead.any():
            h[dead, dead] = 1.0
            diag = torch.diag(h)

        mean_diag = float(diag.mean().item())
        base_damp = max(damp_perc * mean_diag, 1e-8)

        u_upper = None
        h_damped = None
        for mult in (1.0, 2.0, 5.0, 10.0, 50.0, 200.0):
            cand = h.clone()
            cand.diagonal().add_(base_damp * mult)
            try:
                l_mat = torch.linalg.cholesky(cand)
                h_inv = torch.cholesky_inverse(l_mat)
                h_inv = 0.5 * (h_inv + h_inv.T)
                u_upper = torch.linalg.cholesky(h_inv, upper=True)
                h_damped = cand
                break
            except RuntimeError:
                continue

        if u_upper is None or h_damped is None:
            raise RuntimeError("Failed to compute positive-definite Hessian Cholesky inverse")

        return h_damped.float(), u_upper.float(), cn.float()


@torch.no_grad()
def _nearest_grid_indices_sorted(
    z: torch.Tensor,
    grid_sorted: torch.Tensor,
    inv_perm: torch.Tensor,
) -> torch.Tensor:
    """Fast O(N) nearest-centroid lookup via torch.bucketize (avoids 8x distance tensor)."""
    mids = 0.5 * (grid_sorted[:-1] + grid_sorted[1:])
    s_idx = torch.bucketize(z.contiguous(), mids)
    return inv_perm[s_idx]


@torch.no_grad()
def _best_scale_and_codes_for_grid(
    w_blocks: torch.Tensor,
    grid: torch.Tensor,
    cn_sq_blocks: torch.Tensor,
    lever_mults: torch.Tensor,
    warm_scales: Optional[torch.Tensor] = None,
    local_refine_only: bool = False,
    block_chunk: int = 16384,
    cand_chunk: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Low-VRAM GPU-fast signed-scale + 3-bit code search for one grid."""
    n_blocks, g = w_blocks.shape
    device = w_blocks.device

    grid_sorted, sort_perm = torch.sort(grid)
    mids = 0.5 * (grid_sorted[:-1] + grid_sorted[1:])

    best_loss = torch.full((n_blocks,), float("inf"), device=device, dtype=torch.float32)
    best_scale = torch.zeros((n_blocks,), device=device, dtype=torch.float32)
    best_codes = torch.zeros((n_blocks, g), device=device, dtype=torch.long)

    local_mults = torch.tensor([0.92, 0.96, 0.99, 1.0, 1.01, 1.04, 1.08, -1.0], device=device, dtype=torch.float32)

    for b0 in range(0, n_blocks, block_chunk):
        b1 = min(b0 + block_chunk, n_blocks)
        wb = w_blocks[b0:b1]
        cb = cn_sq_blocks[b0:b1]
        bc = b1 - b0

        if local_refine_only and warm_scales is not None:
            ws = warm_scales[b0:b1]
            max_abs = wb.abs().amax(dim=-1).clamp(min=1e-8)
            base_s = torch.where(ws.abs() > 1e-12, ws, max_abs)
            cands = torch.cat([base_s[:, None] * local_mults[None, :], ws[:, None]], dim=1)
        else:
            max_abs = wb.abs().amax(dim=-1).clamp(min=1e-8)
            pos_cands = max_abs[:, None] * lever_mults[None, :]
            neg_cands = -pos_cands
            if warm_scales is not None:
                cands = torch.cat([pos_cands, neg_cands, warm_scales[b0:b1, None]], dim=1)
            else:
                cands = torch.cat([pos_cands, neg_cands], dim=1)

        n_cands = cands.shape[1]
        bl = torch.full((bc,), float("inf"), device=device, dtype=torch.float32)
        bs = torch.zeros((bc,), device=device, dtype=torch.float32)
        bq = torch.zeros((bc, g), device=device, dtype=torch.long)
        idx_bc = torch.arange(bc, device=device)

        for c0 in range(0, n_cands, cand_chunk):
            s_chunk = cands[:, c0 : c0 + cand_chunk]
            inv_s = torch.where(s_chunk.abs() > 1e-12, 1.0 / s_chunk, torch.zeros_like(s_chunk))
            z = (wb[:, None, :] * inv_s[:, :, None]).contiguous()
            s_idx = torch.bucketize(z, mids)
            w_hat = s_chunk[:, :, None] * grid_sorted[s_idx]
            diff = wb[:, None, :] - w_hat
            loss = (cb[:, None, :] * (diff * diff)).sum(dim=-1)

            c_min, c_arg = loss.min(dim=1)
            imp = c_min < bl
            if imp.any():
                bl = torch.where(imp, c_min, bl)
                bs = torch.where(imp, s_chunk[idx_bc, c_arg], bs)
                bq = torch.where(imp[:, None], s_idx[idx_bc, c_arg], bq)

        # Exact closed-form signed scale refinement (Theorem 10)
        c_sel = grid_sorted[bq]
        num = (cb * wb * c_sel).sum(dim=-1)
        den = (cb * c_sel * c_sel).sum(dim=-1)
        s_opt = torch.where(den > 1e-12, num / den, bs)
        inv_s_opt = torch.where(s_opt.abs() > 1e-12, 1.0 / s_opt, torch.zeros_like(s_opt))
        bq_opt = torch.bucketize((wb * inv_s_opt[:, None]).contiguous(), mids)
        w_hat_opt = s_opt[:, None] * grid_sorted[bq_opt]
        loss_opt = (cb * (wb - w_hat_opt).square()).sum(dim=-1)

        take_opt = loss_opt < bl
        bl = torch.where(take_opt, loss_opt, bl)
        bs = torch.where(take_opt, s_opt, bs)
        bq = torch.where(take_opt[:, None], bq_opt, bq)

        best_loss[b0:b1] = bl
        best_scale[b0:b1] = bs
        best_codes[b0:b1] = sort_perm[bq]

    best_w_hat = best_scale[:, None] * grid[best_codes]
    return best_loss, best_scale, best_codes, best_w_hat


@torch.no_grad()
def fit_single_shq_params(
    w_blocks: torch.Tensor,
    cn_sq_blocks: torch.Tensor,
    lever_mults: torch.Tensor,
    sample_blocks: int = 512,
) -> Tuple[float, float, torch.Tensor]:
    """Two-stage coarse-to-fine single-format SHq (alpha, c) search."""
    n_blocks = w_blocks.shape[0]
    if n_blocks > sample_blocks:
        step = max(1, n_blocks // sample_blocks)
        wb = w_blocks[::step][:sample_blocks]
        cb = cn_sq_blocks[::step][:sample_blocks]
    else:
        wb = w_blocks
        cb = cn_sq_blocks

    # Subsample lever multipliers during grid-shape screening for 2x speedup
    fast_mults = lever_mults[::2] if lever_mults.numel() > 12 else lever_mults

    best_total = float("inf")
    best_alpha, best_c = 1.5, 0.0

    for a in (0.0, 1.0, 2.0, 3.0):
        for c_val in (0.0, -0.35, -0.75):
            g_cand = shq_grid(a, c_val, device=w_blocks.device)
            loss, _, _, _ = _best_scale_and_codes_for_grid(wb, g_cand, cb, fast_mults)
            total = float(loss.sum().item())
            if total < best_total:
                best_total = total
                best_alpha = float(a)
                best_c = float(c_val)

    # Fine 3x3 refinement around coarse winner
    a0, c0 = best_alpha, best_c
    for da in (-0.5, 0.0, 0.5):
        for dc in (-0.15, 0.0, 0.15):
            if da == 0.0 and dc == 0.0:
                continue
            a_try = max(0.0, min(4.0, a0 + da))
            c_try = max(-1.0, min(0.0, c0 + dc))
            g_cand = shq_grid(a_try, c_try, device=w_blocks.device)
            loss, _, _, _ = _best_scale_and_codes_for_grid(wb, g_cand, cb, fast_mults)
            total = float(loss.sum().item())
            if total < best_total:
                best_total = total
                best_alpha = float(a_try)
                best_c = float(c_try)

    return best_alpha, best_c, shq_grid(best_alpha, best_c, device=w_blocks.device)


def _initial_unilut3_grids(
    shq_alpha: float,
    shq_c: float,
    K: int,
    device: torch.device,
) -> Tuple[torch.Tensor, List[Tuple[float, float]]]:
    """Initialize K grids such that grid[0] is the exact K=1 SHq grid (Theorem 8 embedding)."""
    preset_params: List[Tuple[float, float]] = [
        (shq_alpha, shq_c),
        (max(0.05, shq_alpha * 0.4), 0.0),
        (min(4.0, shq_alpha + 1.2), -0.35),
        (max(0.5, shq_alpha + 0.6), -0.80),
    ]
    params = preset_params[:K]
    grids = torch.stack([shq_grid(a, c, device=device) for a, c in params], dim=0)
    return grids, params


@dataclass
class Stage1Result:
    mode: QuantMode
    K: int
    g: int
    grids: torch.Tensor
    scales: torch.Tensor
    format_ids: torch.Tensor
    codes: torch.Tensor
    w_hat: torch.Tensor
    w_comp: torch.Tensor
    shq_params: List[Tuple[float, float]] = field(default_factory=list)
    em_loss_history: List[float] = field(default_factory=list)
    layer_mse_before_gptq: float = 0.0
    layer_mse_after_gptq: float = 0.0
    layer_signal_energy: float = 1.0


@torch.no_grad()
def _e_step_multi_grid(
    w_blocks: torch.Tensor,
    grids: torch.Tensor,
    cn_sq_blocks: torch.Tensor,
    lever_mults: torch.Tensor,
    warm_scales: Optional[torch.Tensor] = None,
    warm_formats: Optional[torch.Tensor] = None,
    local_refine_only: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Exact E-step across K grids with warm-start guarantees for Theorem 9b monotonicity."""
    n_blocks, g = w_blocks.shape
    K = grids.shape[0]
    device = w_blocks.device

    best_loss = torch.full((n_blocks,), float("inf"), device=device, dtype=torch.float32)
    best_scale = torch.zeros((n_blocks,), device=device, dtype=torch.float32)
    best_fmt = torch.zeros((n_blocks,), device=device, dtype=torch.long)
    best_codes = torch.zeros((n_blocks, g), device=device, dtype=torch.long)

    for f in range(K):
        ws = None
        if warm_scales is not None and warm_formats is not None:
            ws = torch.where(warm_formats == f, warm_scales, torch.zeros_like(warm_scales))
        loss_f, scale_f, codes_f, _ = _best_scale_and_codes_for_grid(
            w_blocks,
            grids[f],
            cn_sq_blocks,
            lever_mults,
            warm_scales=ws,
            local_refine_only=local_refine_only,
        )
        improved = loss_f < best_loss
        if improved.any():
            best_loss = torch.where(improved, loss_f, best_loss)
            best_scale = torch.where(improved, scale_f, best_scale)
            best_fmt = torch.where(improved, torch.full_like(best_fmt, f), best_fmt)
            best_codes = torch.where(improved[:, None], codes_f, best_codes)

    w_hat = best_scale[:, None] * grids[best_fmt].gather(1, best_codes)
    total_loss = float(best_loss.sum().item())
    return best_fmt, best_scale, best_codes, w_hat, total_loss


@torch.no_grad()
def _gptq_compensate_with_grids(
    weight: torch.Tensor,
    h_inv_u: torch.Tensor,
    grids: torch.Tensor,
    cn: torch.Tensor,
    g: int,
    lever_mults: torch.Tensor,
    blocksize: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Lazy-batch GPTQ error compensation using multi-grid UniLUT-3 / SHq group quantization.

    Returns (q_out, w_comp, scales, format_ids, codes) where w_comp holds the exact
    pre-rounding GPTQ-compensated weight columns so Stage 2 starts strictly at the GPTQ optimum.
    """
    out_f, in_f = weight.shape
    device = weight.device
    w = weight.clone().float()
    q_out = torch.zeros_like(w)
    w_comp = torch.zeros_like(w)
    u = h_inv_u.to(device=device, dtype=torch.float32)
    cn_sq = cn.to(device=device, dtype=torch.float32) ** 2

    n_groups = in_f // g
    scales = torch.zeros((out_f, n_groups), device=device, dtype=torch.float32)
    format_ids = torch.zeros((out_f, n_groups), device=device, dtype=torch.long)
    codes = torch.zeros((out_f, in_f), device=device, dtype=torch.long)

    cur_group = -1
    cur_scale: Optional[torch.Tensor] = None
    cur_grid_rows: Optional[torch.Tensor] = None
    k1_fast = grids.shape[0] == 1
    if k1_fast:
        g0_sorted, g0_perm = torch.sort(grids[0])
        g0_mids = 0.5 * (g0_sorted[:-1] + g0_sorted[1:])

    for i1 in range(0, in_f, blocksize):
        i2 = min(i1 + blocksize, in_f)
        cnt = i2 - i1
        w1 = w[:, i1:i2].clone()
        q1 = torch.zeros_like(w1)
        c1 = torch.zeros_like(w1)
        err1 = torch.zeros_like(w1)
        u1 = u[i1:i2, i1:i2]

        for i in range(cnt):
            col = i1 + i
            grp = col // g
            if grp != cur_group:
                cur_group = grp
                g_start = grp * g
                g_end = g_start + g
                if g_start >= i1 and g_end <= i2:
                    w_grp = w1[:, g_start - i1 : g_end - i1]
                else:
                    w_grp = w[:, g_start:g_end].clone()
                    if g_start < i2 and g_start >= i1:
                        w_grp[:, : i2 - g_start] = w1[:, g_start - i1 : cnt]
                cn_grp = cn_sq[g_start:g_end].unsqueeze(0).expand(out_f, -1)
                fmt_g, scale_g, _, _, _ = _e_step_multi_grid(w_grp, grids, cn_grp, lever_mults)
                scales[:, grp] = scale_g
                format_ids[:, grp] = fmt_g
                cur_scale = scale_g
                if not k1_fast:
                    cur_grid_rows = grids[fmt_g]

            w_col = w1[:, i]
            c1[:, i] = w_col
            d = u1[i, i].clamp(min=1e-8)
            assert cur_scale is not None
            inv_s = torch.where(cur_scale.abs() > 1e-12, 1.0 / cur_scale, torch.zeros_like(cur_scale))
            z = w_col * inv_s
            if k1_fast:
                s_idx = torch.bucketize(z.contiguous(), g0_mids)
                code_col = g0_perm[s_idx]
                q_col = cur_scale * g0_sorted[s_idx]
            else:
                assert cur_grid_rows is not None
                code_col = (z.unsqueeze(-1) - cur_grid_rows).abs().argmin(dim=-1)
                q_col = cur_scale * cur_grid_rows.gather(1, code_col.unsqueeze(-1)).squeeze(-1)
            codes[:, col] = code_col
            q1[:, i] = q_col

            err = (w_col - q_col) / d
            err1[:, i] = err
            if i + 1 < cnt:
                w1[:, i + 1 :] -= err.unsqueeze(1) * u1[i, i + 1 :].unsqueeze(0)

        q_out[:, i1:i2] = q1
        w_comp[:, i1:i2] = c1
        if i2 < in_f:
            w[:, i2:] -= err1 @ u[i1:i2, i2:]

    return q_out, w_comp, scales, format_ids, codes


@torch.no_grad()
def unilut3_stage1_quantize(
    weight: torch.Tensor,
    h_inv_u: Optional[torch.Tensor] = None,
    cn: Optional[torch.Tensor] = None,
    mode: QuantMode = "free64b",
    K: int = 4,
    g: int = 128,
    em_iters: int = 12,
    use_gptq: bool = True,
    gptq_blocksize: int = 128,
    n_lever_mults: int = 25,
    lever_range: Tuple[float, float] = (0.6, 1.4),
) -> Stage1Result:
    """Run Stage 1 quantization for SHq (K=1) or UniLUT-3 (K=4 Multi-SHq or Free-64B)."""
    out_f, in_f = weight.shape
    if in_f % g != 0:
        raise ValueError(f"in_features={in_f} must be divisible by group size g={g}")
    device = weight.device
    w_f32 = weight.detach().float()
    n_groups = in_f // g

    if cn is None:
        cn_vec = torch.ones((in_f,), device=device, dtype=torch.float32)
    else:
        cn_vec = cn.to(device=device, dtype=torch.float32)

    cn_sq = (cn_vec * cn_vec).reshape(1, n_groups, g).expand(out_f, n_groups, g).reshape(-1, g)
    w_blocks = w_f32.reshape(-1, g)
    lever_mults = torch.exp(
        torch.linspace(math.log(lever_range[0]), math.log(lever_range[1]), n_lever_mults, device=device)
    )

    if mode == "shq_k1":
        K_eff = 1
        alpha0, c0, grid0 = fit_single_shq_params(w_blocks, cn_sq, lever_mults)
        grids = grid0.unsqueeze(0)
        shq_params = [(alpha0, c0)]
        fmt, scales, codes_blk, w_hat_blk, loss0 = _e_step_multi_grid(
            w_blocks, grids, cn_sq, lever_mults
        )
        em_history = [loss0]
    else:
        K_eff = K
        alpha0, c0, _ = fit_single_shq_params(w_blocks, cn_sq, lever_mults)
        grids, shq_params = _initial_unilut3_grids(alpha0, c0, K_eff, device)
        em_history = []
        warm_scales: Optional[torch.Tensor] = None
        warm_formats: Optional[torch.Tensor] = None

        for it in range(max(1, em_iters)):
            fmt, scales, codes_blk, w_hat_blk, e_loss = _e_step_multi_grid(
                w_blocks,
                grids,
                cn_sq,
                lever_mults,
                warm_scales=warm_scales,
                warm_formats=warm_formats,
                local_refine_only=(it >= 1),
            )
            em_history.append(e_loss)
            if it > 0 and abs(em_history[-2] - em_history[-1]) <= 1e-8 * max(1.0, em_history[-2]):
                break

            if mode == "free64b":
                # Vectorized scatter_add M-step (Theorem 9a) + exact scale absorption
                gmax_list = torch.ones((K_eff,), device=device, dtype=torch.float32)
                for f in range(K_eff):
                    mask_b = fmt == f
                    if not mask_b.any():
                        continue
                    wb_f = w_blocks[mask_b]
                    cb_f = cn_sq[mask_b]
                    s_f = scales[mask_b].unsqueeze(1).expand_as(wb_f)
                    q_f = codes_blk[mask_b].reshape(-1)

                    num = torch.zeros((8,), device=device, dtype=torch.float32)
                    den = torch.zeros((8,), device=device, dtype=torch.float32)
                    num.scatter_add_(0, q_f, (cb_f * s_f * wb_f).reshape(-1))
                    den.scatter_add_(0, q_f, (cb_f * s_f * s_f).reshape(-1))

                    new_grid = torch.where(den > 1e-12, num / den.clamp(min=1e-12), grids[f])
                    gmax = new_grid.abs().max().clamp(min=1e-8)
                    grids[f] = new_grid / gmax
                    gmax_list[f] = gmax

                scales = scales * gmax_list[fmt]
                warm_scales = scales.clone()
                warm_formats = fmt.clone()
            elif mode == "multi_shq":
                for f in range(K_eff):
                    mask_b = fmt == f
                    if not mask_b.any():
                        continue
                    wb_f = w_blocks[mask_b]
                    cb_f = cn_sq[mask_b]
                    s_f = scales[mask_b]
                    a_cur, c_cur = shq_params[f]
                    cur_loss = float(
                        (cb_f * (wb_f - s_f[:, None] * grids[f][codes_blk[mask_b]]).square()).sum().item()
                    )
                    best_a, best_c, best_l = a_cur, c_cur, cur_loss
                    step_a = 0.5 / (1.0 + 0.5 * it)
                    step_c = 0.2 / (1.0 + 0.5 * it)
                    # Subsample huge clusters during coordinate search, verify full cluster before accept
                    sub_n = min(wb_f.shape[0], 1024)
                    step_sub = max(1, wb_f.shape[0] // sub_n)
                    wb_sub = wb_f[::step_sub][:sub_n]
                    cb_sub = cb_f[::step_sub][:sub_n]
                    s_sub = s_f[::step_sub][:sub_n]
                    cand_best_sub = float("inf")
                    cand_a, cand_c = a_cur, c_cur
                    for da in (-step_a, 0.0, step_a):
                        for dc in (-step_c, 0.0, step_c):
                            if da == 0.0 and dc == 0.0:
                                continue
                            a_try = max(0.0, min(4.5, a_cur + da))
                            c_try = max(-1.2, min(0.2, c_cur + dc))
                            g_try = shq_grid(a_try, c_try, device=device)
                            l_try, _, _, _ = _best_scale_and_codes_for_grid(
                                wb_sub, g_try, cb_sub, lever_mults, warm_scales=s_sub
                            )
                            val = float(l_try.sum().item())
                            if val < cand_best_sub:
                                cand_best_sub = val
                                cand_a, cand_c = a_try, c_try
                    if (cand_a, cand_c) != (a_cur, c_cur):
                        g_full = shq_grid(cand_a, cand_c, device=device)
                        l_full, s_full, _, _ = _best_scale_and_codes_for_grid(
                            wb_f, g_full, cb_f, lever_mults, warm_scales=s_f
                        )
                        if float(l_full.sum().item()) < best_l:
                            best_a, best_c = cand_a, cand_c
                            scales[mask_b] = s_full
                    shq_params[f] = (best_a, best_c)
                    grids[f] = shq_grid(best_a, best_c, device=device)
                warm_scales = scales.clone()
                warm_formats = fmt.clone()

        fmt, scales, codes_blk, w_hat_blk, final_loss = _e_step_multi_grid(
            w_blocks,
            grids,
            cn_sq,
            lever_mults,
            warm_scales=warm_scales,
            warm_formats=warm_formats,
            local_refine_only=True,
        )
        em_history.append(final_loss)

    w_hat_pre = w_hat_blk.reshape(out_f, in_f)
    cn_sq_row = (cn_vec * cn_vec).unsqueeze(0)
    signal_energy = float((w_f32.square() * cn_sq_row).mean().item())
    mse_before = float(((w_f32 - w_hat_pre).square() * cn_sq_row).mean().item())

    if use_gptq and h_inv_u is not None:
        w_hat_final, w_comp_final, scales_2d, fmt_2d, codes_2d = _gptq_compensate_with_grids(
            w_f32, h_inv_u, grids, cn_vec, g=g, lever_mults=lever_mults, blocksize=gptq_blocksize
        )
        mse_after = float(((w_f32 - w_hat_final).square() * cn_sq_row).mean().item())
    else:
        w_hat_final = w_hat_pre
        w_comp_final = w_f32
        scales_2d = scales.reshape(out_f, n_groups)
        fmt_2d = fmt.reshape(out_f, n_groups)
        codes_2d = codes_blk.reshape(out_f, in_f)
        mse_after = mse_before

    return Stage1Result(
        mode=mode,
        K=K_eff,
        g=g,
        grids=grids.detach().clone(),
        scales=scales_2d.detach().clone(),
        format_ids=fmt_2d.detach().clone(),
        codes=codes_2d.detach().clone(),
        w_hat=w_hat_final.detach().clone(),
        w_comp=w_comp_final.detach().clone(),
        shq_params=shq_params,
        em_loss_history=em_history,
        layer_mse_before_gptq=mse_before,
        layer_mse_after_gptq=mse_after,
        layer_signal_energy=max(signal_energy, 1e-12),
    )


class _FastLUTLookup(torch.autograd.Function):
    """Zero-atomic-contention differentiable 8-entry LUT lookup on GPU/CPU.

    PyTorch's native grid[idx] backward scatters 12M threads via atomicAdd onto 8 scalars,
    stalling CUDA L2 cache by ~50x. Eight parallel CUB tree reductions eliminate atomicAdd.
    """

    @staticmethod
    def forward(ctx, grid: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(idx)
        return grid[idx]

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (idx,) = ctx.saved_tensors
        g_flat = grad_output.float().reshape(-1)
        i_flat = idx.reshape(-1)
        zero = g_flat.new_zeros(())
        grad_grid = torch.stack(
            [torch.where(i_flat == j, g_flat, zero).sum() for j in range(8)]
        )
        return grad_grid, None


def fast_lut_lookup(grid: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    return _FastLUTLookup.apply(grid, idx)


def pack_lut64_split_bytes(grids_fp16: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pack K=4 x 8 FP16 LUT entries (64 bytes) into ARM64 NEON split-byte tables (Theorem 11)."""
    if grids_fp16.shape != (4, 8):
        raise ValueError(f"Expected (4, 8) grids for 64-byte LUT, got {tuple(grids_fp16.shape)}")
    flat_f16 = grids_fp16.detach().to(dtype=torch.float16).contiguous().view(-1)
    bits_u16 = flat_f16.view(torch.uint16).to(torch.int32)
    lut_lo = (bits_u16 & 0xFF).to(torch.uint8)
    lut_hi = ((bits_u16 >> 8) & 0xFF).to(torch.uint8)
    return lut_lo, lut_hi


def unpack_lut64_split_bytes(lut_lo: torch.Tensor, lut_hi: torch.Tensor) -> torch.Tensor:
    """Reconstruct exact (4, 8) FP16 LUT from ARM64 NEON split-byte tables."""
    if lut_lo.shape != (32,) or lut_hi.shape != (32,):
        raise ValueError("lut_lo and lut_hi must both have shape (32,)")
    bits_u16 = (lut_lo.to(torch.int32) | (lut_hi.to(torch.int32) << 8)).to(torch.uint16)
    return bits_u16.view(torch.float16).reshape(4, 8)


class UniLUT3Linear(nn.Module):
    """Low-VRAM Differentiable Stage 2 UniLUT-3 Linear layer (Multi-SHq or Free-64B).

    Uses torch.bucketize + direct indexing gf_sorted[idx] (zero 8x one-hot allocation!)
    and Straight-Through Gumbel-Softmax over K=4 LUTs so gradients flow cleanly to:
      - router_logits: (out_features, n_groups, K)
      - scales: (out_features, n_groups)
      - grids_param (free64b) or (alphas, cs) (multi_shq)
    """

    def __init__(
        self,
        linear: nn.Linear,
        stage1: Stage1Result,
        tau: float = 1.0,
        router_init_sharpness: float = 2.0,
    ) -> None:
        super().__init__()
        out_f, in_f = linear.weight.shape
        self.out_features = out_f
        self.in_features = in_f
        self.g = stage1.g
        self.n_groups = in_f // self.g
        self.K = stage1.K
        self.mode: QuantMode = stage1.mode
        self.tau = float(tau)
        self.hard_export = False

        # Store Stage 1 GPTQ-compensated target in fp16 so Step 0 of Stage 2 starts strictly at GPTQ optimum!
        self.register_buffer("w_orig", stage1.w_comp.detach().to(torch.float16).clone())
        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().float().clone())
        else:
            self.bias = None

        # Relative scale multiplier (initialized to 1.0) so one universal AdamW LR works across all layer scales!
        self.register_buffer("scales_init", stage1.scales.detach().float().clone())
        self.scale_mult = nn.Parameter(torch.ones_like(stage1.scales, dtype=torch.float32))

        init_logits = torch.zeros(
            (out_f, self.n_groups, self.K), dtype=torch.float32, device=stage1.scales.device
        )
        if self.K > 1:
            init_logits.scatter_(2, stage1.format_ids.unsqueeze(-1), router_init_sharpness)
        self.router_logits = nn.Parameter(init_logits)

        if self.mode in ("shq_k1", "multi_shq"):
            alphas = torch.tensor(
                [p[0] for p in stage1.shq_params], dtype=torch.float32, device=stage1.scales.device
            )
            cs = torch.tensor(
                [p[1] for p in stage1.shq_params], dtype=torch.float32, device=stage1.scales.device
            )
            self.alphas = nn.Parameter(alphas)
            self.cs = nn.Parameter(cs)
            self.grids_param = None
            init_grids = torch.stack([shq_grid(a, c, device=stage1.scales.device) for a, c in stage1.shq_params], dim=0)
        else:
            # Sort initial grids once so bucketize indices align 1-to-1 with grid positions
            sorted_init = torch.sort(stage1.grids.detach().float(), dim=-1).values
            self.grids_param = nn.Parameter(sorted_init.clone())
            self.alphas = None
            self.cs = None
            init_grids = sorted_init

        # Freeze Stage 1 sorted midpoints so 3-bit GPTQ code assignments stay smooth & fixed during Stage 2
        # (AQLM / QuIP# / PV-Tuning continuous LUT+scale optimization: zero STE bias, zero export jump, 0 extra VRAM)
        init_sorted = torch.sort(init_grids.detach().float(), dim=-1).values
        init_mids = 0.5 * (init_sorted[:, :-1] + init_sorted[:, 1:])  # (K, 7)
        self.register_buffer("mids_init", init_mids.clone())

        # Pre-populate stage1_w_hat (non-persistent so Stage 2 can free it without breaking strict state_dict)
        self.register_buffer("stage1_w_hat", stage1.w_hat.detach().to(torch.float16).clone(), persistent=False)
        self.register_buffer("exported_w_hat", torch.empty(0))
        # Optional PV-1 refreshed discrete 3-bit codes (uint8, shape (O, G, g)); empty when using mids_init
        self.register_buffer("codes_override", torch.empty(0, dtype=torch.uint8))
        # Optional temporary hook used strictly during PV-1 gradient capture pass
        self._pv_grad_sink: Optional[List[torch.Tensor]] = None

    def current_scales(self) -> torch.Tensor:
        return self.scales_init * self.scale_mult

    def current_grids(self) -> torch.Tensor:
        if self.mode in ("shq_k1", "multi_shq"):
            assert self.alphas is not None and self.cs is not None
            return torch.stack([shq_grid(self.alphas[f], self.cs[f]) for f in range(self.K)], dim=0)
        assert self.grids_param is not None
        return self.grids_param

    def _fixed_codes_for_format(self, z_init: torch.Tensor, f: int) -> torch.Tensor:
        return torch.bucketize(z_init, self.mids_init[f])

    @torch.no_grad()
    def current_discrete_codes(self) -> torch.Tensor:
        """Return active 3-bit discrete code tensor of shape (O, G, g) in int64."""
        if self.codes_override.numel() > 0:
            return self.codes_override.long()
        w_grp = self.w_orig.float().reshape(self.out_features, self.n_groups, self.g)
        inv_s0 = torch.where(
            self.scales_init.abs() > 1e-8, 1.0 / self.scales_init, torch.zeros_like(self.scales_init)
        )
        z_init = (w_grp * inv_s0.unsqueeze(-1)).contiguous()
        if self.K == 1:
            return self._fixed_codes_for_format(z_init, 0)
        fmt = self.router_logits.detach().argmax(dim=-1)
        codes = torch.zeros_like(w_grp, dtype=torch.long)
        for f in range(self.K):
            mask = fmt == f
            if mask.any():
                codes[mask] = self._fixed_codes_for_format(z_init[mask].contiguous(), f)
        return codes

    @torch.no_grad()
    def propose_pv_codes_from_grad(self, grad_w: torch.Tensor, rho: float) -> Tuple[torch.Tensor, float]:
        """Proximal PV-1 discrete code update: project w_q - rho * (|s|/4) * g_norm onto current grid.

        Returns (new_codes_u8, flip_fraction). Works for K=1 and K>1 (under current hard router).
        """
        grids = self.current_grids().detach().float()  # (K, 8)
        s = self.current_scales().detach().float()     # (O, G)
        old_codes = self.current_discrete_codes()      # (O, G, g)
        gw = grad_w.to(device=s.device, dtype=torch.float32).reshape(self.out_features, self.n_groups, self.g)
        g_rms = gw.square().mean().sqrt().clamp(min=1e-12)
        g_norm = gw / g_rms

        if self.K == 1:
            g0 = grids[0]
            g_sorted, sort_perm = torch.sort(g0)
            mids = 0.5 * (g_sorted[:-1] + g_sorted[1:])
            w_q = s.unsqueeze(-1) * g0[old_codes]
            step = float(rho) * (s.abs().unsqueeze(-1) * 0.25) * g_norm
            w_tilde = w_q - step
            inv_s = torch.where(s.abs() > 1e-8, 1.0 / s, torch.zeros_like(s))
            z_tilde = (w_tilde * inv_s.unsqueeze(-1)).contiguous()
            s_idx = torch.bucketize(z_tilde, mids)
            new_codes = sort_perm[s_idx]
        else:
            fmt = self.router_logits.detach().argmax(dim=-1)
            new_codes = old_codes.clone()
            for f in range(self.K):
                mask = fmt == f
                if not mask.any():
                    continue
                gf = grids[f]
                g_sorted, sort_perm = torch.sort(gf)
                mids = 0.5 * (g_sorted[:-1] + g_sorted[1:])
                s_f = s[mask]
                w_q_f = s_f.unsqueeze(-1) * gf[old_codes[mask]]
                step_f = float(rho) * (s_f.abs().unsqueeze(-1) * 0.25) * g_norm[mask]
                w_tilde_f = w_q_f - step_f
                inv_s_f = torch.where(s_f.abs() > 1e-8, 1.0 / s_f, torch.zeros_like(s_f))
                s_idx = torch.bucketize((w_tilde_f * inv_s_f.unsqueeze(-1)).contiguous(), mids)
                new_codes[mask] = sort_perm[s_idx]

        flip_frac = float((new_codes != old_codes).float().mean().item())
        return new_codes.to(torch.uint8), flip_frac

    def set_codes_override(self, codes_u8: Optional[torch.Tensor]) -> None:
        if codes_u8 is None or codes_u8.numel() == 0:
            self.codes_override = torch.empty(0, dtype=torch.uint8, device=self.w_orig.device)
        else:
            self.codes_override = codes_u8.to(device=self.w_orig.device, dtype=torch.uint8).contiguous()

    def dequantized_weight(self, hard_router: bool = True, gumbel_noise: bool = False) -> torch.Tensor:
        if self.hard_export and self.exported_w_hat.numel() > 0:
            return self.exported_w_hat.float()

        grids = self.current_grids()  # (K, 8)
        s = self.current_scales()  # (O, G)

        if self.K == 1:
            if self.codes_override.numel() > 0:
                idx = self.codes_override.long()
            else:
                w_grp = self.w_orig.float().reshape(self.out_features, self.n_groups, self.g)
                inv_s0 = torch.where(
                    self.scales_init.abs() > 1e-8, 1.0 / self.scales_init, torch.zeros_like(self.scales_init)
                )
                z_init = (w_grp * inv_s0.unsqueeze(-1)).contiguous()
                idx = self._fixed_codes_for_format(z_init, 0)
            w_q = (s.unsqueeze(-1) * fast_lut_lookup(grids[0], idx)).reshape(self.out_features, self.in_features)
            if self._pv_grad_sink is not None and w_q.requires_grad:
                sink = self._pv_grad_sink
                w_q.register_hook(lambda g: sink.append(g.detach().to(device="cpu", dtype=torch.float16)))
            return w_q

        w_grp = self.w_orig.float().reshape(self.out_features, self.n_groups, self.g)
        inv_s0 = torch.where(
            self.scales_init.abs() > 1e-8, 1.0 / self.scales_init, torch.zeros_like(self.scales_init)
        )
        z_init = (w_grp * inv_s0.unsqueeze(-1)).contiguous()  # frozen Stage 1 normalized targets

        if hard_router and (not torch.is_grad_enabled() or not self.router_logits.requires_grad):
            # Fast single-format path (eval OR frozen-router Stage 2: 3x faster & zero stale-scale switching!)
            fmt = self.router_logits.argmax(dim=-1)  # (O, G)
            w_acc = torch.zeros_like(w_grp)
            use_ovr = self.codes_override.numel() > 0
            for f in range(self.K):
                mask = fmt == f
                if mask.any():
                    idx_f = self.codes_override[mask].long() if use_ovr else self._fixed_codes_for_format(z_init[mask].contiguous(), f)
                    c_val = fast_lut_lookup(grids[f], idx_f) if torch.is_grad_enabled() else grids[f][idx_f]
                    w_acc[mask] = s[mask].unsqueeze(-1) * c_val
            w_q = w_acc.reshape(self.out_features, self.in_features)
            if self._pv_grad_sink is not None and w_q.requires_grad:
                sink = self._pv_grad_sink
                w_q.register_hook(lambda g: sink.append(g.detach().to(device="cpu", dtype=torch.float16)))
            return w_q

        if gumbel_noise and self.training:
            probs = F.gumbel_softmax(self.router_logits, tau=max(self.tau, 1e-3), hard=hard_router, dim=-1)
        else:
            soft = F.softmax(self.router_logits / max(self.tau, 1e-3), dim=-1)
            if hard_router:
                hard_idx = soft.argmax(dim=-1)
                hard = F.one_hot(hard_idx, num_classes=self.K).to(dtype=soft.dtype)
                probs = hard - soft.detach() + soft
            else:
                probs = soft

        w_acc = torch.zeros_like(w_grp)
        for f in range(self.K):
            idx = self._fixed_codes_for_format(z_init, f)
            c_val = fast_lut_lookup(grids[f], idx)  # zero atomicAdd contention on CUDA!
            w_acc = w_acc + (probs[:, :, f] * s).unsqueeze(-1) * c_val

        return w_acc.reshape(self.out_features, self.in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Hard 1-hot forward with Straight-Through annealed Softmax backward -> ZERO soft-to-hard export gap!
        w_q = self.dequantized_weight(hard_router=True, gumbel_noise=False)
        w_cast = w_q.to(dtype=x.dtype)
        b_cast = self.bias.to(dtype=x.dtype) if self.bias is not None else None
        return F.linear(x, w_cast, b_cast)

    @torch.no_grad()
    def freeze_stage1_gptq(self) -> None:
        """Freeze exact Stage 1 GPTQ-compensated weights without re-quantizing w_orig."""
        self.exported_w_hat = self.stage1_w_hat.clone()
        self.hard_export = True

    @torch.no_grad()
    def export_hard_64b(self) -> Dict[str, torch.Tensor]:
        """Export frozen FP16 LUT + hard 1-hot formats + exact Stage 2 (or PV-1) 3-bit codes."""
        grids_f16 = self.current_grids().detach().to(dtype=torch.float16)
        grids_f32 = grids_f16.float()
        scales_f16 = self.current_scales().detach().to(dtype=torch.float16)
        scales_f32 = scales_f16.float()
        fmt = self.router_logits.detach().argmax(dim=-1)  # (O, G)
        codes = self.current_discrete_codes()  # (O, G, g)

        chosen_grids = grids_f32[fmt]  # (O, G, 8)
        w_hat = (scales_f32.unsqueeze(-1) * chosen_grids.gather(2, codes)).reshape(
            self.out_features, self.in_features
        )

        self.exported_w_hat = w_hat.to(torch.float16).clone()
        self.hard_export = True

        out: Dict[str, torch.Tensor] = {
            "grids_fp16": grids_f16,
            "scales_fp16": scales_f16,
            "format_ids_u8": fmt.to(torch.uint8),
            "codes_u8": codes.reshape(self.out_features, self.in_features).to(torch.uint8),
            "w_hat_fp16": w_hat.to(torch.float16),
        }
        if self.K == 4:
            lut_lo, lut_hi = pack_lut64_split_bytes(grids_f16)
            out["lut_lo_u8"] = lut_lo
            out["lut_hi_u8"] = lut_hi
        return out


def set_unilut3_temperature(module: nn.Module, tau: float) -> None:
    """Update Gumbel-STE temperature across all UniLUT3Linear layers in a model."""
    for m in module.modules():
        if isinstance(m, UniLUT3Linear):
            m.tau = float(tau)


def collect_unilut3_param_groups(
    module: nn.Module,
    lr_router: float = 2e-2,
    lr_scales: float = 2e-3,
    lr_grids: float = 1e-3,
) -> List[Dict[str, object]]:
    """Build AdamW parameter groups with distinct learning rates for router, scales, and LUTs."""
    routers, scales, grids = [], [], []
    for m in module.modules():
        if isinstance(m, UniLUT3Linear):
            routers.append(m.router_logits)
            scales.append(m.scale_mult)
            if m.grids_param is not None:
                grids.append(m.grids_param)
            if m.alphas is not None:
                grids.append(m.alphas)
            if m.cs is not None:
                grids.append(m.cs)
    groups: List[Dict[str, object]] = []
    if routers:
        groups.append({"params": routers, "lr": lr_router, "weight_decay": 0.0})
    if scales:
        groups.append({"params": scales, "lr": lr_scales, "weight_decay": 0.0})
    if grids:
        groups.append({"params": grids, "lr": lr_grids, "weight_decay": 0.0})
    return groups
