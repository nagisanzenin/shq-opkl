"""Bit-exact differentiable PyTorch codecs, STE/PV-Tuning re-packers, and in-place GGUF patcher.

Supports native llama.cpp quantization formats with ZERO format changes:
  - Q2_K    (84 B / 256 weights = 2.625 bpw): FP16 d/dmin + 4-bit sc/m (g=16) + 2-bit integer q
  - Q3_K    (110 B / 256 weights = 3.4375 bpw): FP16 d + signed 6-bit sc (g=16) + signed 3-bit integer q
  - IQ2_XXS (66 B / 256 weights = 2.0625 bpw): FP16 d + 4-bit ls (g=32) + 256-entry 8D lattice + 128-entry even-parity signs
  - IQ3_XXS (98 B / 256 weights = 3.0625 bpw): FP16 d + 4-bit ls (g=32) + 256-entry 4D lattice + 128-entry even-parity signs

Every unpack -> dequant -> pack path is unit-tested to 0.0 float32 diff and 0-byte binary roundtrip diff
against official `gguf.quants`.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Dict, Mapping, Tuple

import gguf
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from gguf import quants as gq

QK_K = 256


# ---------------------------------------------------------------------------
# Lookup tables extracted directly from official gguf.quants
# ---------------------------------------------------------------------------

def _get_iq2_tables() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if gq.IQ2_XXS.grid is None:
        gq.IQ2_XXS.init_grid()
    grid = np.asarray(gq.IQ2_XXS.grid, dtype=np.float32).reshape(256, 8)
    ksigns_u8 = np.frombuffer(gq.IQ2_XXS.ksigns, dtype=np.uint8)  # (128,)
    bits = ((ksigns_u8[:, None] >> np.arange(8, dtype=np.uint8)[None, :]) & 1)
    ksigns_f32 = np.where(bits == 0, 1.0, -1.0).astype(np.float32)  # (128, 8)
    mask_to_sidx = np.full(256, -1, dtype=np.int32)
    for idx, byte_val in enumerate(ksigns_u8):
        mask_to_sidx[int(byte_val)] = idx
    return grid, ksigns_f32, mask_to_sidx


def _get_iq3_tables() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if gq.IQ3_XXS.grid is None:
        gq.IQ3_XXS.init_grid()
    grid = np.asarray(gq.IQ3_XXS.grid, dtype=np.float32).reshape(256, 4)
    _, ksigns_f32, mask_to_sidx = _get_iq2_tables()
    return grid, ksigns_f32, mask_to_sidx


def _ste_round_clamp(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    y = x.clamp(lo, hi).round()
    return x + (y - x).detach()


def _ste_fp16(x: torch.Tensor) -> torch.Tensor:
    y = x.to(torch.float16).to(x.dtype)
    return x + (y - x).detach()


# ---------------------------------------------------------------------------
# Q2_K: Bit-exact unpack / dequant / pack
# ---------------------------------------------------------------------------

def unpack_q2_k(blocks: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Unpack (n_blocks, 84) uint8 -> (d[N], dmin[N], sc[N,16], m[N,16], q[N,16,16])."""
    assert blocks.ndim == 2 and blocks.shape[1] == 84, f"Bad Q2_K shape: {blocks.shape}"
    n = blocks.shape[0]
    scales_raw = blocks[:, :16]
    qs_raw = blocks[:, 16:80]
    d = blocks[:, 80:82].copy().view(np.float16).astype(np.float32).reshape(n)
    dmin = blocks[:, 82:84].copy().view(np.float16).astype(np.float32).reshape(n)
    sc = (scales_raw & np.uint8(0x0F)).astype(np.float32)  # (N, 16)
    m = (scales_raw >> np.uint8(4)).astype(np.float32)    # (N, 16)
    shift = np.array([0, 2, 4, 6], dtype=np.uint8).reshape(1, 1, 4, 1)
    q = ((qs_raw.reshape(n, 2, 1, 32) >> shift) & np.uint8(3)).reshape(n, 16, 16).astype(np.float32)
    return d, dmin, sc, m, q


def pack_q2_k(d: np.ndarray, dmin: np.ndarray, sc: np.ndarray, m: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Pack (d[N], dmin[N], sc[N,16], m[N,16], q[N,16,16]) -> (N, 84) uint8 bit-exactly."""
    n = d.shape[0]
    sc_u8 = np.clip(np.rint(sc), 0, 15).astype(np.uint8)
    m_u8 = np.clip(np.rint(m), 0, 15).astype(np.uint8)
    scales_raw = (sc_u8 & np.uint8(0x0F)) | ((m_u8 & np.uint8(0x0F)) << np.uint8(4))

    q_u8 = np.clip(np.rint(q), 0, 3).astype(np.uint8).reshape(n, 2, 4, 32)
    qs_raw = (
        q_u8[:, :, 0, :]
        | (q_u8[:, :, 1, :] << np.uint8(2))
        | (q_u8[:, :, 2, :] << np.uint8(4))
        | (q_u8[:, :, 3, :] << np.uint8(6))
    ).reshape(n, 64)

    d_u8 = d.astype(np.float16).reshape(n, 1).view(np.uint8)
    dmin_u8 = dmin.astype(np.float16).reshape(n, 1).view(np.uint8)
    return np.concatenate([scales_raw, qs_raw, d_u8, dmin_u8], axis=1).astype(np.uint8, copy=False)


# ---------------------------------------------------------------------------
# Q3_K: Bit-exact unpack / dequant / pack
# ---------------------------------------------------------------------------

def unpack_q3_k(blocks: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unpack (n_blocks, 110) uint8 -> (d[N], sc[N,16] in -32..31, q[N,16,16] in -4..3)."""
    assert blocks.ndim == 2 and blocks.shape[1] == 110, f"Bad Q3_K shape: {blocks.shape}"
    n = blocks.shape[0]
    hmask = blocks[:, :32]
    qs = blocks[:, 32:96]
    scales_raw = blocks[:, 96:108]
    d = blocks[:, 108:110].copy().view(np.float16).astype(np.float32).reshape(n)

    lscales = (scales_raw[:, :8].reshape(n, 1, 8) >> np.array([0, 4], dtype=np.uint8).reshape(1, 2, 1)).reshape(n, 16)
    hscales = (scales_raw[:, 8:12].reshape(n, 1, 4) >> np.array([0, 2, 4, 6], dtype=np.uint8).reshape(1, 4, 1)).reshape(n, 16)
    sc_u = (lscales & np.uint8(0x0F)) | ((hscales & np.uint8(0x03)) << np.uint8(4))
    sc = (sc_u.astype(np.int8) - np.int8(32)).astype(np.float32)

    ql = (qs.reshape(n, 2, 1, 32) >> np.array([0, 2, 4, 6], dtype=np.uint8).reshape(1, 1, 4, 1)).reshape(n, 16, 16) & np.uint8(3)
    qh = (hmask.reshape(n, 1, 1, 32) >> np.arange(8, dtype=np.uint8).reshape(1, 1, 8, 1)).reshape(n, 16, 16) & np.uint8(1)
    qh = qh ^ np.uint8(1)
    q = (ql.astype(np.int8) - (qh << np.uint8(2)).astype(np.int8)).astype(np.float32)
    return d, sc, q


def pack_q3_k(d: np.ndarray, sc: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Pack (d[N], sc[N,16] in -32..31, q[N,16,16] in -4..3) -> (N, 110) uint8 bit-exactly."""
    n = d.shape[0]
    q_i8 = np.clip(np.rint(q), -4, 3).astype(np.int8)
    # q in [-4..3] => q_u in [0..7] = q + 4; ql = q_u & 3; hbit = (q_u >> 2) & 1 (1 when q >= 0!)
    q_u = (q_i8 + np.int8(4)).astype(np.uint8)
    ql = (q_u & np.uint8(3)).reshape(n, 2, 4, 32)
    qs = (
        ql[:, :, 0, :]
        | (ql[:, :, 1, :] << np.uint8(2))
        | (ql[:, :, 2, :] << np.uint8(4))
        | (ql[:, :, 3, :] << np.uint8(6))
    ).reshape(n, 64)

    hbit = ((q_u >> np.uint8(2)) & np.uint8(1)).reshape(n, 8, 32)
    hmask = np.zeros((n, 32), dtype=np.uint8)
    for b in range(8):
        hmask |= hbit[:, b, :] << np.uint8(b)

    sc_u = np.clip(np.rint(sc) + 32, 0, 63).astype(np.uint8)
    lo = sc_u & np.uint8(0x0F)  # (N, 16)
    hi = (sc_u >> np.uint8(4)) & np.uint8(0x03)  # (N, 16)
    lscales = lo[:, 0:8] | (lo[:, 8:16] << np.uint8(4))
    hscales = hi[:, 0:4] | (hi[:, 4:8] << np.uint8(2)) | (hi[:, 8:12] << np.uint8(4)) | (hi[:, 12:16] << np.uint8(6))
    scales_raw = np.concatenate([lscales, hscales], axis=1)

    d_u8 = d.astype(np.float16).reshape(n, 1).view(np.uint8)
    return np.concatenate([hmask, qs, scales_raw, d_u8], axis=1).astype(np.uint8, copy=False)


# ---------------------------------------------------------------------------
# IQ2_XXS: Bit-exact unpack / dequant / pack + GPU closed-form lattice re-assignment
# ---------------------------------------------------------------------------

def unpack_iq2_xxs(blocks: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Unpack (N, 66) uint8 -> (d[N], ls[N,8] in 0..15, gidx[N,8,4] in 0..255, sidx[N,8,4] in 0..127)."""
    assert blocks.ndim == 2 and blocks.shape[1] == 66, f"Bad IQ2_XXS shape: {blocks.shape}"
    n = blocks.shape[0]
    d = blocks[:, :2].copy().view(np.float16).astype(np.float32).reshape(n)
    qs = blocks[:, 2:66].copy().view(np.uint32).reshape(n, 8, 2)
    ls = (qs[:, :, 1] >> np.uint32(28)).astype(np.float32)  # (N, 8)
    gidx = qs[:, :, 0].copy().view(np.uint8).reshape(n, 8, 4)  # (N, 8, 4)
    shifts = np.array([0, 7, 14, 21], dtype=np.uint32).reshape(1, 1, 4)
    sidx = ((qs[:, :, 1:2] >> shifts) & np.uint32(0x7F)).astype(np.uint8)  # (N, 8, 4)
    return d, ls, gidx, sidx


def pack_iq2_xxs(d: np.ndarray, ls: np.ndarray, gidx: np.ndarray, sidx: np.ndarray) -> np.ndarray:
    """Pack (d[N], ls[N,8], gidx[N,8,4], sidx[N,8,4]) -> (N, 66) uint8 bit-exactly."""
    n = d.shape[0]
    d_u8 = d.astype(np.float16).reshape(n, 1).view(np.uint8)
    g_u32 = gidx.astype(np.uint8).reshape(n, 8, 4).copy().view(np.uint32).reshape(n, 8)
    s_u32 = sidx.astype(np.uint32) & np.uint32(0x7F)
    ls_u32 = np.clip(np.rint(ls), 0, 15).astype(np.uint32)
    aux_u32 = (
        s_u32[:, :, 0]
        | (s_u32[:, :, 1] << np.uint32(7))
        | (s_u32[:, :, 2] << np.uint32(14))
        | (s_u32[:, :, 3] << np.uint32(21))
        | (ls_u32 << np.uint32(28))
    )
    qs = np.stack([g_u32, aux_u32], axis=-1).reshape(n, 16).view(np.uint8)
    return np.concatenate([d_u8, qs], axis=1).astype(np.uint8, copy=False)


# ---------------------------------------------------------------------------
# IQ3_XXS: Bit-exact unpack / dequant / pack + GPU closed-form lattice re-assignment
# ---------------------------------------------------------------------------

def unpack_iq3_xxs(blocks: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Unpack (N, 98) uint8 -> (d[N], ls[N,8] in 0..15, gidx[N,8,8] in 0..255, sidx[N,8,4] in 0..127)."""
    assert blocks.ndim == 2 and blocks.shape[1] == 98, f"Bad IQ3_XXS shape: {blocks.shape}"
    n = blocks.shape[0]
    d = blocks[:, :2].copy().view(np.float16).astype(np.float32).reshape(n)
    gidx = blocks[:, 2:66].copy().reshape(n, 8, 8)  # 64 bytes -> 8 groups x 8 4-tuples
    scales_u32 = blocks[:, 66:98].copy().view(np.uint32).reshape(n, 8)
    ls = (scales_u32 >> np.uint32(28)).astype(np.float32)
    shifts = np.array([0, 7, 14, 21], dtype=np.uint32).reshape(1, 1, 4)
    sidx = ((scales_u32[:, :, None] >> shifts) & np.uint32(0x7F)).astype(np.uint8)  # (N, 8, 4)
    return d, ls, gidx, sidx


def pack_iq3_xxs(d: np.ndarray, ls: np.ndarray, gidx: np.ndarray, sidx: np.ndarray) -> np.ndarray:
    """Pack (d[N], ls[N,8], gidx[N,8,8], sidx[N,8,4]) -> (N, 98) uint8 bit-exactly."""
    n = d.shape[0]
    d_u8 = d.astype(np.float16).reshape(n, 1).view(np.uint8)
    g_u8 = gidx.astype(np.uint8).reshape(n, 64)
    s_u32 = sidx.astype(np.uint32) & np.uint32(0x7F)
    ls_u32 = np.clip(np.rint(ls), 0, 15).astype(np.uint32)
    scales_u32 = (
        s_u32[:, :, 0]
        | (s_u32[:, :, 1] << np.uint32(7))
        | (s_u32[:, :, 2] << np.uint32(14))
        | (s_u32[:, :, 3] << np.uint32(21))
        | (ls_u32 << np.uint32(28))
    )
    return np.concatenate([d_u8, g_u8, scales_u32.view(np.uint8)], axis=1).astype(np.uint8, copy=False)


# ---------------------------------------------------------------------------
# Closed-form GPU Lattice + Even-Parity Sign Re-assignment (PV-Tuning Projection)
# ---------------------------------------------------------------------------

@torch.no_grad()
def reassign_iq2_xxs_codes(
    target_w: torch.Tensor,
    d: torch.Tensor,
    ls: torch.Tensor,
    grid: torch.Tensor,
    mask_to_sidx: torch.Tensor,
    top_k: int = 16,
    chunk_rows: int = 65536,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Find near-globally-optimal (gidx, sidx) for IQ2_XXS minimizing ||target_w - db * grid[g] * sign[s]||_2^2.

    target_w: (N_blocks, 8, 4, 8) float32/bf16
    d: (N_blocks,) float32
    ls: (N_blocks, 8) float32 in 0..15
    grid: (256, 8) float32
    mask_to_sidx: (256,) int64 mapping even-parity 8-bit mask -> sidx in 0..127
    """
    n_blocks = target_w.shape[0]
    db = (d.view(n_blocks, 1, 1, 1) * (0.5 + ls.view(n_blocks, 8, 1, 1)) * 0.25)
    # Safe division (handle zero/negative db cleanly)
    db_abs = db.abs().clamp(min=1e-12)
    sign_db = torch.where(db >= 0, 1.0, -1.0)
    y = ((target_w.float() * sign_db) / db_abs).reshape(-1, 8)  # (M, 8)
    m_total = y.shape[0]

    g_norm2 = (grid * grid).sum(dim=1)  # (256,)
    bit_weights = (1 << torch.arange(8, device=y.device, dtype=torch.int64))  # (8,)

    out_gidx = torch.empty(m_total, device=y.device, dtype=torch.int64)
    out_sidx = torch.empty(m_total, device=y.device, dtype=torch.int64)

    for start in range(0, m_total, chunk_rows):
        end = min(start + chunk_rows, m_total)
        yc = y[start:end]  # (C, 8)
        abs_y = yc.abs()
        neg = yc < 0  # (C, 8) bool
        odd = (neg.sum(dim=1) & 1).bool()  # (C,)

        # Exact score if parity is even: 2 * (abs_y @ G.T) - ||G||^2
        scores = 2.0 * (abs_y @ grid.T) - g_norm2.unsqueeze(0)  # (C, 256)
        # Fast exact argmax for even-parity rows
        best_g = scores.argmax(dim=1)  # (C,)
        final_neg = neg.clone()

        # Exact top-K refinement for odd-parity rows (flip 1 coordinate j* = argmin_j |y_j| * g_j)
        if odd.any():
            odd_idx = torch.nonzero(odd, as_tuple=False).squeeze(1)
            abs_odd = abs_y[odd_idx]  # (O, 8)
            _, top_cand = scores[odd_idx].topk(k=min(top_k, 256), dim=1)  # (O, K)
            g_cand = grid[top_cand]  # (O, K, 8)
            dot_c = (abs_odd.unsqueeze(1) * g_cand)  # (O, K, 8)
            min_pen, min_j = dot_c.min(dim=2)  # (O, K)
            # Flipping sign of j* changes +|y_j|g_j to -|y_j|g_j => penalty of 2 * |y_j|g_j in dot, 4* in 2*dot
            adj_scores = 2.0 * (dot_c.sum(dim=2) - 2.0 * min_pen) - g_norm2[top_cand]  # (O, K)
            win_k = adj_scores.argmax(dim=1)  # (O,)
            best_g[odd_idx] = top_cand[torch.arange(odd_idx.shape[0], device=y.device), win_k]
            flip_j = min_j[torch.arange(odd_idx.shape[0], device=y.device), win_k]
            final_neg[odd_idx, flip_j] = ~final_neg[odd_idx, flip_j]

        mask_byte = (final_neg.to(torch.int64) * bit_weights.unsqueeze(0)).sum(dim=1)  # (C,)
        out_gidx[start:end] = best_g
        out_sidx[start:end] = mask_to_sidx[mask_byte]

    return out_gidx.view(n_blocks, 8, 4), out_sidx.view(n_blocks, 8, 4)


@torch.no_grad()
def reassign_iq3_xxs_codes(
    target_w: torch.Tensor,
    d: torch.Tensor,
    ls: torch.Tensor,
    grid: torch.Tensor,
    mask_to_sidx: torch.Tensor,
    top_k: int = 16,
    chunk_rows: int = 65536,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Find near-globally-optimal (gidx[N,8,8], sidx[N,8,4]) for IQ3_XXS (two 4-tuples share one 8-bit even-parity sign)."""
    n_blocks = target_w.shape[0]
    db = (d.view(n_blocks, 1, 1, 1) * (0.5 + ls.view(n_blocks, 8, 1, 1)) * 0.5)
    db_abs = db.abs().clamp(min=1e-12)
    sign_db = torch.where(db >= 0, 1.0, -1.0)
    # Reshape to pairs of 4-tuples sharing an 8-bit sign: (N_blocks * 8 * 4, 8)
    y = ((target_w.float() * sign_db) / db_abs).reshape(-1, 8)
    m_total = y.shape[0]

    g_norm2 = (grid * grid).sum(dim=1)  # (256,)
    bit_weights = (1 << torch.arange(8, device=y.device, dtype=torch.int64))

    out_g0 = torch.empty(m_total, device=y.device, dtype=torch.int64)
    out_g1 = torch.empty(m_total, device=y.device, dtype=torch.int64)
    out_sidx = torch.empty(m_total, device=y.device, dtype=torch.int64)

    for start in range(0, m_total, chunk_rows):
        end = min(start + chunk_rows, m_total)
        yc = y[start:end]
        abs_y = yc.abs()
        neg = yc < 0
        odd = (neg.sum(dim=1) & 1).bool()

        s0 = 2.0 * (abs_y[:, :4] @ grid.T) - g_norm2.unsqueeze(0)
        s1 = 2.0 * (abs_y[:, 4:] @ grid.T) - g_norm2.unsqueeze(0)
        g0 = s0.argmax(dim=1)
        g1 = s1.argmax(dim=1)
        final_neg = neg.clone()

        if odd.any():
            odd_idx = torch.nonzero(odd, as_tuple=False).squeeze(1)
            # Pick best of flipping 1 coord in first half vs flipping 1 coord in second half
            abs_o = abs_y[odd_idx]
            g_comb = torch.cat([grid[g0[odd_idx]], grid[g1[odd_idx]]], dim=1)  # (O, 8)
            pen = abs_o * g_comb  # (O, 8)
            flip_j = pen.argmin(dim=1)
            final_neg[odd_idx, flip_j] = ~final_neg[odd_idx, flip_j]
            # Re-optimize whichever half got its sign flipped (optional exact 4D search with signed y)
            # Keep closed-form optimal grid for flipped half:
            y_signed_even = yc[odd_idx] * torch.where(final_neg[odd_idx], -1.0, 1.0)  # signed dot with g >= 0
            g0[odd_idx] = (2.0 * (y_signed_even[:, :4] @ grid.T) - g_norm2.unsqueeze(0)).argmax(dim=1)
            g1[odd_idx] = (2.0 * (y_signed_even[:, 4:] @ grid.T) - g_norm2.unsqueeze(0)).argmax(dim=1)

        mask_byte = (final_neg.to(torch.int64) * bit_weights.unsqueeze(0)).sum(dim=1)
        out_g0[start:end] = g0
        out_g1[start:end] = g1
        out_sidx[start:end] = mask_to_sidx[mask_byte]

    g_pair = torch.stack([out_g0, out_g1], dim=-1).view(n_blocks, 8, 8)
    return g_pair, out_sidx.view(n_blocks, 8, 4)


# ---------------------------------------------------------------------------
# Differentiable PyTorch Linear Modules Wrapping Exact GGUF Quantized Tensors
# ---------------------------------------------------------------------------

class Q2KLinear(nn.Module):
    """Differentiable stock llama.cpp Q2_K linear layer (joint super-scales + sub-scales + 2-bit STE codes)."""

    def __init__(self, raw_blocks: np.ndarray, out_features: int, in_features: int, train_codes: bool = True, bias: torch.Tensor | None = None) -> None:
        super().__init__()
        self.out_features = out_features
        self.in_features = in_features
        self.train_codes = train_codes
        self.qtype_name = "Q2_K"

        d, dmin, sc, m, q = unpack_q2_k(raw_blocks)
        self.register_buffer("d_base", torch.from_numpy(d.copy()))
        self.register_buffer("dmin_base", torch.from_numpy(dmin.copy()))
        self.d_mult = nn.Parameter(torch.ones_like(self.d_base))
        self.dmin_mult = nn.Parameter(torch.ones_like(self.dmin_base))
        self.sc = nn.Parameter(torch.from_numpy(sc.copy()))
        self.m = nn.Parameter(torch.from_numpy(m.copy()))
        if train_codes:
            self.q = nn.Parameter(torch.from_numpy(q.copy()).to(torch.float32))
        else:
            self.register_buffer("q", torch.from_numpy(q.copy()).to(torch.bfloat16))
        if bias is not None:
            self.register_buffer("bias", bias.detach().clone())
        else:
            self.bias = None

    @property
    def d(self) -> torch.Tensor:
        return self.d_base * self.d_mult

    @property
    def dmin(self) -> torch.Tensor:
        return self.dmin_base * self.dmin_mult

    @torch.no_grad()
    def clamp_ste_params_(self) -> None:
        self.d_mult.clamp_(0.25, 4.0)
        self.dmin_mult.clamp_(0.25, 4.0)
        self.sc.clamp_(-0.49, 15.49)
        self.m.clamp_(-0.49, 15.49)
        if self.train_codes and isinstance(self.q, nn.Parameter):
            self.q.clamp_(-0.49, 3.49)

    def dequantize(self) -> torch.Tensor:
        d = _ste_fp16(self.d_base * self.d_mult).view(-1, 1, 1)
        dmin = _ste_fp16(self.dmin_base * self.dmin_mult).view(-1, 1, 1)
        sc = _ste_round_clamp(self.sc, 0.0, 15.0).unsqueeze(-1)
        m = _ste_round_clamp(self.m, 0.0, 15.0).unsqueeze(-1)
        if self.train_codes:
            q = _ste_round_clamp(self.q.float(), 0.0, 3.0)
        else:
            q = self.q.float()
        w = (d * sc) * q - (dmin * m)
        return w.reshape(self.out_features, self.in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.dequantize().to(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)

    @torch.no_grad()
    def export_raw_blocks(self) -> np.ndarray:
        return pack_q2_k(
            self.d.detach().float().cpu().numpy(),
            self.dmin.detach().float().cpu().numpy(),
            self.sc.detach().float().cpu().numpy(),
            self.m.detach().float().cpu().numpy(),
            self.q.detach().float().cpu().numpy(),
        )


class Q3KLinear(nn.Module):
    """Differentiable stock llama.cpp Q3_K linear layer (joint super-scale + 6-bit sub-scales + 3-bit STE codes)."""

    def __init__(self, raw_blocks: np.ndarray, out_features: int, in_features: int, train_codes: bool = True, bias: torch.Tensor | None = None) -> None:
        super().__init__()
        self.out_features = out_features
        self.in_features = in_features
        self.train_codes = train_codes
        self.qtype_name = "Q3_K"

        d, sc, q = unpack_q3_k(raw_blocks)
        self.register_buffer("d_base", torch.from_numpy(d.copy()))
        self.d_mult = nn.Parameter(torch.ones_like(self.d_base))
        self.sc = nn.Parameter(torch.from_numpy(sc.copy()))
        if train_codes:
            self.q = nn.Parameter(torch.from_numpy(q.copy()).to(torch.float32))
        else:
            self.register_buffer("q", torch.from_numpy(q.copy()).to(torch.bfloat16))
        if bias is not None:
            self.register_buffer("bias", bias.detach().clone())
        else:
            self.bias = None

    @property
    def d(self) -> torch.Tensor:
        return self.d_base * self.d_mult

    @torch.no_grad()
    def clamp_ste_params_(self) -> None:
        self.d_mult.clamp_(0.25, 4.0)
        self.sc.clamp_(-32.49, 31.49)
        if self.train_codes and isinstance(self.q, nn.Parameter):
            self.q.clamp_(-4.49, 3.49)

    def dequantize(self) -> torch.Tensor:
        d = _ste_fp16(self.d_base * self.d_mult).view(-1, 1, 1)
        sc = _ste_round_clamp(self.sc, -32.0, 31.0).unsqueeze(-1)
        q = _ste_round_clamp(self.q.float(), -4.0, 3.0) if self.train_codes else self.q.float()
        return ((d * sc) * q).reshape(self.out_features, self.in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.dequantize().to(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)

    @torch.no_grad()
    def export_raw_blocks(self) -> np.ndarray:
        return pack_q3_k(
            self.d.detach().float().cpu().numpy(),
            self.sc.detach().float().cpu().numpy(),
            self.q.detach().float().cpu().numpy(),
        )


class IQ2XXSLinear(nn.Module):
    """Differentiable stock llama.cpp IQ2_XXS linear layer (scales + optional PV-Tuning lattice code projection)."""

    def __init__(self, raw_blocks: np.ndarray, out_features: int, in_features: int, train_codes: bool = True, bias: torch.Tensor | None = None) -> None:
        super().__init__()
        self.out_features = out_features
        self.in_features = in_features
        self.train_codes = train_codes
        self.qtype_name = "IQ2_XXS"

        d, ls, gidx, sidx = unpack_iq2_xxs(raw_blocks)
        grid, ksigns_f32, mask_to_sidx = _get_iq2_tables()
        self.register_buffer("d_base", torch.from_numpy(d.copy()))
        self.d_mult = nn.Parameter(torch.ones_like(self.d_base))
        self.ls = nn.Parameter(torch.from_numpy(ls.copy()))
        self.register_buffer("gidx", torch.from_numpy(gidx.copy()).to(torch.int64))
        self.register_buffer("sidx", torch.from_numpy(sidx.copy()).to(torch.int64))
        self.register_buffer("grid", torch.from_numpy(grid.copy()))
        self.register_buffer("ksigns", torch.from_numpy(ksigns_f32.copy()))
        self.register_buffer("mask_to_sidx", torch.from_numpy(mask_to_sidx.copy()).to(torch.int64))
        if train_codes:
            with torch.no_grad():
                w0 = self._dequant_quantized().to(torch.float32)
            self.w_lat = nn.Parameter(w0)
        else:
            self.w_lat = None
        if bias is not None:
            self.register_buffer("bias", bias.detach().clone())
        else:
            self.bias = None

    @property
    def d(self) -> torch.Tensor:
        return self.d_base * self.d_mult

    @torch.no_grad()
    def clamp_ste_params_(self) -> None:
        self.d_mult.clamp_(0.25, 4.0)
        self.ls.clamp_(-0.49, 15.49)

    def _dequant_quantized(self) -> torch.Tensor:
        d = _ste_fp16(self.d_base * self.d_mult).view(-1, 1, 1, 1)
        ls = _ste_round_clamp(self.ls, 0.0, 15.0).view(-1, 8, 1, 1)
        db = d * (0.5 + ls) * 0.25
        g = self.grid[self.gidx]      # (N, 8, 4, 8)
        s = self.ksigns[self.sidx]    # (N, 8, 4, 8)
        return (db * g * s).reshape(self.out_features, self.in_features)

    def dequantize(self) -> torch.Tensor:
        w_q = self._dequant_quantized()
        if self.train_codes and self.w_lat is not None:
            # Straight-through residual into latent weight so PV-Tuning updates w_lat cleanly while forward uses exact quantized weights!
            w_l = self.w_lat.float()
            return w_q + (w_l - w_l.detach())
        return w_q

    @torch.no_grad()
    def project_codes_(self, hysteresis: float = 0.92) -> int:
        """Project continuous w_lat onto exact nearest valid IQ2_XXS (grid, even-parity sign) codes with hysteresis."""
        if not self.train_codes or self.w_lat is None:
            return 0
        old_g = self.gidx.clone()
        old_s = self.sidx.clone()
        d_q = (self.d_base * self.d_mult).detach().to(torch.float16).float()
        ls_q = self.ls.detach().clamp(0.0, 15.0).round()
        target = self.w_lat.detach().reshape(-1, 8, 4, 8).float()
        new_g, new_s = reassign_iq2_xxs_codes(target, d_q, ls_q, self.grid, self.mask_to_sidx)
        # Hysteresis guard: only flip an 8-tuple if the new lattice point strictly cuts squared error by (1 - hysteresis)
        db = (d_q.view(-1, 1, 1, 1) * (0.5 + ls_q.view(-1, 8, 1, 1)) * 0.25)
        old_recon = db * self.grid[old_g] * self.ksigns[old_s]
        new_recon = db * self.grid[new_g] * self.ksigns[new_s]
        old_err = (target - old_recon).square().sum(dim=-1)
        new_err = (target - new_recon).square().sum(dim=-1)
        accept = ((new_g != old_g) | (new_s != old_s)) & (new_err < hysteresis * old_err)
        final_g = torch.where(accept, new_g, old_g)
        final_s = torch.where(accept, new_s, old_s)
        changed = int(accept.sum().item())
        self.gidx.copy_(final_g)
        self.sidx.copy_(final_s)
        # Re-anchor ONLY flipped tuples smoothly while gently regularizing unflipped w_lat
        w_new = self._dequant_quantized().to(self.w_lat.dtype)
        self.w_lat.mul_(0.85).add_(w_new, alpha=0.15)
        return changed

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.dequantize().to(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)

    @torch.no_grad()
    def export_raw_blocks(self) -> np.ndarray:
        if self.train_codes and self.w_lat is not None:
            self.project_codes_()
        return pack_iq2_xxs(
            self.d.detach().float().cpu().numpy(),
            self.ls.detach().float().cpu().numpy(),
            self.gidx.detach().cpu().numpy(),
            self.sidx.detach().cpu().numpy(),
        )


class IQ3XXSLinear(nn.Module):
    """Differentiable stock llama.cpp IQ3_XXS linear layer (scales + optional PV-Tuning lattice code projection)."""

    def __init__(self, raw_blocks: np.ndarray, out_features: int, in_features: int, train_codes: bool = True, bias: torch.Tensor | None = None) -> None:
        super().__init__()
        self.out_features = out_features
        self.in_features = in_features
        self.train_codes = train_codes
        self.qtype_name = "IQ3_XXS"

        d, ls, gidx, sidx = unpack_iq3_xxs(raw_blocks)
        grid, ksigns_f32, mask_to_sidx = _get_iq3_tables()
        self.register_buffer("d_base", torch.from_numpy(d.copy()))
        self.d_mult = nn.Parameter(torch.ones_like(self.d_base))
        self.ls = nn.Parameter(torch.from_numpy(ls.copy()))
        self.register_buffer("gidx", torch.from_numpy(gidx.copy()).to(torch.int64))
        self.register_buffer("sidx", torch.from_numpy(sidx.copy()).to(torch.int64))
        self.register_buffer("grid", torch.from_numpy(grid.copy()))
        self.register_buffer("ksigns", torch.from_numpy(ksigns_f32.copy()))
        self.register_buffer("mask_to_sidx", torch.from_numpy(mask_to_sidx.copy()).to(torch.int64))
        if train_codes:
            with torch.no_grad():
                w0 = self._dequant_quantized().to(torch.float32)
            self.w_lat = nn.Parameter(w0)
        else:
            self.w_lat = None
        if bias is not None:
            self.register_buffer("bias", bias.detach().clone())
        else:
            self.bias = None

    @property
    def d(self) -> torch.Tensor:
        return self.d_base * self.d_mult

    @torch.no_grad()
    def clamp_ste_params_(self) -> None:
        self.d_mult.clamp_(0.25, 4.0)
        self.ls.clamp_(-0.49, 15.49)

    def _dequant_quantized(self) -> torch.Tensor:
        d = _ste_fp16(self.d_base * self.d_mult).view(-1, 1, 1, 1)
        ls = _ste_round_clamp(self.ls, 0.0, 15.0).view(-1, 8, 1, 1)
        db = d * (0.5 + ls) * 0.5
        g = self.grid[self.gidx].reshape(-1, 8, 4, 8)  # 8 x 4-tuples = 4 x 8
        s = self.ksigns[self.sidx]                     # (N, 8, 4, 8)
        return (db * g * s).reshape(self.out_features, self.in_features)

    def dequantize(self) -> torch.Tensor:
        w_q = self._dequant_quantized()
        if self.train_codes and self.w_lat is not None:
            w_l = self.w_lat.float()
            return w_q + (w_l - w_l.detach())
        return w_q

    @torch.no_grad()
    def project_codes_(self) -> int:
        if not self.train_codes or self.w_lat is None:
            return 0
        old_g = self.gidx.clone()
        old_s = self.sidx.clone()
        d_q = (self.d_base * self.d_mult).detach().to(torch.float16).float()
        ls_q = self.ls.detach().clamp(0.0, 15.0).round()
        target = self.w_lat.detach().reshape(-1, 8, 4, 8)
        new_g, new_s = reassign_iq3_xxs_codes(target, d_q, ls_q, self.grid, self.mask_to_sidx)
        changed = int(((new_g != old_g).any(dim=-1) if new_g.ndim > 3 else (new_g != old_g)).sum().item()) + int((new_s != old_s).sum().item())
        self.gidx.copy_(new_g)
        self.sidx.copy_(new_s)
        w_new = self._dequant_quantized().to(self.w_lat.dtype)
        self.w_lat.mul_(0.8).add_(w_new, alpha=0.2)
        return changed

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.dequantize().to(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)

    @torch.no_grad()
    def export_raw_blocks(self) -> np.ndarray:
        if self.train_codes and self.w_lat is not None:
            self.project_codes_()
        return pack_iq3_xxs(
            self.d.detach().float().cpu().numpy(),
            self.ls.detach().float().cpu().numpy(),
            self.gidx.detach().cpu().numpy(),
            self.sidx.detach().cpu().numpy(),
        )


# ---------------------------------------------------------------------------
# Bit-Exact In-Place GGUF Binary Patcher
# ---------------------------------------------------------------------------

def patch_gguf_tensors(
    src_gguf: Path,
    dst_gguf: Path,
    tensor_raw_bytes: Mapping[str, bytes],
) -> Dict[str, int]:
    """Copy src_gguf -> dst_gguf and patch specified tensors in-place at their exact byte offsets.

    Preserves 100% of GGUF metadata, tokenizer, chat template, alignment, and untouched tensors bit-for-bit.
    """
    src_gguf = Path(src_gguf)
    dst_gguf = Path(dst_gguf)
    dst_gguf.parent.mkdir(parents=True, exist_ok=True)
    reader = gguf.GGUFReader(str(src_gguf))
    tensor_map = {t.name: t for t in reader.tensors}

    # Validate every tensor name and exact byte length before touching disk
    for name, raw in tensor_raw_bytes.items():
        if name not in tensor_map:
            raise KeyError(f"Tensor {name!r} not found in {src_gguf}")
        t = tensor_map[name]
        if len(raw) != int(t.n_bytes):
            raise ValueError(f"Byte-length mismatch for {name}: got {len(raw)}, expected {int(t.n_bytes)}")

    if src_gguf.resolve() != dst_gguf.resolve():
        shutil.copy2(src_gguf, dst_gguf)

    patched_bytes = 0
    with open(dst_gguf, "r+b") as f:
        for name, raw in tensor_raw_bytes.items():
            t = tensor_map[name]
            f.seek(int(t.data_offset))
            f.write(raw)
            patched_bytes += len(raw)

    return {"patched_tensors": len(tensor_raw_bytes), "patched_bytes": patched_bytes}
