"""Fused Triton W3A16 Single-LUT (K=1, 16-Byte LUT) GEMV Kernel & Benchmark for SHq-OPKL.

Packs 3-bit discrete LUT indices into 3 coalesced int32 bit-planes along in_features
(exact 3.000 bpw for codes + 0.125 bpw for g=128 FP16 scales = 3.125 bpw).
Uses a pure 1D (BLOCK_N,) register-only loop with zero 2D tiles, zero warp reductions,
zero __syncthreads barriers, deterministic non-atomic SPLIT_K parallelism, and 7-op
register binary select decoding of the 16-byte LUT.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from shq_opkl.transforms import block_hadamard_transform

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


def pack_3bit_planes(codes_u8: torch.Tensor) -> torch.Tensor:
    """Pack uint8 3-bit codes of shape (O, I) into coalesced int32 bit-planes of shape (3, I // 32, O)."""
    if codes_u8.ndim != 2:
        raise ValueError(f"Expected 2D codes (O, I), got {tuple(codes_u8.shape)}")
    out_f, in_f = codes_u8.shape
    if in_f % 32 != 0:
        raise ValueError(f"in_features={in_f} must be divisible by 32 for 3-bit-plane packing")
    c = codes_u8.to(torch.int64).reshape(out_f, in_f // 32, 32)
    shifts = torch.arange(32, dtype=torch.int64, device=c.device).view(1, 1, 32)
    p0 = (((c & 1) << shifts).sum(dim=-1) & 0xFFFFFFFF).to(torch.int32)
    p1 = ((((c >> 1) & 1) << shifts).sum(dim=-1) & 0xFFFFFFFF).to(torch.int32)
    p2 = ((((c >> 2) & 1) << shifts).sum(dim=-1) & 0xFFFFFFFF).to(torch.int32)
    return torch.stack([p0, p1, p2], dim=0).permute(0, 2, 1).contiguous()


def unpack_3bit_planes(planes: torch.Tensor) -> torch.Tensor:
    """Inverse of pack_3bit_planes: (3, I // 32, O) int32 -> (O, I) uint8."""
    if planes.ndim != 3 or planes.shape[0] != 3:
        raise ValueError(f"Expected planes shape (3, I//32, O), got {tuple(planes.shape)}")
    _, n_words, out_f = planes.shape
    shifts = torch.arange(32, dtype=torch.int32, device=planes.device).view(1, 1, 32)
    p = planes.permute(0, 2, 1).contiguous()
    b0 = ((p[0].unsqueeze(-1) >> shifts) & 1).to(torch.uint8)
    b1 = ((p[1].unsqueeze(-1) >> shifts) & 1).to(torch.uint8)
    b2 = ((p[2].unsqueeze(-1) >> shifts) & 1).to(torch.uint8)
    return (b0 | (b1 << 1) | (b2 << 2)).reshape(out_f, n_words * 32)


def dequantize_3bit_planes_ref(
    planes: torch.Tensor,
    scales_t: torch.Tensor,
    lut_fp16: torch.Tensor,
    group_size: int = 128,
) -> torch.Tensor:
    """Exact PyTorch reference dequantization returning FP16 weight of shape (O, I)."""
    codes = unpack_3bit_planes(planes).long()
    out_f, in_f = codes.shape
    n_groups = in_f // group_size
    scales = scales_t.T.contiguous().float()
    lut = lut_fp16.float()
    w = (scales.unsqueeze(-1) * lut[codes.reshape(out_f, n_groups, group_size)]).reshape(out_f, in_f)
    return w.to(torch.float16)


if HAS_TRITON:

    @triton.jit
    def _w3a16_lut_gemv_1d_kernel(
        x_ptr,          # (I,) fp16
        planes_ptr,     # (3, I//32, O) int32
        scales_ptr,     # (I//G, O) fp16
        lut_ptr,        # (8,) fp16
        bias_ptr,       # (O,) fp16 (unused if HAS_BIAS=False)
        out_ptr,        # (SPLIT_K, O) fp16 when SPLIT_K > 1, or (O,) fp16 when SPLIT_K == 1
        O: tl.constexpr,
        N_WORDS: tl.constexpr,
        WORDS_PER_GRP: tl.constexpr,
        N_GROUPS: tl.constexpr,
        BLOCK_N: tl.constexpr,
        SPLIT_K: tl.constexpr,
        HAS_BIAS: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < O

        # Load the entire 16-byte LUT ONCE into 8 scalar FP32 registers (0 global LUT reads!)
        l0 = tl.load(lut_ptr + 0).to(tl.float32)
        l1 = tl.load(lut_ptr + 1).to(tl.float32)
        l2 = tl.load(lut_ptr + 2).to(tl.float32)
        l3 = tl.load(lut_ptr + 3).to(tl.float32)
        l4 = tl.load(lut_ptr + 4).to(tl.float32)
        l5 = tl.load(lut_ptr + 5).to(tl.float32)
        l6 = tl.load(lut_ptr + 6).to(tl.float32)
        l7 = tl.load(lut_ptr + 7).to(tl.float32)

        grps_per_split = tl.cdiv(N_GROUPS, SPLIT_K)
        g_start = pid_k * grps_per_split
        g_end = tl.minimum(g_start + grps_per_split, N_GROUPS)

        plane_stride = N_WORDS * O
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

        for grp in range(g_start, g_end):
            scale = tl.load(scales_ptr + grp * O + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            grp_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
            base_w = grp * WORDS_PER_GRP

            for wi in range(0, WORDS_PER_GRP):
                w_idx = base_w + wi
                k_base = w_idx * 32
                w_off = w_idx * O + offs_n

                # Coalesced 128-byte-aligned loads across BLOCK_N output rows
                p0 = tl.load(planes_ptr + w_off, mask=mask_n, other=0)
                p1 = tl.load(planes_ptr + plane_stride + w_off, mask=mask_n, other=0)
                p2 = tl.load(planes_ptr + 2 * plane_stride + w_off, mask=mask_n, other=0)

                # Pure 1D register-only decode (ZERO 2D tiles, ZERO warp shuffles, ZERO barriers!)
                for bit in range(0, 32):
                    x_val = tl.load(x_ptr + k_base + bit).to(tl.float32)
                    b0 = ((p0 >> bit) & 1) != 0
                    b1 = ((p1 >> bit) & 1) != 0
                    b2 = ((p2 >> bit) & 1) != 0

                    v01 = tl.where(b0, l1, l0)
                    v23 = tl.where(b0, l3, l2)
                    v45 = tl.where(b0, l5, l4)
                    v67 = tl.where(b0, l7, l6)
                    v03 = tl.where(b1, v23, v01)
                    v47 = tl.where(b1, v67, v45)
                    lut_val = tl.where(b2, v47, v03)
                    grp_acc += lut_val * x_val

            acc += scale * grp_acc

        if SPLIT_K == 1:
            if HAS_BIAS:
                acc += tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            tl.store(out_ptr + offs_n, acc.to(tl.float16), mask=mask_n)
        else:
            tl.store(out_ptr + pid_k * O + offs_n, acc, mask=mask_n)

    @triton.jit
    def _reduce_splitk_fp16_kernel(
        part_ptr,    # (SPLIT_K, O) fp32
        bias_ptr,    # (O,) fp16
        out_ptr,     # (O,) fp16
        O: tl.constexpr,
        SPLIT_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HAS_BIAS: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < O
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for k in range(0, SPLIT_K):
            acc += tl.load(part_ptr + k * O + offs_n, mask=mask_n, other=0.0)
        if HAS_BIAS:
            acc += tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        tl.store(out_ptr + offs_n, acc.to(tl.float16), mask=mask_n)


def _choose_launch_cfg(out_f: int, in_f: int, group_size: int) -> Tuple[int, int, int]:
    """Select (BLOCK_N, SPLIT_K, num_warps) to saturate 132-142 SMs with coalesced 128B+ loads."""
    n_groups = in_f // group_size
    block_n = 128 if out_f >= 4096 else 64
    num_warps = 4
    n_blocks_o = (out_f + block_n - 1) // block_n
    # Target >= 256 CTAs across SMs without over-splitting tiny K
    if n_blocks_o >= 192 or n_groups < 8:
        split_k = 1
    elif n_blocks_o >= 64:
        split_k = 4 if n_groups >= 16 else 2
    else:
        split_k = 8 if n_groups >= 32 else 4
    return block_n, split_k, num_warps


def triton_w3a16_lut_gemv(
    x: torch.Tensor,
    planes: torch.Tensor,
    scales_t: torch.Tensor,
    lut_fp16: torch.Tensor,
    group_size: int = 128,
    bias: Optional[torch.Tensor] = None,
    splitk_buf: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute y = x @ W_q^T where W_q is packed as 3-bit-planes + FP16 scales + 16-byte LUT."""
    orig_shape = x.shape
    in_f = orig_shape[-1]
    out_f = planes.shape[2]
    x_2d = x.reshape(-1, in_f)
    m = x_2d.shape[0]

    if HAS_TRITON and x.is_cuda and m <= 4:
        x_f16 = x_2d if x_2d.dtype == torch.float16 else x_2d.to(torch.float16)
        x_f16 = x_f16.contiguous()
        out = torch.empty((m, out_f), dtype=torch.float16, device=x.device)
        block_n, split_k, num_warps = _choose_launch_cfg(out_f, in_f, group_size)
        has_bias = bias is not None
        bias_arg = bias if bias is not None else out
        grid = ((out_f + block_n - 1) // block_n, split_k)
        part = splitk_buf
        if split_k > 1 and (part is None or part.shape != (split_k, out_f) or part.device != x.device):
            part = torch.empty((split_k, out_f), dtype=torch.float32, device=x.device)

        for row in range(m):
            dst = out[row] if split_k == 1 else part
            _w3a16_lut_gemv_1d_kernel[grid](
                x_f16[row],
                planes,
                scales_t,
                lut_fp16,
                bias_arg,
                dst,
                O=out_f,
                N_WORDS=in_f // 32,
                WORDS_PER_GRP=group_size // 32,
                N_GROUPS=in_f // group_size,
                BLOCK_N=block_n,
                SPLIT_K=split_k,
                HAS_BIAS=has_bias,
                num_warps=num_warps,
                num_stages=2,
            )
            if split_k > 1:
                _reduce_splitk_fp16_kernel[((out_f + 255) // 256,)](
                    part,
                    bias_arg,
                    out[row],
                    O=out_f,
                    SPLIT_K=split_k,
                    BLOCK_N=256,
                    HAS_BIAS=has_bias,
                    num_warps=4,
                )
        res = out if x.dtype == torch.float16 else out.to(x.dtype)
        return res.reshape(*orig_shape[:-1], out_f)

    # Exact reference fallback (CPU tests or compute-bound prefill M > 4)
    w_f16 = dequantize_3bit_planes_ref(planes, scales_t, lut_fp16, group_size=group_size).to(dtype=x.dtype)
    b_cast = bias.to(dtype=x.dtype) if bias is not None else None
    y = F.linear(x_2d, w_f16, b_cast)
    return y.reshape(*orig_shape[:-1], out_f)


class SHqOPKLTritonLinear(nn.Module):
    """Packed 3.125-bit SHq-OPKL Linear layer with fused Triton W3A16 LUT kernel & optional online H128."""

    def __init__(
        self,
        planes: torch.Tensor,
        scales_t: torch.Tensor,
        lut_fp16: torch.Tensor,
        group_size: int = 128,
        hadamard_block_size: int = 128,
        bias: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.in_features = int(planes.shape[1]) * 32
        self.out_features = int(planes.shape[2])
        self.group_size = int(group_size)
        self.hadamard_block_size = int(hadamard_block_size)
        self.register_buffer("planes", planes.contiguous())
        self.register_buffer("scales_t", scales_t.to(torch.float16).contiguous())
        self.register_buffer("lut_fp16", lut_fp16.to(torch.float16).contiguous())
        if bias is not None:
            self.register_buffer("bias", bias.detach().to(torch.float16).contiguous())
        else:
            self.bias = None
        _, split_k, _ = _choose_launch_cfg(self.out_features, self.in_features, self.group_size)
        if split_k > 1:
            self.register_buffer("_splitk_buf", torch.empty((split_k, self.out_features), dtype=torch.float32), persistent=False)
        else:
            self._splitk_buf = None

    @classmethod
    def from_unpacked(
        cls,
        codes_u8: torch.Tensor,
        scales_fp16: torch.Tensor,
        lut_fp16: torch.Tensor,
        group_size: int = 128,
        hadamard_block_size: int = 128,
        bias: Optional[torch.Tensor] = None,
    ) -> "SHqOPKLTritonLinear":
        planes = pack_3bit_planes(codes_u8)
        scales_t = scales_fp16.to(torch.float16).T.contiguous()
        return cls(
            planes=planes,
            scales_t=scales_t,
            lut_fp16=lut_fp16.reshape(8).to(torch.float16),
            group_size=group_size,
            hadamard_block_size=hadamard_block_size,
            bias=bias,
        )

    def packed_nbytes(self) -> int:
        n = self.planes.numel() * self.planes.element_size()
        n += self.scales_t.numel() * self.scales_t.element_size()
        n += self.lut_fp16.numel() * self.lut_fp16.element_size()
        if self.bias is not None:
            n += self.bias.numel() * self.bias.element_size()
        return int(n)

    def forward(self, x: torch.Tensor, pre_rotated: bool = False) -> torch.Tensor:
        x_in = x if (pre_rotated or self.hadamard_block_size <= 1) else block_hadamard_transform(x, self.hadamard_block_size)
        return triton_w3a16_lut_gemv(
            x_in,
            self.planes,
            self.scales_t,
            self.lut_fp16,
            group_size=self.group_size,
            bias=self.bias,
            splitk_buf=self._splitk_buf,
        )


def _cuda_time_ms(fn, warmup: int = 25, iters: int = 120) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return float(start.elapsed_time(end)) / float(iters)


def _cuda_graph_time_ms(fn, warmup: int = 5, iters: int = 60) -> float:
    """Capture and replay fn in a CUDA Graph (exact production M=1 decode launch regime)."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _ = fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        g.replay()
    end.record()
    torch.cuda.synchronize()
    return float(start.elapsed_time(end)) / float(iters)


def benchmark_triton_w3a16(device: torch.device) -> Dict[str, Any]:
    """Run parity, single-layer GEMV speedup, and full-model VRAM/tok/s decode benchmarks on CUDA."""
    if device.type != "cuda" or not HAS_TRITON:
        raise RuntimeError(f"CUDA + Triton required for GPU benchmark (device={device}, HAS_TRITON={HAS_TRITON})")

    torch.manual_seed(42)
    gpu_name = torch.cuda.get_device_name(device)
    shapes = [
        ("Qwen3-1.7B_Q_O", 2048, 2048),
        ("Qwen3-1.7B_MLP_Up", 6144, 2048),
        ("Qwen3-1.7B_MLP_Down", 2048, 6144),
        ("Qwen3-8B_Q_O", 4096, 4096),
        ("Qwen3-8B_MLP_Up", 12288, 4096),
        ("Qwen3-8B_MLP_Down", 4096, 12288),
    ]

    layer_results: List[Dict[str, Any]] = []
    for label, out_f, in_f in shapes:
        codes = torch.randint(0, 8, (out_f, in_f), dtype=torch.uint8, device=device)
        scales = (torch.randn((out_f, in_f // 128), device=device) * 0.04).to(torch.float16)
        lut = torch.tensor([-1.0, -0.58, -0.26, -0.06, 0.06, 0.26, 0.58, 1.0], dtype=torch.float16, device=device)

        q_lin = SHqOPKLTritonLinear.from_unpacked(codes, scales, lut, group_size=128, hadamard_block_size=128).to(device)
        w_ref = dequantize_3bit_planes_ref(q_lin.planes, q_lin.scales_t, q_lin.lut_fp16, group_size=128).to(device)
        x = torch.randn((1, in_f), dtype=torch.float16, device=device)

        with torch.no_grad():
            y_triton = q_lin(x, pre_rotated=True)
            y_ref = F.linear(x, w_ref)
            diff = (y_triton.float() - y_ref.float()).abs()
            max_abs = float(diff.max().item())
            rel_l2 = float(diff.norm().item() / (y_ref.float().norm().item() + 1e-12))

            x_rot = block_hadamard_transform(x, 128)
            y_triton_h = q_lin(x, pre_rotated=False)
            y_ref_h = F.linear(x_rot, w_ref)
            max_abs_h = float((y_triton_h.float() - y_ref_h.float()).abs().max().item())

        ms_fp16 = _cuda_time_ms(lambda: F.linear(x, w_ref), warmup=30, iters=150)
        ms_w3a16 = _cuda_time_ms(lambda: q_lin(x, pre_rotated=True), warmup=30, iters=150)
        ms_w3a16_h = _cuda_time_ms(lambda: q_lin(x, pre_rotated=False), warmup=30, iters=150)

        cg_fp16 = _cuda_graph_time_ms(lambda: F.linear(x, w_ref), warmup=10, iters=200)
        cg_w3a16 = _cuda_graph_time_ms(lambda: q_lin(x, pre_rotated=True), warmup=10, iters=200)
        cg_w3a16_h = _cuda_graph_time_ms(lambda: q_lin(x, pre_rotated=False), warmup=10, iters=200)

        fp16_bytes = out_f * in_f * 2
        w3_bytes = q_lin.packed_nbytes()
        eff_bw_fp16 = (fp16_bytes / 1e9) / (cg_fp16 / 1e3)
        eff_bw_w3 = (w3_bytes / 1e9) / (cg_w3a16 / 1e3)

        rec = {
            "label": label,
            "out_features": out_f,
            "in_features": in_f,
            "max_abs_diff": round(max_abs, 6),
            "rel_l2_diff": round(rel_l2, 6),
            "max_abs_diff_with_h128": round(max_abs_h, 6),
            "fp16_eager_ms": round(ms_fp16, 4),
            "triton_w3a16_eager_ms": round(ms_w3a16, 4),
            "triton_w3a16_h128_eager_ms": round(ms_w3a16_h, 4),
            "fp16_cg_ms": round(cg_fp16, 4),
            "triton_w3a16_cg_ms": round(cg_w3a16, 4),
            "triton_w3a16_h128_cg_ms": round(cg_w3a16_h, 4),
            "speedup_raw_gemv_cg": round(cg_fp16 / max(cg_w3a16, 1e-9), 2),
            "speedup_with_h128_cg": round(cg_fp16 / max(cg_w3a16_h, 1e-9), 2),
            "speedup_raw_gemv_eager": round(ms_fp16 / max(ms_w3a16, 1e-9), 2),
            "fp16_mb": round(fp16_bytes / (1024**2), 2),
            "w3a16_mb": round(w3_bytes / (1024**2), 2),
            "compression_ratio": round(fp16_bytes / max(1, w3_bytes), 2),
            "eff_hbm_gbps_fp16": round(eff_bw_fp16, 1),
            "eff_hbm_gbps_w3a16": round(eff_bw_w3, 1),
        }
        layer_results.append(rec)
        print(
            f"[triton] {label}: CG FP16={cg_fp16:.4f}ms | W3A16={cg_w3a16:.4f}ms ({rec['speedup_raw_gemv_cg']}x) | "
            f"+H128={cg_w3a16_h:.4f}ms ({rec['speedup_with_h128_cg']}x) | BW={eff_bw_w3:.0f} GB/s | max_diff={max_abs:.5f}",
            flush=True,
        )
        del q_lin, w_ref, codes, scales
        torch.cuda.empty_cache()

    model_specs = [
        ("Qwen3-1.7B", 28, 2048, 2048, 1024, 6144, 151936 * 2048 * 2 / (1024**2)),
        ("Qwen3-8B", 36, 4096, 4096, 1024, 12288, 151936 * 4096 * 2 * 2 / (1024**2)),
    ]
    model_results: List[Dict[str, Any]] = []
    for m_name, n_layers, d_h, q_out, kv_out, d_ff, embed_mb in model_specs:
        torch.cuda.empty_cache()
        mem0 = torch.cuda.memory_allocated(device)

        q_layers: List[Tuple[SHqOPKLTritonLinear, ...]] = []
        lut = torch.tensor([-1.0, -0.58, -0.26, -0.06, 0.06, 0.26, 0.58, 1.0], dtype=torch.float16, device=device)
        proj_dims = [
            (q_out, d_h),
            (kv_out, d_h),
            (kv_out, d_h),
            (d_h, q_out),
            (d_ff, d_h),
            (d_ff, d_h),
            (d_h, d_ff),
        ]
        for _ in range(n_layers):
            mods = []
            for o_dim, i_dim in proj_dims:
                c = torch.randint(0, 8, (o_dim, i_dim), dtype=torch.uint8, device=device)
                s = (torch.randn((o_dim, i_dim // 128), device=device) * 0.03).to(torch.float16)
                mods.append(SHqOPKLTritonLinear.from_unpacked(c, s, lut, group_size=128, hadamard_block_size=128).to(device))
            q_layers.append(tuple(mods))

        torch.cuda.synchronize()
        w3_vram_gb = (torch.cuda.memory_allocated(device) - mem0) / (1024**3)
        x_h = torch.randn((1, d_h), dtype=torch.float16, device=device)
        x_q = torch.randn((1, q_out), dtype=torch.float16, device=device)
        x_ff = torch.randn((1, d_ff), dtype=torch.float16, device=device)

        @torch.no_grad()
        def _step_w3() -> torch.Tensor:
            h = x_h
            for qp, kp, vp, op, gp, up, dp in q_layers:
                h_r = block_hadamard_transform(h, 128)
                _ = qp(h_r, pre_rotated=True)
                _ = kp(h_r, pre_rotated=True)
                _ = vp(h_r, pre_rotated=True)
                _ = op(x_q, pre_rotated=False)
                g_r = block_hadamard_transform(h, 128)
                _ = gp(g_r, pre_rotated=True)
                _ = up(g_r, pre_rotated=True)
                h = dp(x_ff, pre_rotated=False)
            return h

        ms_eager_w3 = _cuda_time_ms(_step_w3, warmup=5, iters=30)
        ms_cg_w3 = _cuda_graph_time_ms(_step_w3, warmup=5, iters=60)
        del q_layers
        torch.cuda.empty_cache()

        mem1 = torch.cuda.memory_allocated(device)
        fp16_layers: List[Tuple[torch.Tensor, ...]] = []
        for _ in range(n_layers):
            ws = tuple(torch.randn((o_dim, i_dim), dtype=torch.float16, device=device) * 0.02 for o_dim, i_dim in proj_dims)
            fp16_layers.append(ws)
        torch.cuda.synchronize()
        fp16_vram_gb = (torch.cuda.memory_allocated(device) - mem1) / (1024**3)

        @torch.no_grad()
        def _step_fp16() -> torch.Tensor:
            h = x_h
            for wq, wk, wv, wo, wg, wu, wd in fp16_layers:
                _ = F.linear(h, wq)
                _ = F.linear(h, wk)
                _ = F.linear(h, wv)
                _ = F.linear(x_q, wo)
                _ = F.linear(h, wg)
                _ = F.linear(h, wu)
                h = F.linear(x_ff, wd)
            return h

        ms_eager_fp16 = _cuda_time_ms(_step_fp16, warmup=5, iters=30)
        ms_cg_fp16 = _cuda_graph_time_ms(_step_fp16, warmup=5, iters=60)
        del fp16_layers
        torch.cuda.empty_cache()

        embed_gb = embed_mb / 1024.0
        m_rec = {
            "model": m_name,
            "n_layers": n_layers,
            "fp16_linear_vram_gb": round(fp16_vram_gb, 3),
            "w3a16_linear_vram_gb": round(w3_vram_gb, 3),
            "fp16_total_est_vram_gb": round(fp16_vram_gb + embed_gb, 3),
            "w3a16_total_est_vram_gb": round(w3_vram_gb + embed_gb, 3),
            "linear_vram_reduction_x": round(fp16_vram_gb / max(w3_vram_gb, 1e-6), 2),
            "fp16_eager_ms_per_tok": round(ms_eager_fp16, 2),
            "w3a16_eager_ms_per_tok": round(ms_eager_w3, 2),
            "eager_speedup_x": round(ms_eager_fp16 / max(ms_eager_w3, 1e-6), 2),
            "fp16_cg_ms_per_tok": round(ms_cg_fp16, 2),
            "w3a16_cg_ms_per_tok": round(ms_cg_w3, 2),
            "fp16_cg_tok_per_s": round(1000.0 / ms_cg_fp16, 1),
            "w3a16_cg_tok_per_s": round(1000.0 / ms_cg_w3, 1),
            "cg_decode_speedup_x": round(ms_cg_fp16 / max(ms_cg_w3, 1e-6), 2),
        }
        model_results.append(m_rec)
        print(
            f"[triton-stack] {m_name}: VRAM {fp16_vram_gb:.2f}GB -> {w3_vram_gb:.2f}GB ({m_rec['linear_vram_reduction_x']}x) | "
            f"CUDA-Graph Decode {m_rec['fp16_cg_tok_per_s']} -> {m_rec['w3a16_cg_tok_per_s']} tok/s ({m_rec['cg_decode_speedup_x']}x) | "
            f"Eager {ms_eager_fp16:.2f} -> {ms_eager_w3:.2f}ms ({m_rec['eager_speedup_x']}x)",
            flush=True,
        )

    return {
        "stage": "triton_bench",
        "device": gpu_name,
        "triton_version": getattr(triton, "__version__", "unknown"),
        "torch_version": torch.__version__,
        "bpw_packed_linear": 3.125,
        "lut_bytes_per_layer": 16,
        "layer_benchmarks": layer_results,
        "full_stack_benchmarks": model_results,
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Fused Triton W3A16 Single-LUT kernel benchmark")
    ap.add_argument("--out", required=True, help="Output directory for triton_bench_receipt.json")
    args = ap.parse_args(argv)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    receipt = benchmark_triton_w3a16(device)
    receipt["wall_s"] = round(time.time() - t0, 2)
    (out_dir / "triton_bench_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
