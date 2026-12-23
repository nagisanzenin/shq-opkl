"""Unit tests for universal 11-format Post-RCO GGUF codecs (0.0 diff + bit-exact scale repack)."""

from __future__ import annotations

import numpy as np
import torch

from shq_opkl.post_rco_codecs import (
    HOMOGENEOUS_SPECS,
    TYPE_IQ1_M,
    TYPE_Q2_0,
    TYPE_Q2_K,
    TYPE_Q3_K,
    dequantize_blocks_any,
    dequantize_blocks_torch,
    make_post_rco_linear,
    pack_super_d_inplace,
    unpack_super_d,
)


def _make_valid_random_blocks(qtype_id: int, n_blocks: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if qtype_id == TYPE_Q2_K:
        raw = rng.integers(0, 256, size=(n_blocks, 84), dtype=np.uint8)
        raw[:, 80:82] = rng.uniform(0.01, 0.25, size=(n_blocks, 1)).astype(np.float16).view(np.uint8)
        raw[:, 82:84] = rng.uniform(0.01, 0.25, size=(n_blocks, 1)).astype(np.float16).view(np.uint8)
        return raw
    _, bbytes, off = HOMOGENEOUS_SPECS[qtype_id]
    raw = rng.integers(0, 256, size=(n_blocks, bbytes), dtype=np.uint8)
    d = rng.uniform(0.01, 0.25, size=(n_blocks, 1)).astype(np.float16)
    if qtype_id == TYPE_IQ1_M:
        return pack_super_d_inplace(raw, qtype_id, d.astype(np.float32).reshape(-1))
    assert off is not None
    raw[:, off : off + 2] = d.view(np.uint8)
    return raw


def test_all_11_formats_zero_diff_init_and_bit_exact_scale_patch() -> None:
    all_qtypes = list(HOMOGENEOUS_SPECS.keys()) + [TYPE_Q2_K]
    assert len(all_qtypes) == 11
    assert TYPE_Q2_0 in all_qtypes
    assert HOMOGENEOUS_SPECS[TYPE_Q2_0] == (64, 18, 0)
    device = torch.device("cpu")

    for idx, qtype_id in enumerate(all_qtypes):
        bsz = 256 if qtype_id == TYPE_Q2_K else HOMOGENEOUS_SPECS[qtype_id][0]
        out_f, in_f = 4, bsz * 2
        n_blocks = out_f * (in_f // bsz)
        blocks = _make_valid_random_blocks(qtype_id, n_blocks, seed=100 + idx)

        w_ref = dequantize_blocks_any(blocks, qtype_id).reshape(out_f, in_f)
        w_torch = dequantize_blocks_torch(blocks, qtype_id, device=device, out_dtype=torch.float32, chunk_blocks=3).reshape(out_f, in_f).numpy()
        assert float(np.max(np.abs(w_ref - w_torch))) == 0.0, f"qtype={qtype_id}: torch dequant mismatch!"

        layer = make_post_rco_linear(
            blocks.reshape(-1),
            qtype_id,
            out_f,
            in_f,
            device,
            train_q3k_subscales=(qtype_id == TYPE_Q3_K),
            compute_dtype=torch.float32,
        )
        w_got = layer.dequant_weight().detach().numpy()
        assert float(np.max(np.abs(w_ref - w_got))) == 0.0, f"qtype={qtype_id}: non-zero init diff"

        exp_init = layer.export_raw_bytes().reshape(blocks.shape)
        assert np.array_equal(exp_init, blocks), f"qtype={qtype_id}: 0-byte roundtrip failed"

        with torch.no_grad():
            layer.d_mult.mul_(1.13)
            if hasattr(layer, "dmin_mult"):
                layer.dmin_mult.mul_(0.87)
            if hasattr(layer, "sc"):
                layer.sc.add_(1.0).clamp_(-32.0, 31.0)

        w_after_torch = layer.dequant_weight().detach().numpy()
        exp_after = layer.export_raw_bytes().reshape(blocks.shape)
        w_after_gguf = dequantize_blocks_any(exp_after, qtype_id).reshape(out_f, in_f)
        max_patch_diff = float(np.max(np.abs(w_after_torch - w_after_gguf)))
        assert max_patch_diff < 1e-5, f"qtype={qtype_id}: patched diff {max_patch_diff}"

        x = torch.randn(2, in_f, dtype=torch.float32)
        y = layer(x)
        (y ** 2).mean().backward()
        assert layer.d_mult.grad is not None and float(layer.d_mult.grad.abs().sum()) > 0.0
        if hasattr(layer, "sc"):
            assert layer.sc.grad is not None and float(layer.sc.grad.abs().sum()) > 0.0


def test_iq1_m_nibble_pack_preserves_subscales() -> None:
    blocks = _make_valid_random_blocks(TYPE_IQ1_M, 16, seed=7)
    d_old = unpack_super_d(blocks, TYPE_IQ1_M)
    low_before = np.ascontiguousarray(blocks[:, 48:56]).view(np.uint16) & np.uint16(0x0FFF)
    d_target = (d_old * 1.25).astype(np.float16).astype(np.float32)
    patched = pack_super_d_inplace(blocks, TYPE_IQ1_M, d_target)
    d_readback = unpack_super_d(patched, TYPE_IQ1_M)
    low_after = np.ascontiguousarray(patched[:, 48:56]).view(np.uint16) & np.uint16(0x0FFF)
    assert np.array_equal(d_readback, d_target)
    assert np.array_equal(low_before, low_after)
    assert np.array_equal(blocks[:, :48], patched[:, :48])
