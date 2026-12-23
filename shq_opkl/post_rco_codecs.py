"""Universal bit-exact differentiable GGML super-block scale & codec engine for Post-RCO GGUF-OPKL.

Covers ALL 11 quantized GGML formats used in ISTA-DASLab GSQ-RCO mixed-precision GGUFs
by integer GGML type ID (works even when PyPI `gguf` predates Q2_0=42!):
  Homogeneous FP16 super-scale d (Theorem 4a):
    - Q8_0    (id=8,  34 B / 32 weights,  d at [0:2])
    - Q2_0    (id=42, 18 B / 64 weights,  d at [0:2])
    - IQ1_S   (id=19, 50 B / 256 weights, d at [0:2])
    - IQ1_M   (id=29, 56 B / 256 weights, d packed in top 4 bits of 4x uint16 scales at [48:56])
    - IQ2_XXS (id=16, 66 B / 256 weights, d at [0:2])
    - IQ2_XS  (id=17, 74 B / 256 weights, d at [0:2])
    - IQ2_S   (id=22, 82 B / 256 weights, d at [0:2])
    - IQ3_XXS (id=18, 98 B / 256 weights, d at [0:2])
    - IQ3_S   (id=21, 110 B / 256 weights, d at [0:2])
    - Q3_K    (id=11, 110 B / 256 weights, d at [108:110]; + full differentiable sc via spingguf_codecs)
  Bi-homogeneous FP16 super-scales (d, dmin) (Theorem 4b):
    - Q2_K    (id=10, 84 B / 256 weights, d at [80:82], dmin at [82:84])

Includes a minimal zero-crash GGUF v2/v3 header reader so unknown newer GGML type IDs
(like Q2_0=42) never crash `gguf.GGUFReader`.
"""

from __future__ import annotations

import shutil
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Mapping, Optional, Tuple

import gguf
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from gguf import quants as gq

from shq_opkl.gguf_codecs import (
    _ste_fp16,
    _ste_round_clamp,
    pack_q3_k,
    unpack_q2_k,
    unpack_q3_k,
)

# Canonical GGML integer type IDs (ggml-org/llama.cpp constants.py)
TYPE_F32 = 0
TYPE_F16 = 1
TYPE_Q8_0 = 8
TYPE_Q2_K = 10
TYPE_Q3_K = 11
TYPE_IQ2_XXS = 16
TYPE_IQ2_XS = 17
TYPE_IQ3_XXS = 18
TYPE_IQ1_S = 19
TYPE_IQ3_S = 21
TYPE_IQ2_S = 22
TYPE_IQ1_M = 29
TYPE_BF16 = 30
TYPE_Q2_0 = 42

# (block_size_weights, block_bytes, d_offset_or_None_for_IQ1_M)
HOMOGENEOUS_SPECS: Dict[int, Tuple[int, int, Optional[int]]] = {
    TYPE_Q8_0: (32, 34, 0),
    TYPE_Q2_0: (64, 18, 0),
    TYPE_IQ1_S: (256, 50, 0),
    TYPE_IQ1_M: (256, 56, None),
    TYPE_IQ2_XXS: (256, 66, 0),
    TYPE_IQ2_XS: (256, 74, 0),
    TYPE_IQ2_S: (256, 82, 0),
    TYPE_IQ3_XXS: (256, 98, 0),
    TYPE_IQ3_S: (256, 110, 0),
    TYPE_Q3_K: (256, 110, 108),
}

BLOCK_SPECS_ALL: Dict[int, Tuple[int, int]] = {
    TYPE_F32: (1, 4),
    TYPE_F16: (1, 2),
    TYPE_BF16: (1, 2),
    TYPE_Q2_K: (256, 84),
    **{k: (v[0], v[1]) for k, v in HOMOGENEOUS_SPECS.items()},
}

TYPE_NAMES: Dict[int, str] = {
    TYPE_F32: "F32",
    TYPE_F16: "F16",
    TYPE_BF16: "BF16",
    TYPE_Q8_0: "Q8_0",
    TYPE_Q2_0: "Q2_0",
    TYPE_Q2_K: "Q2_K",
    TYPE_Q3_K: "Q3_K",
    TYPE_IQ1_S: "IQ1_S",
    TYPE_IQ1_M: "IQ1_M",
    TYPE_IQ2_XXS: "IQ2_XXS",
    TYPE_IQ2_XS: "IQ2_XS",
    TYPE_IQ2_S: "IQ2_S",
    TYPE_IQ3_XXS: "IQ3_XXS",
    TYPE_IQ3_S: "IQ3_S",
}


# ---------------------------------------------------------------------------
# Minimal Zero-Crash GGUF v2/v3 Binary Header Reader (handles Q2_0=42 cleanly)
# ---------------------------------------------------------------------------

@dataclass
class GGUFTensorInfo:
    name: str
    dims_gguf: Tuple[int, ...]  # column-major dims stored in GGUF (ne0, ne1, ...)
    qtype_id: int
    rel_offset: int
    data_offset: int
    n_elements: int
    n_bytes: int

    @property
    def shape_py(self) -> Tuple[int, ...]:
        """Row-major PyTorch/NumPy shape (reversed GGUF dims)."""
        return tuple(reversed(self.dims_gguf))


def _read_u32(f: BinaryIO) -> int:
    return struct.unpack("<I", f.read(4))[0]


def _read_u64(f: BinaryIO) -> int:
    return struct.unpack("<Q", f.read(8))[0]


def _read_str(f: BinaryIO) -> str:
    n = _read_u64(f)
    return f.read(n).decode("utf-8", errors="replace")


_SCALAR_FMT = {
    0: ("<B", 1),   # UINT8
    1: ("<b", 1),   # INT8
    2: ("<H", 2),   # UINT16
    3: ("<h", 2),   # INT16
    4: ("<I", 4),   # UINT32
    5: ("<i", 4),   # INT32
    6: ("<f", 4),   # FLOAT32
    7: ("<?", 1),   # BOOL
    10: ("<Q", 8),  # UINT64
    11: ("<q", 8),  # INT64
    12: ("<d", 8),  # FLOAT64
}


def _read_kv_val(f: BinaryIO, vtype: int, keep_arrays: bool = False) -> Any:
    if vtype == 8:  # STRING
        return _read_str(f)
    if vtype == 9:  # ARRAY
        elem_type = _read_u32(f)
        count = _read_u64(f)
        if elem_type in _SCALAR_FMT:
            fmt, sz = _SCALAR_FMT[elem_type]
            raw = f.read(count * sz)
            if keep_arrays and count <= 512:
                return list(struct.unpack("<" + fmt[1] * count, raw))
            return f"<array[{count}] type={elem_type}>"
        if elem_type == 8:
            if keep_arrays and count <= 512:
                return [_read_str(f) for _ in range(count)]
            for _ in range(count):
                n = _read_u64(f)
                f.seek(n, 1)
            return f"<str_array[{count}]>"
        vals = [_read_kv_val(f, elem_type, keep_arrays=False) for _ in range(count)]
        return vals if (keep_arrays and count <= 512) else f"<array[{count}]>"
    fmt, sz = _SCALAR_FMT[vtype]
    return struct.unpack(fmt, f.read(sz))[0]


def read_gguf_index(path: Path) -> Tuple[Dict[str, Any], Dict[str, GGUFTensorInfo]]:
    """Parse any GGUF v2/v3 metadata + tensor byte offsets without failing on newer GGML type IDs."""
    kv: Dict[str, Any] = {}
    tensors_raw: List[Tuple[str, Tuple[int, ...], int, int]] = []
    with open(path, "rb") as f:
        magic = f.read(4)
        assert magic == b"GGUF", f"Not a GGUF file: {magic!r}"
        version = _read_u32(f)
        assert version in (2, 3), f"Unsupported GGUF version: {version}"
        n_tensors = _read_u64(f)
        n_kv = _read_u64(f)
        for _ in range(n_kv):
            key = _read_str(f)
            vtype = _read_u32(f)
            keep = not key.startswith("tokenizer.ggml.")
            kv[key] = _read_kv_val(f, vtype, keep_arrays=keep)
        for _ in range(n_tensors):
            name = _read_str(f)
            ndims = _read_u32(f)
            dims = tuple(_read_u64(f) for _ in range(ndims))
            qtype_id = _read_u32(f)
            rel_off = _read_u64(f)
            tensors_raw.append((name, dims, qtype_id, rel_off))
        align = int(kv.get("general.alignment", 32))
        pos = f.tell()
        data_start = ((pos + align - 1) // align) * align

    tensors: Dict[str, GGUFTensorInfo] = {}
    for name, dims, qtype_id, rel_off in tensors_raw:
        n_elem = 1
        for d in dims:
            n_elem *= d
        if qtype_id in BLOCK_SPECS_ALL:
            bsz, bbytes = BLOCK_SPECS_ALL[qtype_id]
            n_bytes = (n_elem // bsz) * bbytes
        else:
            qenum = gguf.GGMLQuantizationType(qtype_id)
            bsz, bbytes = gguf.GGML_QUANT_SIZES[qenum]
            n_bytes = (n_elem // bsz) * bbytes
        tensors[name] = GGUFTensorInfo(
            name=name,
            dims_gguf=dims,
            qtype_id=qtype_id,
            rel_offset=rel_off,
            data_offset=data_start + rel_off,
            n_elements=n_elem,
            n_bytes=n_bytes,
        )
    return kv, tensors


def read_tensor_raw(f: BinaryIO, info: GGUFTensorInfo) -> np.ndarray:
    f.seek(info.data_offset)
    return np.frombuffer(f.read(info.n_bytes), dtype=np.uint8).copy()


# ---------------------------------------------------------------------------
# Dequantization & Bit-Exact Scale Packing for ALL 11 Formats (incl. Q2_0=42)
# ---------------------------------------------------------------------------

def dequantize_q2_0_blocks(blocks: np.ndarray) -> np.ndarray:
    """Bit-exact upstream gguf.quants.Q2_0.dequantize_blocks (id=42, 18 B / 64 weights)."""
    n_blocks = blocks.shape[0]
    d = np.ascontiguousarray(blocks[:, :2]).view(np.float16).astype(np.float32)  # (N, 1)
    qs = blocks[:, 2:18]  # (N, 16)
    qs = qs.reshape(n_blocks, 16, 1) >> np.array([0, 2, 4, 6], dtype=np.uint8)
    qs = (qs & np.uint8(0x03)).reshape(n_blocks, 64).astype(np.int8) - np.int8(1)
    return (d * qs.astype(np.float32)).astype(np.float32, copy=False)


def dequantize_blocks_any(blocks: np.ndarray, qtype_id: int) -> np.ndarray:
    if qtype_id == TYPE_Q2_0:
        return dequantize_q2_0_blocks(blocks)
    qenum = gguf.GGMLQuantizationType(qtype_id)
    return gq.dequantize(blocks, qenum).astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# GPU-Vectorized Bit-Exact PyTorch Dequantizer for ALL 11 GGML Formats
# ---------------------------------------------------------------------------

_IQ_TABLE_CACHE: Dict[str, Dict[str, Any]] = {}


def _get_torch_tables(device: torch.device) -> Dict[str, Any]:
    key = str(device)
    if key in _IQ_TABLE_CACHE:
        return _IQ_TABLE_CACHE[key]

    iq_types = [
        (TYPE_IQ1_S, gq.IQ1_S, gguf.GGMLQuantizationType.IQ1_S),
        (TYPE_IQ1_M, gq.IQ1_M, gguf.GGMLQuantizationType.IQ1_M),
        (TYPE_IQ2_XXS, gq.IQ2_XXS, gguf.GGMLQuantizationType.IQ2_XXS),
        (TYPE_IQ2_XS, gq.IQ2_XS, gguf.GGMLQuantizationType.IQ2_XS),
        (TYPE_IQ2_S, gq.IQ2_S, gguf.GGMLQuantizationType.IQ2_S),
        (TYPE_IQ3_XXS, gq.IQ3_XXS, gguf.GGMLQuantizationType.IQ3_XXS),
        (TYPE_IQ3_S, gq.IQ3_S, gguf.GGMLQuantizationType.IQ3_S),
    ]
    grids: Dict[int, torch.Tensor] = {}
    for qid, cls, qenum in iq_types:
        if cls.grid is None:
            bbytes = gguf.GGML_QUANT_SIZES[qenum][1]
            gq.dequantize(np.zeros((1, bbytes), dtype=np.uint8), qenum)
        assert cls.grid is not None
        g = np.ascontiguousarray(cls.grid.reshape(-1, cls.grid.shape[-1]), dtype=np.float32)
        grids[qid] = torch.from_numpy(g).to(device=device, dtype=torch.float32)

    ks_u8 = np.frombuffer(gq.IQ2_XXS.ksigns, dtype=np.uint8)  # (128,)
    bits8 = np.arange(8, dtype=np.uint8)
    ks_bits = ((ks_u8[:, None] >> bits8[None, :]) & 1)
    ksigns_pm1 = np.where(ks_bits == 0, 1.0, -1.0).astype(np.float32)

    all_u8 = np.arange(256, dtype=np.uint8)
    all_bits = ((all_u8[:, None] >> bits8[None, :]) & 1)
    byte_pm1 = np.where(all_bits == 0, 1.0, -1.0).astype(np.float32)

    tbl = {
        "grids": grids,
        "ksigns_pm1": torch.from_numpy(ksigns_pm1).to(device=device, dtype=torch.float32),
        "byte_pm1": torch.from_numpy(byte_pm1).to(device=device, dtype=torch.float32),
        "s0246": torch.tensor([0, 2, 4, 6], dtype=torch.int32, device=device),
        "s04": torch.tensor([0, 4], dtype=torch.int32, device=device),
        "s0369": torch.tensor([0, 3, 6, 9], dtype=torch.int32, device=device),
        "s12840": torch.tensor([12, 8, 4, 0], dtype=torch.int32, device=device),
        "s07": torch.arange(8, dtype=torch.int32, device=device),
        "s071421": torch.tensor([0, 7, 14, 21], dtype=torch.int64, device=device),
    }
    _IQ_TABLE_CACHE[key] = tbl
    return tbl


def _u16_le(b: torch.Tensor) -> torch.Tensor:
    return b[:, 0::2].to(torch.int32) | (b[:, 1::2].to(torch.int32) << 8)


def _u32_le(b: torch.Tensor) -> torch.Tensor:
    return (
        b[:, 0::4].to(torch.int64)
        | (b[:, 1::4].to(torch.int64) << 8)
        | (b[:, 2::4].to(torch.int64) << 16)
        | (b[:, 3::4].to(torch.int64) << 24)
    )


def _fp16_le(b: torch.Tensor) -> torch.Tensor:
    return b.contiguous().view(torch.float16).float()


def _dequant_chunk_torch(b: torch.Tensor, qtype_id: int, tbl: Dict[str, Any]) -> torch.Tensor:
    n = b.shape[0]
    if qtype_id == TYPE_Q8_0:
        d = _fp16_le(b[:, :2])
        x = b[:, 2:34].view(torch.int8).float()
        return d * x
    if qtype_id == TYPE_Q2_0:
        d = _fp16_le(b[:, :2])
        qs = (b[:, 2:18].to(torch.int32).unsqueeze(-1) >> tbl["s0246"]) & 3
        return d * (qs.reshape(n, 64) - 1).float()
    if qtype_id == TYPE_Q2_K:
        scales = b[:, :16].to(torch.int32)
        qs_raw = b[:, 16:80].to(torch.int32)
        d = _fp16_le(b[:, 80:82])
        dmin = _fp16_le(b[:, 82:84])
        dl = (d * (scales & 0x0F).float()).reshape(n, 16, 1)
        ml = (dmin * (scales >> 4).float()).reshape(n, 16, 1)
        qs = ((qs_raw.reshape(n, 2, 1, 32) >> tbl["s0246"].reshape(1, 1, 4, 1)) & 3).reshape(n, 16, 16).float()
        return (dl * qs - ml).reshape(n, 256)
    if qtype_id == TYPE_Q3_K:
        hmask = b[:, :32].to(torch.int32)
        qs = b[:, 32:96].to(torch.int32)
        sc_raw = b[:, 96:108].to(torch.int32)
        d = _fp16_le(b[:, 108:110])
        lsc = (sc_raw[:, :8].reshape(n, 1, 8) >> tbl["s04"].reshape(1, 2, 1)).reshape(n, 16)
        hsc = (sc_raw[:, 8:12].reshape(n, 1, 4) >> tbl["s0246"].reshape(1, 4, 1)).reshape(n, 16)
        sc = (((lsc & 0x0F) | ((hsc & 0x03) << 4)) - 32).float()
        dl = (d * sc).reshape(n, 16, 1)
        ql = (qs.reshape(n, 2, 1, 32) >> tbl["s0246"].reshape(1, 1, 4, 1)).reshape(n, 16, 16) & 3
        qh = ((hmask.reshape(n, 1, 1, 32) >> tbl["s07"].reshape(1, 1, 8, 1)).reshape(n, 16, 16) & 1) ^ 1
        q = (ql - (qh << 2)).float()
        return (dl * q).reshape(n, 256)
    if qtype_id == TYPE_IQ1_S:
        d = _fp16_le(b[:, :2])
        qs = b[:, 2:34].to(torch.int32)
        qh = _u16_le(b[:, 34:50])
        dl = (d * (2 * ((qh >> 12) & 7) + 1).float()).reshape(n, 8, 1, 1)
        dv = float(gq.IQ1_S.delta)
        delta = torch.where((qh & 0x8000) == 0, dv, -dv).reshape(n, 8, 1, 1)
        qh_sh = ((qh.unsqueeze(-1) >> tbl["s0369"].reshape(1, 1, 4)) & 7).reshape(n, 32)
        idx = (qs | (qh_sh << 8)).long()
        grid = tbl["grids"][TYPE_IQ1_S][idx].reshape(n, 8, 4, 8)
        return (dl * (grid + delta)).reshape(n, 256)
    if qtype_id == TYPE_IQ1_M:
        qs = b[:, :32].to(torch.int32)
        qh = b[:, 32:48].to(torch.int32)
        scales = _u16_le(b[:, 48:56])
        dn = (scales & 0xF000) >> tbl["s12840"].reshape(1, 4)
        d_u16 = dn[:, 0] | dn[:, 1] | dn[:, 2] | dn[:, 3]
        d_bytes = torch.stack((d_u16 & 0xFF, (d_u16 >> 8) & 0xFF), dim=-1).to(torch.uint8)
        d = _fp16_le(d_bytes)
        sc = ((scales.unsqueeze(-1) >> tbl["s0369"].reshape(1, 1, 4)) & 7).reshape(n, 16)
        dl = (d * (2 * sc + 1).float()).reshape(n, 8, 2, 1, 1)
        qh_nib = qh.unsqueeze(-1) >> tbl["s04"].reshape(1, 1, 2)
        idx = (qs | ((qh_nib & 7).reshape(n, 32) << 8)).long()
        dv = float(gq.IQ1_M.delta)
        delta = torch.where((qh_nib & 8) == 0, dv, -dv).reshape(n, 8, 2, 2, 1)
        grid = tbl["grids"][TYPE_IQ1_M][idx].reshape(n, 8, 2, 2, 8)
        return (dl * (grid + delta)).reshape(n, 256)
    if qtype_id == TYPE_IQ2_XXS:
        d = _fp16_le(b[:, :2])
        qs32 = _u32_le(b[:, 2:66]).reshape(n, 8, 2)
        db = (d * (0.5 + (qs32[..., 1] >> 28).float()) * 0.25).reshape(n, 8, 1, 1)
        s_idx = ((qs32[..., 1].unsqueeze(-1) >> tbl["s071421"].reshape(1, 1, 4)) & 0x7F).long()
        signs = tbl["ksigns_pm1"][s_idx]
        g_idx = b[:, 2:66].reshape(n, 8, 8)[:, :, :4].long()
        grid = tbl["grids"][TYPE_IQ2_XXS][g_idx]
        return (db * grid * signs).reshape(n, 256)
    if qtype_id == TYPE_IQ2_XS:
        d = _fp16_le(b[:, :2])
        qs16 = _u16_le(b[:, 2:66])
        sc_b = b[:, 66:74].to(torch.int32)
        sc = ((sc_b.unsqueeze(-1) >> tbl["s04"].reshape(1, 1, 2)) & 0x0F).reshape(n, 16)
        db = (d * (0.5 + sc.float()) * 0.25).reshape(n, 16, 1, 1)
        signs = tbl["ksigns_pm1"][(qs16 >> 9).long()].reshape(n, 16, 2, 8)
        grid = tbl["grids"][TYPE_IQ2_XS][(qs16 & 511).long()].reshape(n, 16, 2, 8)
        return (db * grid * signs).reshape(n, 256)
    if qtype_id == TYPE_IQ2_S:
        d = _fp16_le(b[:, :2])
        qs = b[:, 2:34].to(torch.int32)
        signs_b = b[:, 34:66].long()
        qh = b[:, 66:74].to(torch.int32)
        sc_b = b[:, 74:82].to(torch.int32)
        sc = ((sc_b.unsqueeze(-1) >> tbl["s04"].reshape(1, 1, 2)) & 0x0F).reshape(n, 16)
        db = (d * (0.5 + sc.float()) * 0.25).reshape(n, 16, 1, 1)
        signs = tbl["byte_pm1"][signs_b].reshape(n, 16, 2, 8)
        qh_sh = ((qh.unsqueeze(-1) >> tbl["s0246"].reshape(1, 1, 4)) & 3).reshape(n, 32)
        idx = (qs | (qh_sh << 8)).long()
        grid = tbl["grids"][TYPE_IQ2_S][idx].reshape(n, 16, 2, 8)
        return (db * grid * signs).reshape(n, 256)
    if qtype_id == TYPE_IQ3_XXS:
        d = _fp16_le(b[:, :2])
        qs = b[:, 2:66].long()
        sc32 = _u32_le(b[:, 66:98])
        db = (d * (0.5 + (sc32 >> 28).float()) * 0.5).reshape(n, 8, 1, 1)
        s_idx = ((sc32.unsqueeze(-1) >> tbl["s071421"].reshape(1, 1, 4)) & 0x7F).long()
        signs = tbl["ksigns_pm1"][s_idx]
        grid = tbl["grids"][TYPE_IQ3_XXS][qs].reshape(n, 8, 4, 8)
        return (db * grid * signs).reshape(n, 256)
    if qtype_id == TYPE_IQ3_S:
        d = _fp16_le(b[:, :2])
        qs = b[:, 2:66].to(torch.int32)
        qh = b[:, 66:74].to(torch.int32)
        signs_b = b[:, 74:106].long()
        sc_b = b[:, 106:110].to(torch.int32)
        sc = ((sc_b.unsqueeze(-1) >> tbl["s04"].reshape(1, 1, 2)) & 0x0F).reshape(n, 8)
        db = (d * (1.0 + 2.0 * sc.float())).reshape(n, 8, 1, 1)
        signs = tbl["byte_pm1"][signs_b].reshape(n, 8, 4, 8)
        qh_sh = ((qh.unsqueeze(-1) >> tbl["s07"].reshape(1, 1, 8)) & 1).reshape(n, 64)
        idx = (qs | (qh_sh << 8)).long()
        grid = tbl["grids"][TYPE_IQ3_S][idx].reshape(n, 8, 4, 8)
        return (db * grid * signs).reshape(n, 256)
    raise ValueError(f"Unsupported qtype_id for torch dequantize: {qtype_id}")


@torch.no_grad()
def dequantize_blocks_torch(
    blocks_u8: np.ndarray,
    qtype_id: int,
    device: torch.device,
    out_dtype: torch.dtype = torch.float32,
    chunk_blocks: int = 262_144,
) -> torch.Tensor:
    """Bit-exact GPU-vectorized dequantizer for all 11 GGML formats (400x faster than CPU numpy)."""
    bsz, bbytes = BLOCK_SPECS_ALL[qtype_id]
    blocks = np.ascontiguousarray(blocks_u8, dtype=np.uint8).reshape(-1, bbytes)
    n = blocks.shape[0]
    tbl = _get_torch_tables(device)
    out = torch.empty((n, bsz), device=device, dtype=out_dtype)
    for start in range(0, n, chunk_blocks):
        end = min(n, start + chunk_blocks)
        b_t = torch.from_numpy(blocks[start:end]).to(device=device, non_blocking=False)
        w = _dequant_chunk_torch(b_t, qtype_id, tbl)
        out[start:end] = w.to(out_dtype)
    return out


@torch.no_grad()
def unpack_q2_k_parts_torch(
    blocks_u8: np.ndarray,
    device: torch.device,
    out_dtype: torch.dtype = torch.bfloat16,
    chunk_blocks: int = 262_144,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    blocks = np.ascontiguousarray(blocks_u8, dtype=np.uint8).reshape(-1, 84)
    n = blocks.shape[0]
    tbl = _get_torch_tables(device)
    pos_out = torch.empty((n, 256), device=device, dtype=out_dtype)
    neg_out = torch.empty((n, 256), device=device, dtype=out_dtype)
    d_out = torch.empty((n,), device=device, dtype=torch.float32)
    dm_out = torch.empty((n,), device=device, dtype=torch.float32)
    for start in range(0, n, chunk_blocks):
        end = min(n, start + chunk_blocks)
        m = end - start
        b = torch.from_numpy(blocks[start:end]).to(device=device)
        scales = b[:, :16].to(torch.int32)
        qs_raw = b[:, 16:80].to(torch.int32)
        d = _fp16_le(b[:, 80:82])
        dmin = _fp16_le(b[:, 82:84])
        dl = (d * (scales & 0x0F).float()).reshape(m, 16, 1)
        ml = (dmin * (scales >> 4).float()).reshape(m, 16, 1)
        qs = ((qs_raw.reshape(m, 2, 1, 32) >> tbl["s0246"].reshape(1, 1, 4, 1)) & 3).reshape(m, 16, 16).float()
        pos_out[start:end] = (dl * qs).reshape(m, 256).to(out_dtype)
        neg_out[start:end] = ml.expand(m, 16, 16).reshape(m, 256).to(out_dtype)
        d_out[start:end] = d.reshape(m)
        dm_out[start:end] = dmin.reshape(m)
    return pos_out, neg_out, d_out, dm_out


@torch.no_grad()
def unpack_q3_k_torch(
    blocks_u8: np.ndarray,
    device: torch.device,
    chunk_blocks: int = 262_144,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    blocks = np.ascontiguousarray(blocks_u8, dtype=np.uint8).reshape(-1, 110)
    n = blocks.shape[0]
    tbl = _get_torch_tables(device)
    d_out = torch.empty((n,), device=device, dtype=torch.float32)
    sc_out = torch.empty((n, 16), device=device, dtype=torch.float32)
    q_out = torch.empty((n, 16, 16), device=device, dtype=torch.int8)
    for start in range(0, n, chunk_blocks):
        end = min(n, start + chunk_blocks)
        m = end - start
        b = torch.from_numpy(blocks[start:end]).to(device=device)
        hmask = b[:, :32].to(torch.int32)
        qs = b[:, 32:96].to(torch.int32)
        sc_raw = b[:, 96:108].to(torch.int32)
        d = _fp16_le(b[:, 108:110]).reshape(m)
        lsc = (sc_raw[:, :8].reshape(m, 1, 8) >> tbl["s04"].reshape(1, 2, 1)).reshape(m, 16)
        hsc = (sc_raw[:, 8:12].reshape(m, 1, 4) >> tbl["s0246"].reshape(1, 4, 1)).reshape(m, 16)
        sc = (((lsc & 0x0F) | ((hsc & 0x03) << 4)) - 32).float()
        ql = (qs.reshape(m, 2, 1, 32) >> tbl["s0246"].reshape(1, 1, 4, 1)).reshape(m, 16, 16) & 3
        qh = ((hmask.reshape(m, 1, 1, 32) >> tbl["s07"].reshape(1, 1, 8, 1)).reshape(m, 16, 16) & 1) ^ 1
        q = (ql - (qh << 2)).to(torch.int8)
        d_out[start:end] = d
        sc_out[start:end] = sc
        q_out[start:end] = q
    return d_out, sc_out, q_out


def unpack_super_d(blocks: np.ndarray, qtype_id: int) -> np.ndarray:
    """Extract FP16 super-scale d (float32 shape (n_blocks,)) from raw uint8 blocks."""
    n = blocks.shape[0]
    if qtype_id == TYPE_IQ1_M:
        scales_u16 = np.ascontiguousarray(blocks[:, 48:56]).view(np.uint16).reshape(n, 4)
        shifts = np.array([12, 8, 4, 0], dtype=np.uint16).reshape(1, 4)
        nibbles = (scales_u16 & np.uint16(0xF000)) >> shifts
        d_u16 = nibbles[:, 0] | nibbles[:, 1] | nibbles[:, 2] | nibbles[:, 3]
        return d_u16.view(np.float16).astype(np.float32).reshape(n)
    _, bbytes, off = HOMOGENEOUS_SPECS[qtype_id]
    assert blocks.shape[1] == bbytes and off is not None
    return np.ascontiguousarray(blocks[:, off : off + 2]).view(np.float16).astype(np.float32).reshape(n)


def pack_super_d_inplace(blocks: np.ndarray, qtype_id: int, d_new: np.ndarray) -> np.ndarray:
    """Return copy of raw uint8 blocks with ONLY the FP16 super-scale d updated bit-exactly."""
    out = blocks.copy()
    n = out.shape[0]
    d_f16 = np.asarray(d_new, dtype=np.float32).reshape(n).astype(np.float16)
    if qtype_id == TYPE_IQ1_M:
        d_u16 = d_f16.view(np.uint16).reshape(n, 1)
        scales_u16 = np.ascontiguousarray(out[:, 48:56]).view(np.uint16).reshape(n, 4).copy()
        shifts = np.array([12, 8, 4, 0], dtype=np.uint16).reshape(1, 4)
        new_hi = (d_u16 << shifts) & np.uint16(0xF000)
        scales_u16 = (scales_u16 & np.uint16(0x0FFF)) | new_hi
        out[:, 48:56] = scales_u16.view(np.uint8).reshape(n, 8)
        return out
    _, bbytes, off = HOMOGENEOUS_SPECS[qtype_id]
    assert out.shape[1] == bbytes and off is not None
    out[:, off : off + 2] = d_f16.reshape(n, 1).view(np.uint8)
    return out


class UniversalHomogeneousLinear(nn.Module):
    """Bit-exact differentiable super-scale recalibration for ANY homogeneous GGML format (Theorem 4a)."""

    def __init__(
        self,
        raw_bytes: np.ndarray,
        qtype_id: int,
        out_features: int,
        in_features: int,
        device: torch.device,
        compute_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        bsz, bbytes, _ = HOMOGENEOUS_SPECS[qtype_id]
        assert in_features % bsz == 0, f"in_features={in_features} not divisible by block={bsz}"
        n_blocks = out_features * (in_features // bsz)
        blocks_u8 = np.ascontiguousarray(raw_bytes, dtype=np.uint8).reshape(n_blocks, bbytes)

        self.qtype_id = qtype_id
        self.block_size = bsz
        self.block_bytes = bbytes
        self.out_features = out_features
        self.in_features = in_features
        self.n_blocks = n_blocks
        self.compute_dtype = compute_dtype
        self._raw_blocks_cpu = blocks_u8.copy()

        d_orig = unpack_super_d(blocks_u8, qtype_id)
        w_base = dequantize_blocks_torch(blocks_u8, qtype_id, device=device, out_dtype=compute_dtype)

        self.register_buffer("w_base", w_base)
        self.register_buffer("d_orig", torch.from_numpy(d_orig).to(device=device, dtype=torch.float32))
        self.d_mult = nn.Parameter(torch.ones(n_blocks, device=device, dtype=torch.float32))

    def dequant_weight(self) -> torch.Tensor:
        d_new = _ste_fp16(self.d_orig * self.d_mult)
        safe_d = torch.where(self.d_orig != 0.0, self.d_orig, torch.ones_like(self.d_orig))
        ratio = torch.where(self.d_orig != 0.0, d_new / safe_d, torch.ones_like(d_new))
        w = self.w_base * ratio.to(self.w_base.dtype).unsqueeze(1)
        return w.view(self.out_features, self.in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.dequant_weight().to(x.dtype)
        return F.linear(x, w)

    @torch.no_grad()
    def export_raw_bytes(self) -> np.ndarray:
        d_new = (self.d_orig * self.d_mult).detach().cpu().numpy().astype(np.float32)
        return pack_super_d_inplace(self._raw_blocks_cpu, self.qtype_id, d_new).reshape(-1)


class UniversalBiHomogeneousQ2KLinear(nn.Module):
    """Bit-exact differentiable (d, dmin) super-scale recalibration for Q2_K (Theorem 4b)."""

    def __init__(
        self,
        raw_bytes: np.ndarray,
        out_features: int,
        in_features: int,
        device: torch.device,
        compute_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        assert in_features % 256 == 0
        n_blocks = out_features * (in_features // 256)
        blocks_u8 = np.ascontiguousarray(raw_bytes, dtype=np.uint8).reshape(n_blocks, 84)
        pos_base, neg_base, d_t, dmin_t = unpack_q2_k_parts_torch(blocks_u8, device=device, out_dtype=compute_dtype)

        self.qtype_id = TYPE_Q2_K
        self.out_features = out_features
        self.in_features = in_features
        self.n_blocks = n_blocks
        self.compute_dtype = compute_dtype
        self._raw_blocks_cpu = blocks_u8.copy()

        self.register_buffer("pos_base", pos_base)
        self.register_buffer("neg_base", neg_base)
        self.register_buffer("d_orig", d_t)
        self.register_buffer("dmin_orig", dmin_t)
        self.d_mult = nn.Parameter(torch.ones(n_blocks, device=device, dtype=torch.float32))
        self.dmin_mult = nn.Parameter(torch.ones(n_blocks, device=device, dtype=torch.float32))

    def dequant_weight(self) -> torch.Tensor:
        d_new = _ste_fp16(self.d_orig * self.d_mult)
        dmin_new = _ste_fp16(self.dmin_orig * self.dmin_mult)
        safe_d = torch.where(self.d_orig != 0.0, self.d_orig, torch.ones_like(self.d_orig))
        safe_dm = torch.where(self.dmin_orig != 0.0, self.dmin_orig, torch.ones_like(self.dmin_orig))
        r_d = torch.where(self.d_orig != 0.0, d_new / safe_d, torch.ones_like(d_new))
        r_dm = torch.where(self.dmin_orig != 0.0, dmin_new / safe_dm, torch.ones_like(dmin_new))
        w = self.pos_base * r_d.to(self.pos_base.dtype).unsqueeze(1) - self.neg_base * r_dm.to(self.neg_base.dtype).unsqueeze(1)
        return w.view(self.out_features, self.in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.dequant_weight().to(x.dtype)
        return F.linear(x, w)

    @torch.no_grad()
    def export_raw_bytes(self) -> np.ndarray:
        out = self._raw_blocks_cpu.copy()
        d_new = (self.d_orig * self.d_mult).detach().cpu().numpy().astype(np.float16).reshape(self.n_blocks, 1).view(np.uint8)
        dm_new = (self.dmin_orig * self.dmin_mult).detach().cpu().numpy().astype(np.float16).reshape(self.n_blocks, 1).view(np.uint8)
        out[:, 80:82] = d_new
        out[:, 82:84] = dm_new
        return out.reshape(-1)


class DifferentiableQ3KSubscaleLinear(nn.Module):
    """High-leverage Q3_K LM-head / projection layer: AdamW on FP16 d + SalientRMSMomentum on 6-bit sc."""

    def __init__(
        self,
        raw_bytes: np.ndarray,
        out_features: int,
        in_features: int,
        device: torch.device,
        compute_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        assert in_features % 256 == 0
        n_blocks = out_features * (in_features // 256)
        blocks_u8 = np.ascontiguousarray(raw_bytes, dtype=np.uint8).reshape(n_blocks, 110)
        d_t, sc_t, q_t = unpack_q3_k_torch(blocks_u8, device=device)

        self.qtype_id = TYPE_Q3_K
        self.out_features = out_features
        self.in_features = in_features
        self.n_blocks = n_blocks
        self.compute_dtype = compute_dtype

        self.register_buffer("d_orig", d_t)
        self.register_buffer("q_buf", q_t)
        self.d_mult = nn.Parameter(torch.ones(n_blocks, device=device, dtype=torch.float32))
        self.sc = nn.Parameter(sc_t)

    def dequant_weight(self) -> torch.Tensor:
        d_eff = _ste_fp16(self.d_orig * self.d_mult).to(self.compute_dtype)
        sc_eff = _ste_round_clamp(self.sc, -32.0, 31.0).to(self.compute_dtype)
        w = (d_eff[:, None, None] * sc_eff[:, :, None]) * self.q_buf.to(self.compute_dtype)
        return w.view(self.out_features, self.in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.dequant_weight().to(x.dtype)
        return F.linear(x, w)

    @torch.no_grad()
    def export_raw_bytes(self) -> np.ndarray:
        d_new = (self.d_orig * self.d_mult).detach().cpu().numpy().astype(np.float32)
        sc_new = self.sc.detach().cpu().numpy().astype(np.float32)
        q_cpu = self.q_buf.detach().cpu().numpy().astype(np.float32)
        return pack_q3_k(d_new, sc_new, q_cpu).reshape(-1)


def make_post_rco_linear(
    raw_bytes: np.ndarray,
    qtype_id: int,
    out_features: int,
    in_features: int,
    device: torch.device,
    train_q3k_subscales: bool = False,
    compute_dtype: torch.dtype = torch.bfloat16,
) -> nn.Module:
    if qtype_id == TYPE_Q2_K:
        return UniversalBiHomogeneousQ2KLinear(raw_bytes, out_features, in_features, device, compute_dtype)
    if qtype_id == TYPE_Q3_K and train_q3k_subscales:
        return DifferentiableQ3KSubscaleLinear(raw_bytes, out_features, in_features, device, compute_dtype)
    if qtype_id in HOMOGENEOUS_SPECS:
        return UniversalHomogeneousLinear(raw_bytes, qtype_id, out_features, in_features, device, compute_dtype)
    raise ValueError(f"Unsupported qtype_id for Post-RCO linear: {qtype_id}")


def patch_gguf_inplace(
    src_gguf: Path,
    dst_gguf: Path,
    patched_tensors: Mapping[str, np.ndarray],
) -> Dict[str, object]:
    """Copy src_gguf -> dst_gguf and overwrite exact byte slices (0-byte size diff, handles Q2_0=42)."""
    dst_gguf.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_gguf, dst_gguf)

    _, tensor_index = read_gguf_index(src_gguf)

    n_written = 0
    total_bytes = 0
    changed_bytes = 0
    with open(dst_gguf, "r+b") as f:
        for name, arr in patched_tensors.items():
            if name not in tensor_index:
                raise KeyError(f"GGUF tensor not found: {name}")
            info = tensor_index[name]
            new_bytes = np.ascontiguousarray(arr).view(np.uint8).reshape(-1)
            if new_bytes.nbytes != info.n_bytes:
                raise ValueError(f"{name}: byte size mismatch {new_bytes.nbytes} != {info.n_bytes}")
            f.seek(info.data_offset)
            old_bytes = np.frombuffer(f.read(info.n_bytes), dtype=np.uint8)
            changed_bytes += int(np.count_nonzero(old_bytes != new_bytes))
            total_bytes += info.n_bytes
            f.seek(info.data_offset)
            f.write(new_bytes.tobytes())
            n_written += 1

    assert src_gguf.stat().st_size == dst_gguf.stat().st_size, "GGUF size changed!"
    return {
        "src_bytes": src_gguf.stat().st_size,
        "dst_bytes": dst_gguf.stat().st_size,
        "tensors_patched": n_written,
        "patched_total_bytes": total_bytes,
        "changed_bytes": changed_bytes,
        "changed_bytes_pct": round(100.0 * changed_bytes / max(1, total_bytes), 4),
    }
