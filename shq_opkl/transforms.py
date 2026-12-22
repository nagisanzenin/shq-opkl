"""Fast orthogonal Block-Hadamard transforms for UniLUT-3 and SHq."""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Tuple

import torch


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


@lru_cache(maxsize=32)
def _hadamard_cpu_f64(n: int) -> torch.Tensor:
    if not _is_power_of_two(n):
        raise ValueError(f"Hadamard size must be a power of two, got {n}")
    h = torch.tensor([[1.0]], dtype=torch.float64)
    size = 1
    while size < n:
        top = torch.cat([h, h], dim=1)
        bot = torch.cat([h, -h], dim=1)
        h = torch.cat([top, bot], dim=0)
        size *= 2
    return h / math.sqrt(float(n))


_HADAMARD_DEVICE_CACHE: dict[Tuple[int, str, torch.dtype], torch.Tensor] = {}


def hadamard_matrix(
    block_size: int,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return normalized orthogonal Walsh-Hadamard matrix Q of shape (B, B), Q @ Q.T = I (cached per device/dtype)."""
    dev = torch.device(device)
    key = (int(block_size), str(dev), dtype)
    cached = _HADAMARD_DEVICE_CACHE.get(key)
    if cached is not None:
        return cached
    q = _hadamard_cpu_f64(block_size).to(device=dev, dtype=dtype).contiguous()
    _HADAMARD_DEVICE_CACHE[key] = q
    return q


def block_hadamard_transform(x: torch.Tensor, block_size: int) -> torch.Tensor:
    """Apply orthonormal Block-Hadamard transform along the last dimension of x.

    Since Q is symmetric orthogonal (Q == Q.T == Q^-1), the transform is self-inverse.
    """
    if block_size <= 1:
        return x
    last_dim = x.shape[-1]
    if last_dim % block_size != 0:
        raise ValueError(
            f"Last dimension {last_dim} must be divisible by block_size={block_size}"
        )
    q = hadamard_matrix(block_size, device=x.device, dtype=x.dtype)
    orig_shape = x.shape
    x_blocks = x.reshape(-1, last_dim // block_size, block_size)
    y_blocks = torch.matmul(x_blocks, q)
    return y_blocks.reshape(orig_shape)


def rotate_linear_weight(weight: torch.Tensor, block_size: int) -> torch.Tensor:
    """Rotate weight W (out_features, in_features) right-multiplying by block-diag(Q): W' = W Q."""
    return block_hadamard_transform(weight, block_size)


def rotate_hessian(hessian: torch.Tensor, block_size: int) -> torch.Tensor:
    """Rotate Hessian H (in_features, in_features) via Q^T H Q for block-diag(Q)."""
    if block_size <= 1:
        return hessian
    n = hessian.shape[0]
    if hessian.shape != (n, n):
        raise ValueError(f"Expected square Hessian, got {tuple(hessian.shape)}")
    if n % block_size != 0:
        raise ValueError(f"Hessian dim {n} must be divisible by block_size={block_size}")
    q = hadamard_matrix(block_size, device=hessian.device, dtype=hessian.dtype)
    nb = n // block_size
    h4 = hessian.reshape(nb, block_size, nb, block_size)
    # Apply Q^T on axis 1 and Q on axis 3 (Q is symmetric).
    h4 = torch.einsum("ij,ajbk,kl->aibl", q, h4, q)
    return h4.reshape(n, n)


def verify_hadamard_invariance(
    weight: torch.Tensor,
    activations: torch.Tensor,
    block_size: int,
) -> Tuple[float, float]:
    """Check X @ W^T == (X Q) @ (W Q)^T; returns (max_abs_err, rel_l2_err)."""
    y_ref = activations @ weight.T
    x_rot = block_hadamard_transform(activations, block_size)
    w_rot = rotate_linear_weight(weight, block_size)
    y_rot = x_rot @ w_rot.T
    diff = (y_ref - y_rot).float()
    max_abs = float(diff.abs().max().item())
    denom = float(y_ref.float().norm().item()) + 1e-12
    rel_l2 = float(diff.norm().item()) / denom
    return max_abs, rel_l2
