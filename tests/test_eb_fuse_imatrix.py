"""Unit tests for Empirical-Bayes Per-Expert Shrinkage imatrix fusion (Theorems 1 & 2)."""

from __future__ import annotations

import numpy as np

from shq_opkl.eb_fuse_imatrix import (
    EBFuseConfig,
    compute_eb_shrinkage_alpha,
    fuse_expert_pair,
)


def test_cold_expert_strictly_protected() -> None:
    """Experts with n_op == 0 or < min_op_count must inherit 100% of Base Prior (alpha == 0)."""
    E, D = 128, 64
    rng = np.random.default_rng(42)
    m0 = rng.uniform(0.5, 2.0, size=(E, D))
    m1 = rng.uniform(1.0, 5.0, size=(E, D))
    c0 = np.full(E, 1500.0)
    c1 = np.zeros(E)
    c1[0:10] = 0.0      # completely cold
    c1[10:20] = 25.0    # below min_op_count=50
    c1[20:] = 800.0     # hot reasoning experts

    s0 = m0 * c0[:, None]
    s1 = m1 * c1[:, None]
    cfg = EBFuseConfig(tau_base=250.0, min_op_count=50.0, max_alpha=0.75, mode="eb")
    s_star, c_star, alpha = fuse_expert_pair(s0, c0, s1, c1, cfg)

    assert np.all(alpha[:20] == 0.0)
    assert np.all(alpha[20:] > 0.3)
    assert np.all(alpha <= cfg.max_alpha + 1e-12)
    # Exact GGUF quotient verification (Theorem 2)
    recovered = s_star.astype(np.float64) / c_star[:, None].astype(np.float64)
    np.testing.assert_allclose(recovered[:20], m0[:20], rtol=1e-5, atol=1e-5)
    expected_hot = (1.0 - alpha[20:, None]) * m0[20:] + alpha[20:, None] * m1[20:]
    np.testing.assert_allclose(recovered[20:], expected_hot, rtol=1e-5, atol=1e-5)


def test_eb_shrinkage_beats_pure_base_and_pure_op_on_synthetic_mse() -> None:
    """Monte Carlo validation of Theorem 1 on real squared-Gaussian activations x^2."""
    rng = np.random.default_rng(7)
    E, D = 128, 32
    # True target second moment mu = E[x^2]; base has shift Delta; OP is unbiased with Zipfian counts
    mu = rng.uniform(1.0, 3.0, size=(E, D))
    delta = rng.normal(0.0, 0.35, size=(E, D))
    mu_base = np.maximum(mu - delta, 0.2)

    c0 = np.full(E, 2000.0)
    # Zipfian OP counts: half experts cold/scarce (3..40), half hot (150..2000)
    c1 = np.concatenate([rng.integers(3, 40, size=64), rng.integers(150, 2000, size=64)]).astype(np.float64)

    # Exact chi-square(df=n)/n sampling of mean(x^2) when x ~ N(0, sqrt(mu))
    m0 = mu_base * rng.chisquare(df=c0[:, None], size=(E, D)) / c0[:, None]
    m1 = mu * rng.chisquare(df=c1[:, None], size=(E, D)) / c1[:, None]

    cfg = EBFuseConfig(min_op_count=10.0, max_alpha=0.85, mode="eb", variance_scale=2.0)
    s_star, c_star, _ = fuse_expert_pair(m0 * c0[:, None], c0, m1 * c1[:, None], c1, cfg)
    m_star = s_star / c_star[:, None]

    mse_base = float(np.mean((m0 - mu) ** 2))
    mse_op = float(np.mean((m1 - mu) ** 2))
    mse_eb = float(np.mean((m_star - mu) ** 2))
    assert mse_eb < mse_base, f"Expected EB ({mse_eb:.5f}) < Base ({mse_base:.5f})"
    assert mse_eb < mse_op, f"Expected EB ({mse_eb:.5f}) < OP ({mse_op:.5f})"


def test_dense_layer_preserves_shape_and_blends() -> None:
    """1D Dense tensors (E=1) preserve exact shapes and smoothly approach dense_alpha."""
    D = 128
    m0 = np.ones(D, dtype=np.float32) * 2.0
    m1 = np.ones(D, dtype=np.float32) * 4.0
    c0 = np.array([196608.0], dtype=np.float32)
    c1 = np.array([65536.0], dtype=np.float32)
    cfg = EBFuseConfig(dense_alpha=0.50, min_op_count=50.0)
    s_star, c_star, alpha = fuse_expert_pair(m0 * c0, c0, m1 * c1, c1, cfg)
    assert s_star.shape == (D,)
    assert c_star.shape == (1,)
    assert abs(float(alpha[0]) - 0.50) < 0.002
    recovered = s_star / c_star[0]
    np.testing.assert_allclose(recovered, 3.0, rtol=1e-3)


def test_nonnegativity_and_zero_both_counts() -> None:
    """If both base and op have zero counts, output stays finite and zero without NaN."""
    s0 = np.zeros((4, 8), dtype=np.float32)
    c0 = np.array([0.0, 100.0, 0.0, 200.0], dtype=np.float32)
    s1 = np.zeros((4, 8), dtype=np.float32)
    c1 = np.array([0.0, 0.0, 100.0, 100.0], dtype=np.float32)
    s0[1] = 100.0
    s0[3] = 400.0
    s1[2] = 300.0
    s1[3] = 500.0
    s_star, c_star, alpha = fuse_expert_pair(s0, c0, s1, c1, EBFuseConfig())
    assert np.all(np.isfinite(s_star))
    assert np.all(np.isfinite(c_star))
    assert np.all(s_star >= 0.0)
    assert alpha[0] == 0.0 and alpha[1] == 0.0 and alpha[2] == 1.0
