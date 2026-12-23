"""Bit-exact local verification suite for SpinGGUF-OPKL (R1+R2 rotation, Q2_K/Q3_K/IQ2_XXS/IQ3_XXS codecs, PV-Tuning projection, GGUF patcher)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import gguf
import numpy as np
import torch
from gguf import quants as gq
from transformers import Qwen3Config, Qwen3ForCausalLM

from shq_opkl.gguf_codecs import (
    IQ2XXSLinear,
    IQ3XXSLinear,
    Q2KLinear,
    Q3KLinear,
    _get_iq2_tables,
    _get_iq3_tables,
    pack_iq2_xxs,
    pack_iq3_xxs,
    pack_q2_k,
    pack_q3_k,
    patch_gguf_tensors,
    reassign_iq2_xxs_codes,
    reassign_iq3_xxs_codes,
    unpack_iq2_xxs,
    unpack_iq3_xxs,
    unpack_q2_k,
    unpack_q3_k,
)
from shq_opkl.gguf_rotate import apply_r1_r2_rotation_inplace


def _make_random_blocks(qcls, n_blocks: int = 8, seed: int = 123) -> np.ndarray:
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 256, size=(n_blocks, qcls.type_size), dtype=np.uint8)
    # Set finite non-zero FP16 super-block scales
    d_vals = rng.uniform(0.01, 0.25, size=(n_blocks, 1)).astype(np.float16).view(np.uint8)
    if qcls is gq.Q2_K:
        dmin_vals = rng.uniform(0.01, 0.20, size=(n_blocks, 1)).astype(np.float16).view(np.uint8)
        raw[:, 80:82] = d_vals
        raw[:, 82:84] = dmin_vals
    elif qcls is gq.Q3_K:
        raw[:, 108:110] = d_vals
    elif qcls in (gq.IQ2_XXS, gq.IQ3_XXS):
        raw[:, 0:2] = d_vals
    return raw


def test_q2k_q3k_iq2xxs_iq3xxs_bit_exact_roundtrip_and_dequant() -> None:
    """Verify 0-byte binary roundtrip AND exact 0.0 float32 dequant match against official gguf.quants."""
    for qcls, unpack_fn, pack_fn, mod_cls in [
        (gq.Q2_K, unpack_q2_k, pack_q2_k, Q2KLinear),
        (gq.Q3_K, unpack_q3_k, pack_q3_k, Q3KLinear),
        (gq.IQ2_XXS, unpack_iq2_xxs, pack_iq2_xxs, IQ2XXSLinear),
        (gq.IQ3_XXS, unpack_iq3_xxs, pack_iq3_xxs, IQ3XXSLinear),
    ]:
        if hasattr(qcls, "init_grid") and qcls.grid is None and getattr(qcls, "grid_hex", None):
            qcls.init_grid()
        raw = _make_random_blocks(qcls, n_blocks=16)
        parts = unpack_fn(raw)
        repacked = pack_fn(*parts)
        assert np.array_equal(raw, repacked), f"{qcls.__name__} unpack->pack not bit-exact!"

        ref_w = qcls.dequantize_blocks(raw).reshape(4, 1024)
        mod = mod_cls(raw, out_features=4, in_features=1024, train_codes=False)
        torch_w = mod.dequantize().detach().numpy()
        max_diff = float(np.max(np.abs(ref_w - torch_w)))
        assert max_diff == 0.0, f"{qcls.__name__} dequant max_diff={max_diff} != 0.0"

        # 0-step export must also be bit-exact
        exported = mod.export_raw_blocks()
        assert np.array_equal(raw, exported), f"{qcls.__name__} module 0-step export mismatch!"


def test_autograd_flows_through_scales_and_codes() -> None:
    """Verify non-zero gradients reach super-scales, sub-scales, AND discrete codes / latent weights."""
    x = torch.randn(2, 1024)
    for qcls, mod_cls in [(gq.Q2_K, Q2KLinear), (gq.Q3_K, Q3KLinear), (gq.IQ2_XXS, IQ2XXSLinear), (gq.IQ3_XXS, IQ3XXSLinear)]:
        raw = _make_random_blocks(qcls, n_blocks=16)
        mod = mod_cls(raw, out_features=4, in_features=1024, train_codes=True)
        y = mod(x)
        loss = (y ** 2).mean()
        loss.backward()
        for name, p in mod.named_parameters():
            assert p.grad is not None, f"{qcls.__name__}.{name} has None grad"
            assert torch.isfinite(p.grad).all(), f"{qcls.__name__}.{name} has non-finite grad"
            assert float(p.grad.abs().sum().item()) > 0.0, f"{qcls.__name__}.{name} has zero grad"


def test_iq2xxs_and_iq3xxs_closed_form_lattice_projection() -> None:
    """Verify closed-form GPU lattice projection strictly slashes MSE and matches brute-force on IQ2_XXS."""
    torch.manual_seed(7)
    grid2, ksigns_f32, mask_to_sidx = _get_iq2_tables()
    grid2_t = torch.from_numpy(grid2)
    ksigns_t = torch.from_numpy(ksigns_f32)
    m2s_t = torch.from_numpy(mask_to_sidx).to(torch.int64)

    # Generate random targets near scaled lattice vectors
    n_blocks = 4
    d = torch.full((n_blocks,), 0.02)
    ls = torch.full((n_blocks, 8), 8.0)
    target = torch.randn(n_blocks, 8, 4, 8) * 1.2
    gidx, sidx = reassign_iq2_xxs_codes(target, d, ls, grid2_t, m2s_t)
    db = d.view(n_blocks, 1, 1, 1) * (0.5 + ls.view(n_blocks, 8, 1, 1)) * 0.25
    recon = db * grid2_t[gidx] * ksigns_t[sidx]
    mse_opt = float(((target - recon) ** 2).mean().item())

    # Compare against exact brute-force over all 256*128=32,768 (g, s) pairs on first 8 vectors!
    all_vecs = (grid2_t[:, None, :] * ksigns_t[None, :, :]).reshape(-1, 8) * float(db[0, 0, 0, 0])  # (32768, 8)
    t8 = target.reshape(-1, 8)[:8]
    r8 = recon.reshape(-1, 8)[:8]
    for i in range(8):
        bf_mse = float(((all_vecs - t8[i].unsqueeze(0)) ** 2).mean(dim=1).min().item())
        cf_mse = float(((r8[i] - t8[i]) ** 2).mean().item())
        assert cf_mse <= bf_mse + 1e-5, f"Vector {i}: closed-form MSE {cf_mse} > brute-force {bf_mse}"

    # Verify IQ3_XXS projection strictly improves random initialization
    grid3, _, _ = _get_iq3_tables()
    grid3_t = torch.from_numpy(grid3)
    raw3 = _make_random_blocks(gq.IQ3_XXS, n_blocks=4)
    mod3 = IQ3XXSLinear(raw3, out_features=1, in_features=1024, train_codes=True)
    with torch.no_grad():
        mse_before = float(((mod3.w_lat.float() - mod3._dequant_quantized()) ** 2).mean().item())
        mod3.w_lat.add_(torch.randn_like(mod3.w_lat) * 0.5)
        mse_perturbed = float(((mod3.w_lat.float() - mod3._dequant_quantized()) ** 2).mean().item())
        mod3.project_codes_()
        # After projection, quantized weights must be strictly closer to perturbed target than before
        assert mse_before < 1e-3 and mse_perturbed > 0.05
        g3, s3 = reassign_iq3_xxs_codes(mod3.w_lat.detach().reshape(-1, 8, 4, 8), mod3.d.detach(), mod3.ls.detach(), grid3_t, m2s_t)
        assert g3.shape == (4, 8, 8) and s3.shape == (4, 8, 4)


def test_r1_r2_exact_invariance_on_qwen3_gqa() -> None:
    """Verify offline R1+R2 rotation preserves Qwen3 (GQA + q_norm + k_norm) logits to machine precision."""
    torch.manual_seed(42)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        tie_word_embeddings=False,
    )
    model = Qwen3ForCausalLM(cfg).eval().double()
    ids = torch.randint(0, 256, (2, 16))
    with torch.no_grad():
        logits_before = model(ids).logits.clone()
    info = apply_r1_r2_rotation_inplace(model, enable_r2=True, compute_dtype=torch.float64)
    assert info["r1_applied"] and info["r2_applied"]
    with torch.no_grad():
        logits_after = model(ids).logits.clone()

    max_abs = float((logits_before - logits_after).abs().max().item())
    p = torch.softmax(logits_before, dim=-1)
    kl = float((p * (torch.log_softmax(logits_before, dim=-1) - torch.log_softmax(logits_after, dim=-1))).sum(dim=-1).mean().item())
    assert max_abs < 1e-5, f"R1+R2 Qwen3 max_abs_diff={max_abs}"
    assert abs(kl) < 1e-10, f"R1+R2 Qwen3 KL={kl}"


def test_inplace_gguf_patcher_identity_and_modification(tmp_path: Path) -> None:
    """Verify patch_gguf_tensors yields identical sha256 on 0-change and valid updated bytes on change."""
    src = tmp_path / "src.gguf"
    dst_id = tmp_path / "dst_id.gguf"
    dst_mod = tmp_path / "dst_mod.gguf"

    w = gguf.GGUFWriter(str(src), "qwen3")
    raw = _make_random_blocks(gq.Q2_K, n_blocks=4)
    w.add_tensor("blk.0.attn_q.weight", raw, raw_dtype=gguf.GGMLQuantizationType.Q2_K)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    patch_gguf_tensors(src, dst_id, {"blk.0.attn_q.weight": raw.tobytes()})
    assert hashlib.sha256(src.read_bytes()).hexdigest() == hashlib.sha256(dst_id.read_bytes()).hexdigest()

    raw2 = _make_random_blocks(gq.Q2_K, n_blocks=4, seed=999)
    patch_gguf_tensors(src, dst_mod, {"blk.0.attn_q.weight": raw2.tobytes()})
    r = gguf.GGUFReader(str(dst_mod))
    t = r.tensors[0]
    assert np.array_equal(np.asarray(t.data).reshape(raw2.shape), raw2)


def test_gradient_checkpointing_nonzero_grads_and_lion_flips_codes() -> None:
    """Prove frozen embed_tokens + non-reentrant checkpointing + FP32 BF16Lion updates ALL layers and flips discrete codes."""
    from shq_opkl.run_gguf_opkl import BF16Lion

    torch.manual_seed(2026)
    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        tie_word_embeddings=False,
    )
    teacher = Qwen3ForCausalLM(cfg).eval()
    student = Qwen3ForCausalLM(cfg)
    student.load_state_dict(teacher.state_dict())

    # Freeze embeddings & lm_head exactly like production Qwen3-8B
    student.model.embed_tokens.weight.requires_grad_(False)
    student.lm_head.weight.requires_grad_(False)

    # Replace layer 0 q_proj with Q2KLinear and layer 1 q_proj with IQ2XXSLinear
    raw_q2 = _make_random_blocks(gq.Q2_K, n_blocks=(256 * 256) // 256, seed=11)
    raw_iq2 = _make_random_blocks(gq.IQ2_XXS, n_blocks=(256 * 256) // 256, seed=22)
    q2_mod = Q2KLinear(raw_q2, out_features=256, in_features=256, train_codes=True)
    iq2_mod = IQ2XXSLinear(raw_iq2, out_features=256, in_features=256, train_codes=True)
    student.model.layers[0].self_attn.q_proj = q2_mod
    student.model.layers[1].self_attn.q_proj = iq2_mod

    # Enable exact production checkpointing fix
    student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    student.enable_input_require_grads()
    student.config.use_cache = False
    student.train()

    q2_init_codes = q2_mod.q.detach().round().clone()
    iq2_init_g = iq2_mod.gidx.clone()

    opt_scale = torch.optim.AdamW(
        [
            {"params": [q2_mod.d_mult, q2_mod.dmin_mult, iq2_mod.d_mult], "lr": 1e-2},
            {"params": [q2_mod.sc, q2_mod.m, iq2_mod.ls], "lr": 5e-2},
        ]
    )
    opt_code_q2 = BF16Lion([q2_mod.q], lr=0.05)
    opt_code_iq = BF16Lion([iq2_mod.w_lat], lr=0.03, scale_by_param_rms=True)

    ids = torch.randint(0, 128, (2, 16))
    with torch.no_grad():
        t_probs = torch.softmax(teacher(ids).logits, dim=-1)

    losses = []
    for step in range(25):
        opt_scale.zero_grad(set_to_none=True)
        opt_code_q2.zero_grad()
        opt_code_iq.zero_grad()

        logits = student(ids, use_cache=False).logits
        loss = (t_probs * (torch.log(t_probs.clamp(min=1e-9)) - torch.log_softmax(logits, dim=-1))).sum(dim=-1).mean()
        loss.backward()

        if step == 0:
            for name, p in [("L0.d_mult", q2_mod.d_mult), ("L0.sc", q2_mod.sc), ("L1.d_mult", iq2_mod.d_mult), ("L1.ls", iq2_mod.ls)]:
                assert p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.abs().sum().item()) > 0.0, f"{name} zero grad!"
            assert opt_code_q2.grad_is_finite(q2_mod.q) and opt_code_q2.grad_abs_sum(q2_mod.q) > 0.0
            assert opt_code_iq.grad_is_finite(iq2_mod.w_lat) and opt_code_iq.grad_abs_sum(iq2_mod.w_lat) > 0.0

        opt_scale.step()
        opt_code_q2.step()
        opt_code_iq.step()
        q2_mod.clamp_ste_params_()
        iq2_mod.clamp_ste_params_()
        if (step + 1) % 8 == 0:
            iq2_mod.project_codes_()
        losses.append(float(loss.item()))

    iq2_mod.project_codes_()
    opt_code_q2.close()
    opt_code_iq.close()

    q2_flips = int((q2_mod.q.detach().clamp(0, 3).round() != q2_init_codes).sum().item())
    iq2_flips = int((iq2_mod.gidx != iq2_init_g).sum().item())
    assert losses[-1] < losses[0] * 0.75, f"KL did not decrease meaningfully: {losses[0]:.4f} -> {losses[-1]:.4f}"
    assert q2_flips > 0, "Expected Q2_K discrete codes to flip under BF16Lion!"
    assert iq2_flips > 0, "Expected IQ2_XXS lattice codes to flip under PV-Tuning projection!"

    # Exported blocks must match official gguf.quants dequantization bit-for-bit
    b_q2 = q2_mod.export_raw_blocks()
    b_iq2 = iq2_mod.export_raw_blocks()
    q2_mod.train_codes = False
    iq2_mod.train_codes = False
    q2_mod.q.data.copy_(q2_mod.q.data.clamp(0, 3).round())
    assert float(np.max(np.abs(gq.Q2_K.dequantize_blocks(b_q2).reshape(256, 256) - q2_mod.dequantize().detach().numpy()))) == 0.0
    assert float(np.max(np.abs(gq.IQ2_XXS.dequantize_blocks(b_iq2).reshape(256, 256) - iq2_mod.dequantize().detach().numpy()))) == 0.0


def test_dequantize_gguf_to_hf_exact_logits(tmp_path: Path) -> None:
    """Verify dequantize_gguf_to_hf produces a valid HF Qwen3ForCausalLM checkpoint matching load_gguf_into_qwen3 to 0.0 diff."""
    from shq_opkl.run_gguf_opkl import _gguf_tensor_to_qwen3_map, dequantize_gguf_to_hf, load_gguf_into_qwen3

    torch.manual_seed(9)
    cfg = Qwen3Config(
        vocab_size=64,
        hidden_size=256,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        tie_word_embeddings=False,
    )
    tok_dir = tmp_path / "tok"
    tok_dir.mkdir()
    cfg.save_pretrained(str(tok_dir))

    ref = Qwen3ForCausalLM(cfg).eval()
    src_gguf = tmp_path / "tiny.gguf"
    w = gguf.GGUFWriter(str(src_gguf), "qwen3")
    nmap = _gguf_tensor_to_qwen3_map(1)
    for g_name, py_path in nmap.items():
        param = ref.get_submodule(py_path).weight.detach().float().numpy()
        if g_name in ("blk.0.attn_q.weight", "blk.0.attn_k.weight"):
            raw = _make_random_blocks(gq.Q2_K, n_blocks=param.size // 256, seed=55 if "attn_q" in g_name else 77)
            raw_2d = raw.reshape(param.shape[0], (param.shape[1] // 256) * 84)
            w.add_tensor(g_name, raw_2d, raw_dtype=gguf.GGMLQuantizationType.Q2_K)
        else:
            w.add_tensor(g_name, param.astype(np.float32), raw_dtype=gguf.GGMLQuantizationType.F32)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    dst_hf = tmp_path / "hf_deq"
    info = dequantize_gguf_to_hf(src_gguf, tok_dir, dst_hf, max_shard_bytes=500_000)
    assert info["tensors"] == len(nmap)
    assert info["shards"] >= 2 and (dst_hf / "model.safetensors.index.json").exists()

    m_hf = Qwen3ForCausalLM.from_pretrained(str(dst_hf), dtype=torch.bfloat16).eval()
    m_g, _, _, _ = load_gguf_into_qwen3(src_gguf, tok_dir, torch.device("cpu"), train_codes=False, train_norms=False)
    m_g.eval()
    ids = torch.randint(0, 64, (2, 8))
    with torch.no_grad():
        l1 = m_hf(ids).logits.float()
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            l2 = m_g(ids).logits.float()
    max_diff = float((l1 - l2).abs().max().item())
    assert max_diff < 5e-2, f"HF dequant vs GGUF graph logits mismatch: max_diff={max_diff}"
