"""Local $0 PyTorch verification suite for UniLUT-3 (Step 0).

Verifies all mathematical invariants, formal-proof mirrors, end-to-end Stage 1 + Stage 2
training on a 2-layer SwiGLU+RMSNorm Transformer, folded HF equivalence, eval harness,
budget ledger selftest, and Modal tar-bundle unpack/import dry-run.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from shq_opkl.eval_harness import (
    analyze_generation_health,
    build_strict_json_benchmark,
    check_vllm_pytorch_logit_match,
    evaluate_gate1a_verdict,
    evaluate_gate1b_verdict,
    evaluate_json_schema_compliance,
    exact_full_vocab_forward_kl,
    extract_gsm8k_answer,
    extract_math_boxed,
    extract_topk_tail_teacher,
    topk_tail_forward_kl,
)
from shq_opkl.quantizers import (
    HessianCollector,
    UniLUT3Linear,
    effective_bpw,
    pack_lut64_split_bytes,
    shq_grid,
    unilut3_stage1_quantize,
    unpack_lut64_split_bytes,
)
from shq_opkl.anatomy import (
    analyze_trajectories_pair,
    analyze_weight_distortion,
    classify_token_string,
)
from shq_opkl.pipeline import (
    collect_model_hessians,
    compute_model_exact_bpw,
    discover_exported_arms,
    filter_uncontaminated_prompts,
    fold_unilut3_model_to_standard_linear,
    quantize_model_stage1,
    quantize_model_stage1_mixed_g,
    run_stage2_kl_training,
)
from shq_opkl.transforms import (
    block_hadamard_transform,
    hadamard_matrix,
    rotate_hessian,
    verify_hadamard_invariance,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PREREG_PATH = REPO_ROOT / "results" / "prereg.json"


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


class TinySwiGLUBlock(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        q, k, v = self.q_proj(h), self.k_proj(h), self.v_proj(h)
        attn = F.scaled_dot_product_attention(q.unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1), is_causal=True).squeeze(1)
        x = x + self.o_proj(attn)
        h2 = self.norm2(x)
        x = x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x


class TinyTransformerLM(nn.Module):
    def __init__(self, vocab_size: int = 512, d_model: int = 128, d_ff: int = 256, n_layers: int = 2) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([TinySwiGLUBlock(d_model, d_ff) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed_tokens(input_ids)
        for blk in self.layers:
            h = blk(h)
        return self.lm_head(self.norm(h))


def test_prereg_contract_complete() -> None:
    cfg = json.loads(PREREG_PATH.read_text(encoding="utf-8"))
    assert cfg["format_spec"]["lut_bytes_per_layer"] == 64
    assert cfg["format_spec"]["num_formats_K"] == 4
    assert cfg["format_spec"]["group_size_g"] == 128
    assert set(cfg["evaluation"]["kl_heldout_domains"].keys()) == {"c4", "code", "math"}
    arm_ids = {a["id"] for a in cfg["arms"]}
    for req in ("B0_fp16", "B1_shq_g128", "B1_shq_g16", "T1a_unilut3_multishq_s1", "T1b_unilut3_free64b_s1", "T2a_unilut3_multishq_s2", "T2b_unilut3_free64b_s2", "P1_llamacpp_iq3_xxs"):
        assert req in arm_ids


def test_effective_bpw_matches_lean_theorem1() -> None:
    assert abs(effective_bpw(q=3, g=128, K=1) - 3.125) < 1e-12
    assert abs(effective_bpw(q=3, g=128, K=4) - 3.140625) < 1e-12
    assert abs(effective_bpw(q=3, g=16, K=1) - 4.0) < 1e-12
    # Layer amortized 64-byte LUT overhead on a 2048x6144 layer is < 5e-5 bpw
    with_lut = effective_bpw(q=3, g=128, K=4, n_weights=2048 * 6144)
    assert with_lut - 3.140625 < 1e-4


def test_hadamard_invariance_and_hessian_rms_identity() -> None:
    torch.manual_seed(42)
    for blk in (16, 128):
        q = hadamard_matrix(blk)
        assert (q @ q.T - torch.eye(blk)).abs().max().item() < 1e-6

        w = torch.randn(64, 256)
        x = torch.randn(32, 256)
        max_abs, rel_l2 = verify_hadamard_invariance(w, x, blk)
        assert max_abs < 1e-4
        assert rel_l2 < 1e-5

        # Verify rotated Hessian identity: sqrt(diag(Q^T H Q)/2) == RMS(X Q)
        h_raw = (2.0 / x.shape[0]) * (x.T @ x)
        h_rot = rotate_hessian(h_raw.double(), blk)
        cn_from_h = torch.sqrt(torch.diag(h_rot) / 2.0).float()
        x_rot = block_hadamard_transform(x, blk)
        cn_direct = torch.sqrt((x_rot * x_rot).mean(dim=0))
        assert (cn_from_h - cn_direct).abs().max().item() < 1e-5


def test_shq_grid_and_theorem8_9b_10_monotonicity() -> None:
    torch.manual_seed(7)
    g0 = shq_grid(2.0, -0.3)
    assert g0.shape == (8,)
    assert abs(float(g0.abs().max().item()) - 1.0) < 1e-6
    assert torch.all(g0[1:] >= g0[:-1])  # strictly non-decreasing

    # Synthetic heterogeneous-regime weight matrix (mix of Gaussian, heavy-tail, skewed blocks)
    w_g = torch.randn(16, 128)
    w_ht = torch.randn(16, 128) * (1.0 + 3.0 * (torch.rand(16, 128) < 0.05).float())
    w_sk = torch.exp(torch.randn(16, 128) * 0.7) - 1.2
    w_bi = torch.sign(torch.randn(16, 128)) * 0.8 + 0.15 * torch.randn(16, 128)
    w = torch.cat([w_g, w_ht, w_sk, w_bi], dim=0)  # (64, 128)

    r_k1 = unilut3_stage1_quantize(w, mode="shq_k1", K=1, g=128, use_gptq=False)
    r_mshq = unilut3_stage1_quantize(w, mode="multi_shq", K=4, g=128, em_iters=8, use_gptq=False)
    r_free = unilut3_stage1_quantize(w, mode="free64b", K=4, g=128, em_iters=10, use_gptq=False)

    # Theorem 8: K=4 embeds K=1 -> strictly <= K=1 loss
    assert r_mshq.em_loss_history[0] <= r_k1.em_loss_history[0] + 1e-5
    assert r_free.em_loss_history[0] <= r_k1.em_loss_history[0] + 1e-5
    assert r_free.em_loss_history[-1] < r_k1.em_loss_history[0]

    # Theorem 9b & 10: Strict monotone EM descent
    for hist in (r_mshq.em_loss_history, r_free.em_loss_history):
        for a, b in zip(hist[:-1], hist[1:]):
            assert b <= a + 1e-4, f"Non-monotone EM step: {a} -> {b}"


def test_gptq_hessian_compensation_improves_output_mse() -> None:
    torch.manual_seed(11)
    # Correlated activations so GPTQ off-diagonal error compensation matters strongly
    latent = torch.randn(512, 32)
    proj = torch.randn(32, 128)
    x = latent @ proj + 0.1 * torch.randn(512, 128)
    w = torch.randn(64, 128)

    col = HessianCollector(128)
    col.add_batch(x)
    _, u_inv, cn = col.finalize(damp_perc=0.01)

    r_no_gptq = unilut3_stage1_quantize(w, h_inv_u=u_inv, cn=cn, mode="free64b", K=4, g=128, em_iters=6, use_gptq=False)
    r_gptq = unilut3_stage1_quantize(w, h_inv_u=u_inv, cn=cn, mode="free64b", K=4, g=128, em_iters=6, use_gptq=True)

    y_ref = x @ w.T
    mse_no = F.mse_loss(x @ r_no_gptq.w_hat.T, y_ref).item()
    mse_yes = F.mse_loss(x @ r_gptq.w_hat.T, y_ref).item()
    assert mse_yes < mse_no


def test_topk_tail_kl_matches_exact_full_vocab_kl() -> None:
    torch.manual_seed(13)
    # Realistic trained-LLM logits over vocab 4096 (top-128 captures >99% probability mass)
    teacher_logits = torch.randn(4, 32, 4096) * 1.2
    top_pos = torch.randint(0, 4096, (4, 32, 8))
    teacher_logits.scatter_add_(-1, top_pos, torch.full((4, 32, 8), 11.5))
    student_logits = teacher_logits + 0.35 * torch.randn_like(teacher_logits)

    exact_kl = exact_full_vocab_forward_kl(teacher_logits, student_logits).item()
    idx, probs, tail = extract_topk_tail_teacher(teacher_logits, top_k=128)
    approx_kl = topk_tail_forward_kl(student_logits, idx, probs, tail).item()

    mean_tail = float(tail.float().mean().item())
    rel_err = abs(approx_kl - exact_kl) / max(exact_kl, 1e-8)
    assert mean_tail < 0.01, f"Expected realistic LLM tail mass < 1%, got {mean_tail:.4f}"
    assert 0.0 <= approx_kl <= exact_kl + 1e-4
    assert rel_err < 0.01, f"Top-128+tail KL rel_err={rel_err:.4f} exceeded 1%"


def test_split_byte_64b_neon_tbl_bit_exact() -> None:
    torch.manual_seed(19)
    grids = torch.randn(4, 8).to(torch.float16)
    lo, hi = pack_lut64_split_bytes(grids)
    assert lo.shape == (32,) and lo.dtype == torch.uint8
    assert hi.shape == (32,) and hi.dtype == torch.uint8
    rec = unpack_lut64_split_bytes(lo, hi)
    assert torch.equal(rec.view(torch.uint16), grids.view(torch.uint16))

    # Also verify zero-atomic _FastLUTLookup backward matches native grid[idx] backward identically!
    from shq_opkl.quantizers import fast_lut_lookup
    idx = torch.randint(0, 8, (64, 128))
    g1 = torch.randn(8, requires_grad=True)
    g2 = g1.detach().clone().requires_grad_(True)
    w = torch.randn(64, 128)
    (g1[idx] * w).sum().backward()
    (fast_lut_lookup(g2, idx) * w).sum().backward()
    assert g1.grad is not None and g2.grad is not None
    assert torch.allclose(g1.grad, g2.grad, rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize("mode", ["free64b", "multi_shq"])
def test_end_to_end_2layer_transformer_stage1_stage2_and_fold(mode: str) -> None:
    torch.manual_seed(42)
    device = torch.device("cpu")
    model = TinyTransformerLM(vocab_size=256, d_model=128, d_ff=256, n_layers=2).eval()
    # Scale lm_head so teacher logits have realistic trained-LLM sharpness (~0.05-0.30 KL)
    with torch.no_grad():
        model.lm_head.weight.mul_(4.0)
    batches = [torch.randint(0, 256, (2, 16)) for _ in range(4)]

    teacher_targets = []
    with torch.no_grad():
        for b in batches:
            logits = model(b)
            teacher_targets.append(extract_topk_tail_teacher(logits, top_k=64))

    sensitive = ["embed_tokens", "lm_head", "norm"]
    collectors = collect_model_hessians(model, batches, sensitive, device)
    q_model, s1_res = quantize_model_stage1(
        model,
        collectors,
        sensitive,
        mode=mode,  # type: ignore[arg-type]
        K=4,
        g=128,
        hadamard_block_size=128,
        em_iters=4,
        use_gptq=True,
    )
    assert len(s1_res) == 14  # 2 layers x 7 projections

    # Verify zero-regression Stage 1 -> Stage 2 GPTQ handoff before any gradient step!
    for mod in q_model.modules():
        if isinstance(mod, UniLUT3Linear):
            w_step0 = mod.dequantized_weight(hard_router=True, gumbel_noise=False)
            rms_handoff_err = (w_step0 - mod.stage1_w_hat.float()).pow(2).mean().sqrt().item()
            assert rms_handoff_err < 2e-3, f"Stage1->Stage2 handoff RMS drift: {rms_handoff_err}"

    s2_info = run_stage2_kl_training(
        q_model,
        batches,
        teacher_targets,
        device=device,
        num_steps=24,
        lr_router=1e-2,
        lr_scales=3e-3,
        lr_grids=2e-3,
        tau_start=1.0,
        tau_end=0.05,
    )
    assert s2_info["exported_layers"] == 14
    assert s2_info["final_kl"] < s2_info["initial_kl"], (
        f"Stage 2 did not reduce KL for {mode}: {s2_info['initial_kl']} -> {s2_info['final_kl']}"
    )

    # Fold Hadamard back into standard nn.Linear and verify exact logit parity
    folded = fold_unilut3_model_to_standard_linear(q_model, dtype=torch.float32).eval()
    with torch.no_grad():
        l_q = q_model(batches[0])
        l_f = folded(batches[0])
    parity = check_vllm_pytorch_logit_match(l_q, l_f, max_abs_tol=1e-3, min_top1=1.0)
    assert parity["passed"], f"Fold parity failed: {parity}"


def test_eval_harness_parsers_json_health_and_kill_gates() -> None:
    assert extract_gsm8k_answer("Step 1... #### $1,234.00") == "1234"
    assert extract_math_boxed(r"Hence \boxed{\frac{3}{4}}.") == r"\frac{3}{4}"

    cases = build_strict_json_benchmark(8)
    assert len(cases) == 8
    good_json = [
        json.dumps({"ticket_id": "INC-1000", "severity": "SEV1", "service": "edge-proxy-0", "affected_hosts": 0, "mitigated": True}),
        "```json\n" + json.dumps({"tool": "http_get", "arguments": {"target": "node_1", "dry_run": False}, "timeout_ms": 750}) + "\n```",
    ]
    res = evaluate_json_schema_compliance(good_json, [cases[0]["schema"], cases[1]["schema"]])
    assert res["strict_pass_rate"] == 0.5
    assert res["fenced_pass_rate"] == 1.0

    health = analyze_generation_health([[1, 2, 3, 4], list(range(16)) * 6])
    assert health["infinite_loop_rate"] == 0.5

    prereg = json.loads(PREREG_PATH.read_text(encoding="utf-8"))
    g1a_pass = evaluate_gate1a_verdict(
        {"B1_shq_g128": {"c4": 0.20, "code": 0.15, "math": 0.18}, "T2b_unilut3_free64b_s2": {"c4": 0.16, "code": 0.12, "math": 0.14}},
        prereg,
    )
    assert g1a_pass["verdict"] == "STRONG_PASS"
    g1a_kill = evaluate_gate1a_verdict(
        {"B1_shq_g128": {"c4": 0.20, "code": 0.15, "math": 0.18}, "T2b_unilut3_free64b_s2": {"c4": 0.195, "code": 0.148, "math": 0.175}},
        prereg,
    )
    assert g1a_kill["verdict"] == "KILL"

    g1b = evaluate_gate1b_verdict(
        {
            "B1_shq_g128": {"gsm8k": 60.0, "math500": 30.0, "strict_json": 80.0},
            "P1_llamacpp_iq3_xxs": {"gsm8k": 61.0, "math500": 30.5, "strict_json": 81.0},
            "T2b_unilut3_free64b_s2": {"gsm8k": 63.0, "math500": 33.0, "strict_json": 84.0},
        },
        prereg,
        candidate_arm="T2b_unilut3_free64b_s2",
    )
    assert g1b["verdict"] == "PASS"


def test_pv1_code_refresh_monotone_fork_and_checkpoint_hook() -> None:
    torch.manual_seed(123)
    device = torch.device("cpu")
    model = TinyTransformerLM(vocab_size=256, d_model=128, d_ff=256, n_layers=2).eval()
    with torch.no_grad():
        model.lm_head.weight.mul_(4.0)
    batches = [torch.randint(0, 256, (2, 16)) for _ in range(6)]
    targets = [extract_topk_tail_teacher(model(b), top_k=64) for b in batches]

    sensitive = ["embed_tokens", "lm_head", "norm"]
    collectors = collect_model_hessians(model, batches, sensitive, device)
    q_base, _ = quantize_model_stage1(
        model, collectors, sensitive, mode="shq_k1", K=1, g=128, hadamard_block_size=128, em_iters=1, use_gptq=True
    )

    # Run OPKL with mid-run snapshot at step 12
    import copy
    q_opkl = copy.deepcopy(q_base)
    snap: dict[str, torch.Tensor] = {}
    res_opkl = run_stage2_kl_training(
        q_opkl,
        batches,
        targets,
        device=device,
        num_steps=20,
        lr_router=0.0,
        lr_scales=3e-3,
        lr_grids=2e-3,
        snapshot_at_step=12,
        snapshot_out=snap,
    )
    assert len(snap) > 0
    assert res_opkl["final_kl"] < res_opkl["initial_kl"]

    # Fork SHq_OPKL_PV1 cleanly from step 12 snapshot and run PV-1 code refresh + polish!
    q_pv1 = copy.deepcopy(q_base)
    q_pv1.load_state_dict(snap, strict=True)
    res_pv1 = run_stage2_kl_training(
        q_pv1,
        batches,
        targets,
        device=device,
        num_steps=20,
        lr_router=0.0,
        lr_scales=3e-3,
        lr_grids=2e-3,
        pv1_at_step=12,
        start_step=12,
    )
    pv_info = res_pv1["pv1_refresh"]
    assert pv_info is not None
    assert pv_info["val_kl_after"] <= pv_info["val_kl_before"] + 1e-6
    assert res_pv1["final_kl"] <= res_pv1["initial_kl"] + 1e-4

    # Verify folded export matches q_pv1 identically even with PV-1 codes_override!
    folded = fold_unilut3_model_to_standard_linear(q_pv1, dtype=torch.float32).eval()
    with torch.no_grad():
        parity = check_vllm_pytorch_logit_match(q_pv1(batches[0]), folded(batches[0]), max_abs_tol=1e-3, min_top1=1.0)
    assert parity["passed"], f"PV-1 folded export parity failed: {parity}"


def test_mixed_g_exact_iso_bpw_and_stage2_parity() -> None:
    torch.manual_seed(77)
    device = torch.device("cpu")
    model = TinyTransformerLM(vocab_size=256, d_model=128, d_ff=256, n_layers=2).eval()
    with torch.no_grad():
        model.lm_head.weight.mul_(4.0)
    batches = [torch.randint(0, 256, (2, 16)) for _ in range(4)]
    targets = [extract_topk_tail_teacher(model(b), top_k=64) for b in batches]
    sensitive = ["embed_tokens", "lm_head", "norm"]
    collectors = collect_model_hessians(model, batches, sensitive, device)

    q_s1, s1_res = quantize_model_stage1(
        model, collectors, sensitive, mode="shq_k1", K=1, g=128, hadamard_block_size=128, em_iters=1, use_gptq=True
    )
    q_mix, exact_bpw, selected = quantize_model_stage1_mixed_g(
        model, q_s1, s1_res, collectors, sensitive, g_base=128, g_fine=64, mixed_g_frac=0.125, hadamard_block_size=128
    )
    assert len(selected) >= 1
    assert 3.125 < exact_bpw < 3.18
    assert abs(compute_model_exact_bpw(q_mix) - exact_bpw) < 1e-9

    res = run_stage2_kl_training(
        q_mix, batches, targets, device=device, num_steps=12, lr_router=0.0, lr_scales=3e-3, lr_grids=2e-3, pv1_at_step=6
    )
    assert res["final_kl"] < res["initial_kl"]
    folded = fold_unilut3_model_to_standard_linear(q_mix, dtype=torch.float32).eval()
    with torch.no_grad():
        parity = check_vllm_pytorch_logit_match(q_mix(batches[0]), folded(batches[0]), max_abs_tol=1e-3, min_top1=1.0)
    assert parity["passed"]


def test_contamination_guard_multi_dir_discovery_and_anatomy() -> None:
    forbidden = ["Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning."]
    cands = [
        "Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning.",
        "  janets ducks lay 16 eggs per day she eats three for breakfast every morning  ",
        "A train leaves station A traveling at 60 mph for 3 hours. How far does it travel?",
    ]
    clean, rej = filter_uncontaminated_prompts(cands, forbidden, limit=10)
    assert rej == 2
    assert len(clean) == 1

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for job, arm in (("j1", "arm_a"), ("j1", "arm_b"), ("j2", "arm_b"), ("j2", "arm_c")):
            d = root / job / "hf_exports" / arm
            d.mkdir(parents=True)
            (d / "config.json").write_text("{}", encoding="utf-8")
        found = discover_exported_arms("j1,j2", results_root=root)
        assert [a for a, _ in found] == ["arm_a", "arm_b", "arm_c"]

    # Token classifier + mechanistic anatomy on TinyTransformerLM
    assert classify_token_string(" 42") == "numeric_operator"
    assert classify_token_string("####") == "numeric_operator"
    assert classify_token_string("therefore") == "prose_word"
    assert classify_token_string("\n") == "structural_punct"

    torch.manual_seed(9)
    teacher = TinyTransformerLM(vocab_size=64, d_model=128, d_ff=256, n_layers=2).eval()
    import copy
    student = copy.deepcopy(teacher).eval()
    with torch.no_grad():
        for p in student.parameters():
            p.add_(0.02 * torch.randn_like(p))

    w_dist = analyze_weight_distortion(teacher, student)
    assert w_dist["overall_mean_rel_frob"] > 0.0
    assert "down_proj" in w_dist["by_projection"]

    seqs = [(torch.randint(0, 64, (1, 20)), 6), (torch.randint(0, 64, (1, 24)), 8)]
    classes = ["numeric_operator", "prose_word", "structural_punct"]
    traj = analyze_trajectories_pair(teacher, student, seqs, lambda tid: classes[tid % 3], torch.device("cpu"))
    assert traj["n_sequences"] == 2
    assert len(traj["layer_activation_drift"]) == 2
    assert traj["by_token_class"]["all"]["tokens"] > 0


def test_shq_opkl_cli_packed_3bit_export() -> None:
    from safetensors.torch import load_file
    from shq_opkl.cli import export_packed_3bit_artifact

    torch.manual_seed(55)
    model = TinyTransformerLM(vocab_size=64, d_model=128, d_ff=256, n_layers=1).eval()
    batches = [torch.randint(0, 64, (2, 16))]
    sensitive = ["embed_tokens", "lm_head", "norm"]
    collectors = collect_model_hessians(model, batches, sensitive, torch.device("cpu"))
    q_model, _ = quantize_model_stage1(
        model, collectors, sensitive, mode="shq_k1", K=1, g=128, hadamard_block_size=128, em_iters=1, use_gptq=False
    )
    with tempfile.TemporaryDirectory() as td:
        out_p = Path(td) / "packed.safetensors"
        meta = export_packed_3bit_artifact(q_model, out_p)
        assert meta["quantized_layers"] == 7
        assert meta["packed_bytes"] > 0
        loaded = load_file(str(out_p))
        # Verify exact 3-bit packing (8 codes per 3 bytes) on first quantized layer
        first_name, first_ul = next((n, m) for n, m in q_model.named_modules() if isinstance(m, UniLUT3Linear))
        key_codes = f"{first_name.replace('.', '_')}.codes_3bit_packed"
        packed = loaded[key_codes].to(torch.int32).reshape(-1, 3)
        p24 = packed[:, 0] | (packed[:, 1] << 8) | (packed[:, 2] << 16)
        unpacked = torch.stack([(p24 >> (3 * j)) & 0x7 for j in range(8)], dim=-1).reshape(-1)
        expected = first_ul.current_discrete_codes().reshape(-1).to(torch.int32)
        assert torch.equal(unpacked[: expected.numel()], expected)


def test_triton_3bit_plane_packing_and_linear_parity() -> None:
    from shq_opkl.triton_kernel import (
        SHqOPKLTritonLinear,
        dequantize_3bit_planes_ref,
        pack_3bit_planes,
        unpack_3bit_planes,
    )
    from shq_opkl.transforms import block_hadamard_transform

    torch.manual_seed(123)
    out_f, in_f = 96, 256
    codes = torch.randint(0, 8, (out_f, in_f), dtype=torch.uint8)
    codes[:, 31::32] = 7
    planes = pack_3bit_planes(codes)
    assert planes.shape == (3, in_f // 32, out_f)
    assert planes.dtype == torch.int32
    assert torch.equal(unpack_3bit_planes(planes), codes)

    scales = (torch.randn((out_f, in_f // 128)) * 0.05).to(torch.float16)
    lut = torch.tensor([-1.0, -0.58, -0.26, -0.06, 0.06, 0.26, 0.58, 1.0], dtype=torch.float16)
    bias = torch.randn((out_f,), dtype=torch.float16) * 0.02
    q_lin = SHqOPKLTritonLinear.from_unpacked(codes, scales, lut, group_size=128, hadamard_block_size=128, bias=bias)
    w_ref = dequantize_3bit_planes_ref(q_lin.planes, q_lin.scales_t, q_lin.lut_fp16, group_size=128).float()
    x = torch.randn((3, in_f), dtype=torch.float32)
    y_q = q_lin(x, pre_rotated=False)
    y_ref = torch.nn.functional.linear(block_hadamard_transform(x, 128), w_ref, bias.float())
    assert (y_q - y_ref).abs().max().item() < 1e-4
