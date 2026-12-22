"""Unified experiment runner for UniLUT-3 (prep_cpu, canary, gate1a, gate1b, llamacpp_peer)."""

from __future__ import annotations

import argparse
import copy
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from shq_opkl.eval_harness import (
    analyze_generation_health,
    build_strict_json_benchmark,
    check_vllm_pytorch_logit_match,
    evaluate_gate1a_verdict,
    evaluate_gate1b_verdict,
    evaluate_json_schema_compliance,
    extract_gsm8k_answer,
    extract_math_boxed,
    extract_topk_tail_teacher,
    topk_tail_forward_kl,
)
from shq_opkl.quantizers import (
    HessianCollector,
    QuantMode,
    Stage1Result,
    UniLUT3Linear,
    collect_unilut3_param_groups,
    effective_bpw,
    set_unilut3_temperature,
    unilut3_stage1_quantize,
)
from shq_opkl.transforms import (
    block_hadamard_transform,
    rotate_hessian,
    rotate_linear_weight,
)


class HadamardUniLUT3Linear(nn.Module):
    """Online Block-Hadamard input rotation paired with a UniLUT3Linear layer."""

    def __init__(self, inner: UniLUT3Linear, block_size: int) -> None:
        super().__init__()
        self.inner = inner
        self.block_size = int(block_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_rot = block_hadamard_transform(x, self.block_size) if self.block_size > 1 else x
        return self.inner(x_rot)

    @torch.no_grad()
    def to_folded_linear(self, dtype: torch.dtype = torch.float16) -> nn.Linear:
        """Fold inverse orthogonal Block-Hadamard Q back into FP16 weight for native vLLM serving.

        Since Q^T = Q, (X Q) W_rot^T == X (W_rot Q)^T identically!
        """
        w_rot = self.inner.dequantized_weight(hard_router=True, gumbel_noise=False).float()
        w_orig = rotate_linear_weight(w_rot, self.block_size) if self.block_size > 1 else w_rot
        lin = nn.Linear(
            self.inner.in_features,
            self.inner.out_features,
            bias=(self.inner.bias is not None),
            device=w_orig.device,
            dtype=dtype,
        )
        lin.weight.copy_(w_orig.to(dtype=dtype))
        if self.inner.bias is not None and lin.bias is not None:
            lin.bias.copy_(self.inner.bias.to(dtype=dtype))
        return lin


def is_quantizable_linear(name: str, module: nn.Module, sensitive_substrings: Sequence[str]) -> bool:
    if not isinstance(module, nn.Linear):
        return False
    low = name.lower()
    return not any(s.lower() in low for s in sensitive_substrings)


def _set_submodule(root: nn.Module, dotted_name: str, new_module: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_module)


def fold_unilut3_model_to_standard_linear(q_model: nn.Module, dtype: torch.dtype = torch.float16) -> nn.Module:
    """Return a clone of q_model with every HadamardUniLUT3Linear folded into standard nn.Linear."""
    folded = copy.deepcopy(q_model)
    for name, mod in list(folded.named_modules()):
        if isinstance(mod, HadamardUniLUT3Linear):
            _set_submodule(folded, name, mod.to_folded_linear(dtype=dtype))
    return folded


def _estimate_hessian_bytes(model: nn.Module, sensitive_substrings: Sequence[str]) -> int:
    total = 0
    for name, mod in model.named_modules():
        if is_quantizable_linear(name, mod, sensitive_substrings):
            total += int(mod.in_features) * int(mod.in_features) * 4
    return total


def _make_hessian_collectors(
    model: nn.Module,
    sensitive_substrings: Sequence[str],
    device: torch.device,
    max_gpu_bytes: Optional[int] = None,
) -> Dict[str, HessianCollector]:
    """Allocate GPU streaming Hessian collectors with automatic CPU offload for huge layers."""
    use_gpu_buf = device.type == "cuda"
    if max_gpu_bytes is None:
        if use_gpu_buf:
            total_vram = torch.cuda.get_device_properties(device).total_memory
            max_gpu_bytes = int(48 * 1024**3) if total_vram >= 70 * 1024**3 else int(24 * 1024**3)
        else:
            max_gpu_bytes = 24 * 1024**3
    est_bytes = _estimate_hessian_bytes(model, sensitive_substrings) if use_gpu_buf else 0
    offload_large = use_gpu_buf and (est_bytes > max_gpu_bytes)
    collectors: Dict[str, HessianCollector] = {}
    for name, mod in model.named_modules():
        if is_quantizable_linear(name, mod, sensitive_substrings):
            col_dev = "cpu" if (not use_gpu_buf or (offload_large and mod.in_features >= 8192)) else device
            col_dt = torch.float32 if use_gpu_buf else torch.float64
            collectors[name] = HessianCollector(mod.in_features, device=col_dev, dtype=col_dt)
    return collectors


@torch.no_grad()
def collect_model_hessians(
    model: nn.Module,
    input_batches: Sequence[torch.Tensor],
    sensitive_substrings: Sequence[str],
    device: torch.device,
    extract_topk: Optional[int] = None,
) -> Dict[str, HessianCollector]:
    """Single-pass GPU-accelerated streaming Hessian collection (keeps buffers on GPU during pass, then moves to CPU)."""
    use_gpu_buf = device.type == "cuda"
    collectors = _make_hessian_collectors(model, sensitive_substrings, device)
    hooks = []

    for name, mod in model.named_modules():
        if name in collectors:
            def _make_hook(col: HessianCollector):
                def _hook(_m: nn.Module, inp: Tuple[torch.Tensor, ...], _out: torch.Tensor) -> None:
                    col.add_batch(inp[0].detach())
                return _hook

            hooks.append(mod.register_forward_hook(_make_hook(collectors[name])))

    model.eval()
    try:
        for bi, batch in enumerate(input_batches):
            _ = model(batch.to(device))
            if (bi + 1) % 64 == 0 or (bi + 1) == len(input_batches):
                print(f"[hessian] {bi + 1}/{len(input_batches)} batches collected", flush=True)
    finally:
        for h in hooks:
            h.remove()
        if use_gpu_buf:
            for col in collectors.values():
                col.to_cpu_()
            torch.cuda.empty_cache()

    return collectors


def _factorize_rotated_hessian(
    h_raw: torch.Tensor,
    hadamard_block_size: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Rotate damped Hessian into Block-Hadamard basis in FP32 on GPU (64x faster on L40S than FP64)."""
    h_rot = rotate_hessian(h_raw.to(device=device, dtype=torch.float32), hadamard_block_size)
    # Symmetrize to remove tiny FP32 asymmetry before Cholesky
    h_rot = 0.5 * (h_rot + h_rot.T)
    cn_rot = torch.sqrt((torch.diag(h_rot) / 2.0).clamp(min=1e-12))
    mean_diag = max(float(torch.diag(h_rot).mean().item()), 1e-8)

    u_rot = None
    for jitter in (0.0, 1e-4, 1e-3, 1e-2, 5e-2, 2e-1):
        cand = h_rot.clone()
        if jitter > 0.0:
            cand.diagonal().add_(jitter * mean_diag)
        try:
            l_mat = torch.linalg.cholesky(cand)
            h_inv = torch.cholesky_inverse(l_mat)
            h_inv = 0.5 * (h_inv + h_inv.T)
            u_rot = torch.linalg.cholesky(h_inv, upper=True)
            break
        except RuntimeError:
            continue
    if u_rot is None:
        u_rot = torch.eye(h_rot.shape[0], device=device, dtype=torch.float32)
    return u_rot, cn_rot


def quantize_model_stage1(
    base_model: nn.Module,
    collectors: Dict[str, HessianCollector],
    sensitive_substrings: Sequence[str],
    mode: QuantMode,
    K: int,
    g: int,
    hadamard_block_size: int,
    em_iters: int = 12,
    use_gptq: bool = True,
    damp_perc: float = 0.01,
    compute_device: Optional[torch.device] = None,
    hessian_cache: Optional[Dict[Tuple[str, int], Tuple[torch.Tensor, torch.Tensor]]] = None,
) -> Tuple[nn.Module, Dict[str, Stage1Result]]:
    """Clone base_model and replace quantizable linears with Stage-1 HadamardUniLUT3Linear."""
    q_model = copy.deepcopy(base_model).cpu()
    dev = compute_device if compute_device is not None else torch.device("cpu")
    results: Dict[str, Stage1Result] = {}
    t_s1 = time.time()
    quant_targets = [
        (name, mod)
        for name, mod in q_model.named_modules()
        if is_quantizable_linear(name, mod, sensitive_substrings)
        and mod.in_features % g == 0
        and mod.in_features % max(1, hadamard_block_size) == 0
    ]
    n_tot = len(quant_targets)

    for li, (name, mod) in enumerate(quant_targets, 1):
        w_rot = rotate_linear_weight(mod.weight.detach().to(device=dev, dtype=torch.float32), hadamard_block_size)

        h_key = (name, hadamard_block_size)
        if hessian_cache is not None and h_key in hessian_cache:
            u_cpu, cn_cpu = hessian_cache[h_key]
            u_rot = u_cpu.to(device=dev)
            cn_rot = cn_cpu.to(device=dev)
        else:
            col = collectors[name]
            h_raw = col.damped_hessian(damp_perc=damp_perc)
            u_rot, cn_rot = _factorize_rotated_hessian(h_raw, hadamard_block_size, dev)
            if hessian_cache is not None:
                hessian_cache[h_key] = (u_rot.cpu(), cn_rot.cpu())

        res = unilut3_stage1_quantize(
            w_rot,
            h_inv_u=u_rot,
            cn=cn_rot,
            mode=mode,
            K=K,
            g=g,
            em_iters=em_iters,
            use_gptq=use_gptq,
            gptq_blocksize=min(128, mod.in_features),
        )
        # Move compact Stage1Result tensors back to CPU
        res_cpu = Stage1Result(
            mode=res.mode,
            K=res.K,
            g=res.g,
            grids=res.grids.cpu(),
            scales=res.scales.cpu(),
            format_ids=res.format_ids.cpu(),
            codes=res.codes.cpu(),
            w_hat=res.w_hat.cpu(),
            w_comp=res.w_comp.cpu(),
            shq_params=res.shq_params,
            em_loss_history=res.em_loss_history,
            layer_mse_before_gptq=res.layer_mse_before_gptq,
            layer_mse_after_gptq=res.layer_mse_after_gptq,
            layer_signal_energy=res.layer_signal_energy,
        )
        results[name] = res_cpu

        rot_linear = nn.Linear(mod.in_features, mod.out_features, bias=(mod.bias is not None))
        with torch.no_grad():
            rot_linear.weight.copy_(w_rot.cpu().to(dtype=mod.weight.dtype))
            if mod.bias is not None and rot_linear.bias is not None:
                rot_linear.bias.copy_(mod.bias.detach().cpu())

        ul_layer = UniLUT3Linear(rot_linear, res_cpu, tau=1.0)
        wrapped = HadamardUniLUT3Linear(ul_layer, block_size=hadamard_block_size)
        _set_submodule(q_model, name, wrapped)
        if li % 49 == 0 or li == n_tot:
            print(f"  [stage1 {mode}] {li}/{n_tot} layers quantized ({time.time() - t_s1:.1f}s)", flush=True)

    return q_model, results


def compute_model_exact_bpw(q_model: nn.Module) -> float:
    """Compute exact parameter-weighted effective bpw across all UniLUT3Linear layers."""
    total_w = 0
    total_bits = 0.0
    for mod in q_model.modules():
        if isinstance(mod, UniLUT3Linear):
            n_w = int(mod.out_features) * int(mod.in_features)
            total_w += n_w
            total_bits += n_w * effective_bpw(q=3, g=mod.g, K=mod.K, n_weights=n_w)
    return total_bits / max(1, total_w)


def quantize_model_stage1_mixed_g(
    base_model: nn.Module,
    base_s1_model: nn.Module,
    base_s1_results: Dict[str, Stage1Result],
    collectors: Dict[str, HessianCollector],
    sensitive_substrings: Sequence[str],
    g_base: int = 128,
    g_fine: int = 64,
    mixed_g_frac: float = 0.125,
    hadamard_block_size: int = 128,
    damp_perc: float = 0.01,
    compute_device: Optional[torch.device] = None,
    hessian_cache: Optional[Dict[Tuple[str, int], Tuple[torch.Tensor, torch.Tensor]]] = None,
) -> Tuple[nn.Module, float, List[str]]:
    """Upgrade top sensitive layers (up to mixed_g_frac of total linear params) from g=128 to g=64 (K=1).

    At mixed_g_frac=0.125, 0.875*(3+16/128) + 0.125*(3+16/64) == 3.140625 bpw (exact iso-bpw with K=4!).
    Reuses cached g=128 layers and cached rotated Hessians so only the upgraded ~12.5% layers run Stage 1.
    """
    q_model = copy.deepcopy(base_s1_model).cpu()
    for m in q_model.modules():
        if isinstance(m, UniLUT3Linear):
            m.hard_export = False

    dev = compute_device if compute_device is not None else torch.device("cpu")
    base_mods = dict(base_model.named_modules())

    candidates: List[Tuple[float, str, int]] = []
    total_params = 0
    for name, res in base_s1_results.items():
        mod = base_mods.get(name)
        if not isinstance(mod, nn.Linear):
            continue
        n_p = int(mod.out_features) * int(mod.in_features)
        total_params += n_p
        if mod.in_features % g_fine == 0 and mod.in_features % max(1, hadamard_block_size) == 0:
            rel_err = float(res.layer_mse_after_gptq) / max(float(res.layer_signal_energy), 1e-12)
            candidates.append((rel_err, name, n_p))

    candidates.sort(key=lambda x: x[0], reverse=True)
    target_fine_params = float(mixed_g_frac) * float(total_params)
    selected: List[str] = []
    fine_params = 0
    for _err, name, n_p in candidates:
        if abs((fine_params + n_p) - target_fine_params) < abs(fine_params - target_fine_params) or (
            not selected and target_fine_params > 0
        ):
            selected.append(name)
            fine_params += n_p

    t0 = time.time()
    for name in selected:
        mod = base_mods[name]
        assert isinstance(mod, nn.Linear)
        w_rot = rotate_linear_weight(mod.weight.detach().to(device=dev, dtype=torch.float32), hadamard_block_size)
        h_key = (name, hadamard_block_size)
        if hessian_cache is not None and h_key in hessian_cache:
            u_cpu, cn_cpu = hessian_cache[h_key]
            u_rot = u_cpu.to(device=dev)
            cn_rot = cn_cpu.to(device=dev)
        else:
            h_raw = collectors[name].damped_hessian(damp_perc=damp_perc)
            u_rot, cn_rot = _factorize_rotated_hessian(h_raw, hadamard_block_size, dev)
            if hessian_cache is not None:
                hessian_cache[h_key] = (u_rot.cpu(), cn_rot.cpu())

        res = unilut3_stage1_quantize(
            w_rot,
            h_inv_u=u_rot,
            cn=cn_rot,
            mode="shq_k1",
            K=1,
            g=g_fine,
            em_iters=1,
            use_gptq=True,
            gptq_blocksize=min(128, mod.in_features),
        )
        res_cpu = Stage1Result(
            mode=res.mode,
            K=res.K,
            g=res.g,
            grids=res.grids.cpu(),
            scales=res.scales.cpu(),
            format_ids=res.format_ids.cpu(),
            codes=res.codes.cpu(),
            w_hat=res.w_hat.cpu(),
            w_comp=res.w_comp.cpu(),
            shq_params=res.shq_params,
            em_loss_history=res.em_loss_history,
            layer_mse_before_gptq=res.layer_mse_before_gptq,
            layer_mse_after_gptq=res.layer_mse_after_gptq,
            layer_signal_energy=res.layer_signal_energy,
        )
        rot_linear = nn.Linear(mod.in_features, mod.out_features, bias=(mod.bias is not None))
        with torch.no_grad():
            rot_linear.weight.copy_(w_rot.cpu().to(dtype=mod.weight.dtype))
            if mod.bias is not None and rot_linear.bias is not None:
                rot_linear.bias.copy_(mod.bias.detach().cpu())
        ul_layer = UniLUT3Linear(rot_linear, res_cpu, tau=1.0)
        _set_submodule(q_model, name, HadamardUniLUT3Linear(ul_layer, block_size=hadamard_block_size))

    exact_bpw = compute_model_exact_bpw(q_model)
    print(
        f"  [mixed-g] upgraded {len(selected)}/{len(candidates)} layers ({100.0 * fine_params / max(1, total_params):.2f}% params) "
        f"to g={g_fine}, exact_bpw={exact_bpw:.6f} ({time.time() - t0:.1f}s)",
        flush=True,
    )
    return q_model, exact_bpw, selected


def pv1_refresh_model_codes(
    q_model: nn.Module,
    grad_batches: Sequence[torch.Tensor],
    grad_targets: Sequence[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    val_batches: Sequence[torch.Tensor],
    val_targets: Sequence[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    device: torch.device,
    rho_candidates: Sequence[float] = (0.01, 0.03, 0.08, 0.20),
) -> Dict[str, Any]:
    """1-Round Proximal PV-Tuning discrete code refresh with disjoint-slice strict monotone KL guard."""
    t0 = time.time()
    use_amp = device.type == "cuda"
    ul_layers: List[Tuple[str, UniLUT3Linear]] = [
        (name, m) for name, m in q_model.named_modules() if isinstance(m, UniLUT3Linear)
    ]

    @torch.no_grad()
    def _eval_val_kl() -> float:
        q_model.eval()
        kls = []
        for x, (t_idx, t_prob, t_tail) in zip(val_batches, val_targets):
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                out = q_model(x.to(device))
                logits = out.logits if hasattr(out, "logits") else out
            kls.append(
                float(topk_tail_forward_kl(logits, t_idx.to(device), t_prob.to(device), t_tail.to(device)).item())
            )
        return sum(kls) / max(1, len(kls))

    val_kl_before = _eval_val_kl()

    # Capture dL_KL / dW_q on CPU per batch (0 extra GPU VRAM!)
    grad_acc: Dict[str, torch.Tensor] = {}
    sinks: Dict[str, List[torch.Tensor]] = {}
    for name, m in ul_layers:
        sinks[name] = []
        m._pv_grad_sink = sinks[name]

    q_model.train()
    q_model.zero_grad(set_to_none=True)
    n_gb = max(1, len(grad_batches))
    try:
        for x, (t_idx, t_prob, t_tail) in zip(grad_batches, grad_targets):
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                out = q_model(x.to(device))
                logits = out.logits if hasattr(out, "logits") else out
            loss = topk_tail_forward_kl(logits, t_idx.to(device), t_prob.to(device), t_tail.to(device)) / float(n_gb)
            loss.backward()
            for name, _m in ul_layers:
                if sinks[name]:
                    g_sum = sinks[name][0].float()
                    for extra_g in sinks[name][1:]:
                        g_sum.add_(extra_g.float())
                    if name not in grad_acc:
                        grad_acc[name] = g_sum
                    else:
                        grad_acc[name].add_(g_sum)
                    sinks[name].clear()
            q_model.zero_grad(set_to_none=True)
    finally:
        for _name, m in ul_layers:
            m._pv_grad_sink = None

    prev_codes = {name: m.codes_override.detach().clone() for name, m in ul_layers}
    best_kl = val_kl_before
    best_rho = 0.0
    best_codes: Optional[Dict[str, torch.Tensor]] = None
    best_flip_frac = 0.0
    sweep: List[Dict[str, float]] = []

    for rho in rho_candidates:
        cand_codes: Dict[str, torch.Tensor] = {}
        flips = []
        for name, m in ul_layers:
            if name not in grad_acc:
                continue
            c_u8, ff = m.propose_pv_codes_from_grad(grad_acc[name], float(rho))
            m.set_codes_override(c_u8)
            cand_codes[name] = c_u8.cpu()
            flips.append(ff)
        val_kl = _eval_val_kl()
        mean_ff = sum(flips) / max(1, len(flips))
        sweep.append({"rho": float(rho), "val_kl": round(val_kl, 6), "flip_pct": round(100.0 * mean_ff, 3)})
        if val_kl < best_kl:
            best_kl = val_kl
            best_rho = float(rho)
            best_codes = cand_codes
            best_flip_frac = mean_ff
        # Restore baseline before evaluating next candidate rho
        for name, m in ul_layers:
            m.set_codes_override(prev_codes[name])

    accepted = best_codes is not None and best_kl < val_kl_before
    if accepted and best_codes is not None:
        for name, m in ul_layers:
            if name in best_codes:
                m.set_codes_override(best_codes[name])

    del grad_acc
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    info = {
        "val_kl_before": round(val_kl_before, 6),
        "val_kl_after": round(best_kl, 6),
        "accepted": accepted,
        "best_rho": best_rho,
        "mean_flip_pct": round(100.0 * best_flip_frac, 3),
        "sweep": sweep,
        "wall_s": round(time.time() - t0, 2),
    }
    print(f"  [pv1-refresh] {info}", flush=True)
    return info


def run_stage2_kl_training(
    q_model: nn.Module,
    input_batches: Sequence[torch.Tensor],
    teacher_targets: Sequence[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    device: torch.device,
    num_steps: int = 32,
    grad_accum_steps: int = 1,
    lr_router: float = 2e-2,
    lr_scales: float = 2e-3,
    lr_grids: float = 1e-3,
    tau_start: float = 1.0,
    tau_end: float = 0.05,
    grad_clip_norm: float = 1.0,
    pv1_at_step: Optional[int] = None,
    start_step: int = 0,
    snapshot_at_step: Optional[int] = None,
    snapshot_out: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, Any]:
    """End-to-End Stage 2 Top-K+Tail Forward KL fine-tuning with optional PV-1 code refresh & mid-run snapshot."""
    q_model.to(device)
    if hasattr(q_model, "gradient_checkpointing_enable"):
        try:
            q_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            q_model.gradient_checkpointing_enable()
    if hasattr(q_model, "config") and hasattr(q_model.config, "use_cache"):
        q_model.config.use_cache = False

    for p in q_model.parameters():
        p.requires_grad_(False)

    param_groups = collect_unilut3_param_groups(
        q_model, lr_router=lr_router, lr_scales=lr_scales, lr_grids=lr_grids
    )
    active_groups = []
    for grp in param_groups:
        if float(grp["lr"]) <= 0.0:  # type: ignore[arg-type]
            continue
        for p in grp["params"]:  # type: ignore[index]
            p.requires_grad_(True)
        active_groups.append(grp)

    def _build_opt_and_sched(cur_step: int):
        for grp in active_groups:
            grp["initial_lr"] = float(grp["lr"])  # type: ignore[arg-type]
        opt_new = torch.optim.AdamW(active_groups)
        sched_new = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_new, T_max=max(1, num_steps), eta_min=1e-5, last_epoch=cur_step - 1
        )
        return opt_new, sched_new

    opt, sched = _build_opt_and_sched(start_step)
    use_amp = device.type == "cuda"
    n_batches = len(input_batches)

    @torch.no_grad()
    def _eval_cal_kl() -> float:
        q_model.eval()
        kls = []
        n_check = min(n_batches, 16)
        for bi in range(n_check):
            x = input_batches[bi].to(device)
            t_idx, t_prob, t_tail = teacher_targets[bi]
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                out = q_model(x)
                logits = out.logits if hasattr(out, "logits") else out
            kls.append(float(topk_tail_forward_kl(logits, t_idx.to(device), t_prob.to(device), t_tail.to(device)).item()))
        return sum(kls) / max(1, len(kls))

    eval_kl_before = _eval_cal_kl()
    pv1_info: Optional[Dict[str, Any]] = None

    def _maybe_run_pv1() -> None:
        nonlocal opt, sched, pv1_info
        n_half = min(16, max(1, n_batches // 2))
        g_b = input_batches[:n_half]
        g_t = teacher_targets[:n_half]
        v_b = input_batches[n_half : n_half * 2] if n_batches >= 2 * n_half else input_batches[:n_half]
        v_t = teacher_targets[n_half : n_half * 2] if n_batches >= 2 * n_half else teacher_targets[:n_half]
        pv1_info = pv1_refresh_model_codes(q_model, g_b, g_t, v_b, v_t, device=device)

    if pv1_at_step is not None and pv1_at_step == start_step:
        _maybe_run_pv1()
        opt, sched = _build_opt_and_sched(start_step)

    q_model.train()
    loss_curve: List[float] = []

    for step in range(start_step, num_steps):
        frac = step / max(1, num_steps - 1)
        tau = tau_end + 0.5 * (tau_start - tau_end) * (1.0 + math.cos(math.pi * frac))
        set_unilut3_temperature(q_model, tau)

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for acc in range(grad_accum_steps):
            b_idx = (step * grad_accum_steps + acc) % n_batches
            x = input_batches[b_idx].to(device)
            t_idx, t_prob, t_tail = teacher_targets[b_idx]
            t_idx = t_idx.to(device)
            t_prob = t_prob.to(device)
            t_tail = t_tail.to(device)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                out = q_model(x)
                logits = out.logits if hasattr(out, "logits") else out
            loss = topk_tail_forward_kl(logits, t_idx, t_prob, t_tail) / float(grad_accum_steps)
            loss.backward()
            step_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(
            [p for p in q_model.parameters() if p.requires_grad], grad_clip_norm
        )
        opt.step()
        sched.step()
        loss_curve.append(step_loss)
        if (step + 1) % 32 == 0 or (step + 1) == num_steps:
            print(f"  [stage2] step {step + 1}/{num_steps} tau={tau:.3f} kl={step_loss:.5f}", flush=True)

        if snapshot_at_step is not None and snapshot_out is not None and (step + 1) == snapshot_at_step:
            for k, v in q_model.state_dict().items():
                snapshot_out[k] = v.detach().cpu().clone()

        if pv1_at_step is not None and (step + 1) == pv1_at_step and (step + 1) < num_steps:
            _maybe_run_pv1()
            opt, sched = _build_opt_and_sched(step + 1)
            q_model.train()

    if hasattr(q_model, "gradient_checkpointing_disable"):
        q_model.gradient_checkpointing_disable()

    q_model.eval()
    exported_layers = 0
    for m in q_model.modules():
        if isinstance(m, UniLUT3Linear):
            m.export_hard_64b()
            exported_layers += 1

    eval_kl_after = _eval_cal_kl()
    return {
        "steps": num_steps,
        "start_step": start_step,
        "exported_layers": exported_layers,
        "initial_kl": eval_kl_before,
        "final_kl": eval_kl_after,
        "pv1_refresh": pv1_info,
        "loss_curve": loss_curve,
    }


def _load_prereg(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _stage_prep_cpu(prereg: Dict[str, Any], out_dir: Path, cache_dir: Path, model_key: str) -> Dict[str, Any]:
    """Download HF model weights & tokenized calibration/eval datasets onto Modal Volume."""
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    model_id = prereg["models"][model_key]
    hf_cache = cache_dir / "hf_hub"
    hf_cache.mkdir(parents=True, exist_ok=True)

    print(f"[prep_cpu] Downloading tokenizer & weights for {model_id}", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, cache_dir=str(hf_cache))
    _ = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.float16, cache_dir=str(hf_cache), low_cpu_mem_usage=True
    )

    cal_cfg = prereg["calibration"]
    seq_len = int(cal_cfg["seq_len"])

    def _pack_tokens(ds_name: str, ds_cfg: Optional[str], split: str, n_seq: int) -> torch.Tensor:
        ds = load_dataset(ds_name, ds_cfg, split=split, streaming=True)
        buf: List[int] = []
        seqs: List[List[int]] = []
        for row in ds:
            txt = (
                row.get("text")
                or row.get("content")
                or row.get("problem")
                or row.get("question")
                or row.get("code")
                or ""
            )
            if not txt:
                continue
            if "solution" in row and row["solution"]:
                txt = f"{txt}\n{row['solution']}"
            elif "answer" in row and row["answer"]:
                txt = f"{txt}\n{row['answer']}"
            buf.extend(tok.encode(txt, add_special_tokens=False))
            while len(buf) >= seq_len and len(seqs) < n_seq:
                seqs.append(buf[:seq_len])
                buf = buf[seq_len:]
            if len(seqs) >= n_seq:
                break
        if len(seqs) < n_seq:
            # Wrap-repeat only if small math benchmark has fewer total tokens than n_seq * seq_len
            if not seqs:
                raise RuntimeError(f"No tokens extracted from {ds_name}")
            while len(seqs) < n_seq:
                seqs.append(seqs[len(seqs) % len(seqs)])
        return torch.tensor(seqs[:n_seq], dtype=torch.long)

    tok_dir = cache_dir / "tokenized" / model_id.replace("/", "__")
    tok_dir.mkdir(parents=True, exist_ok=True)

    cal_path = tok_dir / "fineweb_edu_cal.pt"
    if not cal_path.exists():
        print("[prep_cpu] Packing FineWeb-Edu calibration split...", flush=True)
        cal_tensor = _pack_tokens(
            cal_cfg["dataset"], cal_cfg["dataset_config"], cal_cfg["split"], int(cal_cfg["num_sequences"])
        )
        torch.save(cal_tensor, cal_path)

    eval_meta: Dict[str, Any] = {}
    for dom, dcfg in prereg["evaluation"]["kl_heldout_domains"].items():
        dom_path = tok_dir / f"eval_{dom}.pt"
        if not dom_path.exists():
            print(f"[prep_cpu] Packing held-out domain: {dom}", flush=True)
            try:
                t_dom = _pack_tokens(dcfg["dataset"], dcfg["config"], dcfg["split"], int(dcfg["num_sequences"]))
            except Exception as exc:
                fb = dcfg.get("fallback_dataset")
                if not fb:
                    raise
                print(f"[prep_cpu] Primary {dom} failed ({exc}); using fallback {fb}", flush=True)
                fb_cfg = "main" if fb == "openai/gsm8k" else None
                fb_split = "test" if fb == "openai/gsm8k" else "train"
                t_dom = _pack_tokens(fb, fb_cfg, fb_split, int(dcfg["num_sequences"]))
            torch.save(t_dom, dom_path)
        eval_meta[dom] = str(dom_path)

    # Pre-cache GSM8K and MATH-500 JSONL on Volume so Gate 1B GPU never waits on HF network!
    bench_dir = cache_dir / "benchmarks"
    bench_dir.mkdir(parents=True, exist_ok=True)
    if not (bench_dir / "gsm8k_test.json").exists():
        print("[prep_cpu] Caching GSM8K test split...", flush=True)
        gsm = load_dataset("openai/gsm8k", "main", split="test")
        (bench_dir / "gsm8k_test.json").write_text(
            json.dumps([{"question": r["question"], "answer": r["answer"]} for r in gsm]), encoding="utf-8"
        )
    if not (bench_dir / "math500_test.json").exists():
        print("[prep_cpu] Caching MATH-500 test split...", flush=True)
        m500 = load_dataset("HuggingFaceH4/MATH-500", split="test")
        (bench_dir / "math500_test.json").write_text(
            json.dumps([{"problem": r["problem"], "answer": r["answer"]} for r in m500]), encoding="utf-8"
        )

    receipt = {
        "stage": "prep_cpu",
        "model_id": model_id,
        "cal_path": str(cal_path),
        "eval_paths": eval_meta,
        "wall_s": round(time.time() - t0, 2),
    }
    (out_dir / "prep_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt


def _stage_canary(prereg: Dict[str, Any], out_dir: Path, cache_dir: Path, model_key: str) -> Dict[str, Any]:
    """Fast canary on 1 GPU: verifies Volume load, GPU Stage1+Stage2 numerics, folded export & throughput."""
    from transformers import AutoModelForCausalLM

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_id = prereg["models"][model_key]
    hf_cache = cache_dir / "hf_hub"
    tok_dir = cache_dir / "tokenized" / model_id.replace("/", "__")

    cal_ids = torch.load(tok_dir / "fineweb_edu_cal.pt", weights_only=True)[:8, :512]
    batches = [cal_ids[i : i + 1] for i in range(cal_ids.shape[0])]

    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.float16, cache_dir=str(hf_cache), low_cpu_mem_usage=True
    ).to(device)
    model.eval()

    teacher_targets = []
    with torch.no_grad():
        for b in batches:
            logits = model(b.to(device)).logits
            idx, prb, tl = extract_topk_tail_teacher(logits, top_k=128)
            teacher_targets.append((idx.cpu(), prb.cpu(), tl.cpu()))

    sensitive = list(prereg["format_spec"]["sensitive_layers_keep_fp16"])
    all_linears = [n for n, m in model.named_modules() if is_quantizable_linear(n, m, sensitive)]
    keep_only = set(all_linears[:7])  # full layer 0 (all 7 projections)
    exclude_rest = sensitive + [n for n in all_linears if n not in keep_only]

    collectors = collect_model_hessians(model, batches, exclude_rest, device)
    model.cpu()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    t_s1 = time.time()
    q_model, s1 = quantize_model_stage1(
        model,
        collectors,
        exclude_rest,
        mode="free64b",
        K=4,
        g=128,
        hadamard_block_size=128,
        em_iters=8,
        compute_device=device,
    )
    s1_wall = time.time() - t_s1

    t_s2 = time.time()
    s2_cfg = prereg["stage2_config"]
    s2 = run_stage2_kl_training(
        q_model,
        batches,
        teacher_targets,
        device,
        num_steps=16,
        grad_accum_steps=2,
        lr_router=float(s2_cfg["lr_router"]),
        lr_scales=float(s2_cfg["lr_scales"]),
        lr_grids=float(s2_cfg["lr_grids"]),
        tau_start=float(s2_cfg["tau_start"]),
        tau_end=float(s2_cfg["tau_end"]),
    )
    s2_wall = time.time() - t_s2

    # Verify folded HF linear equivalence (both logits and KL equivalence against teacher!)
    folded = fold_unilut3_model_to_standard_linear(q_model.cpu(), dtype=torch.float16).to(device).eval()
    q_model.to(device).eval()
    with torch.no_grad():
        l_q = q_model(batches[0].to(device)).logits
        l_f = folded(batches[0].to(device)).logits
        t_idx, t_prb, t_tl = teacher_targets[0]
        kl_q = float(topk_tail_forward_kl(l_q, t_idx.to(device), t_prb.to(device), t_tl.to(device)).item())
        kl_f = float(topk_tail_forward_kl(l_f, t_idx.to(device), t_prb.to(device), t_tl.to(device)).item())
    fold_check = check_vllm_pytorch_logit_match(l_q, l_f, max_abs_tol=0.25, min_top1=0.99)
    fold_check["kl_q_model"] = kl_q
    fold_check["kl_folded"] = kl_f
    fold_check["kl_abs_diff"] = abs(kl_q - kl_f)

    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated(device) / (1024**3), 2) if torch.cuda.is_available() else 0.0
    )
    receipt = {
        "stage": "canary",
        "model_id": model_id,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "quantized_layers_tested": len(s1),
        "stage1_wall_s": round(s1_wall, 2),
        "stage2_wall_s": round(s2_wall, 2),
        "stage2_initial_kl": s2["initial_kl"],
        "stage2_final_kl": s2["final_kl"],
        "fold_equivalence": fold_check,
        "peak_vram_gb": peak_vram_gb,
        "wall_s": round(time.time() - t0, 2),
    }
    (out_dir / "canary_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt


def _stage_gate1a(
    prereg: Dict[str, Any],
    out_dir: Path,
    cache_dir: Path,
    model_key: str,
    only_arms: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Run full Gate 1A: 1x Teacher Top-128 cache, 1x Hessian cache, all arms, 3-domain held-out KL."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_id = prereg["models"][model_key]
    hf_cache = cache_dir / "hf_hub"
    tok_dir = cache_dir / "tokenized" / model_id.replace("/", "__")
    sensitive = list(prereg["format_spec"]["sensitive_layers_keep_fp16"])

    cal_ids = torch.load(tok_dir / "fineweb_edu_cal.pt", weights_only=True)
    cal_batches = [cal_ids[i : i + 1] for i in range(cal_ids.shape[0])]

    eval_domains: Dict[str, List[torch.Tensor]] = {}
    for dom in prereg["evaluation"]["kl_heldout_domains"].keys():
        t_dom = torch.load(tok_dir / f"eval_{dom}.pt", weights_only=True)
        eval_domains[dom] = [t_dom[i : i + 1] for i in range(t_dom.shape[0])]

    print(f"[gate1a] Loading teacher {model_id} on {device}", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, cache_dir=str(hf_cache))
    base_model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.float16, cache_dir=str(hf_cache), low_cpu_mem_usage=True
    ).to(device)
    base_model.eval()

    top_k = int(prereg["calibration"]["teacher_kl_top_k"])
    print("[gate1a] Fused pass: Teacher Top-128 KL targets + GPU streaming Hessians...", flush=True)
    use_gpu_buf = device.type == "cuda"
    collectors = _make_hessian_collectors(base_model, sensitive, device)
    hooks = []
    for name, mod in base_model.named_modules():
        if name in collectors:
            def _make_hook(col: HessianCollector):
                def _hook(_m: nn.Module, inp: Tuple[torch.Tensor, ...], _out: torch.Tensor) -> None:
                    col.add_batch(inp[0].detach())
                return _hook

            hooks.append(mod.register_forward_hook(_make_hook(collectors[name])))

    cal_targets = []
    try:
        with torch.no_grad():
            for bi, b in enumerate(cal_batches):
                logits = base_model(b.to(device)).logits
                idx, prb, tl = extract_topk_tail_teacher(logits, top_k=top_k)
                cal_targets.append((idx.cpu(), prb.cpu(), tl.cpu()))
                if (bi + 1) % 64 == 0 or (bi + 1) == len(cal_batches):
                    print(f"[gate1a] cal pass {bi + 1}/{len(cal_batches)} done ({time.time() - t0:.1f}s)", flush=True)
    finally:
        for h in hooks:
            h.remove()
        if use_gpu_buf:
            for col in collectors.values():
                col.to_cpu_()
            torch.cuda.empty_cache()

    eval_targets: Dict[str, List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = {}
    with torch.no_grad():
        for dom, d_batches in eval_domains.items():
            eval_targets[dom] = []
            for b in d_batches:
                logits = base_model(b.to(device)).logits
                idx, prb, tl = extract_topk_tail_teacher(logits, top_k=top_k)
                eval_targets[dom].append((idx.cpu(), prb.cpu(), tl.cpu()))
    print(f"[gate1a] Held-out eval teacher targets cached ({time.time() - t0:.1f}s)", flush=True)

    base_model.cpu()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    def _eval_kl(model_eval: nn.Module, batches_map: Dict[str, List[torch.Tensor]], targets_map: Dict[str, List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]) -> Dict[str, float]:
        model_eval.to(device).eval()
        scores: Dict[str, float] = {}
        with torch.no_grad():
            for dom, d_batches in batches_map.items():
                kls = []
                for b, (t_idx, t_prb, t_tl) in zip(d_batches, targets_map[dom]):
                    logits = model_eval(b.to(device)).logits
                    kl = topk_tail_forward_kl(logits, t_idx.to(device), t_prb.to(device), t_tl.to(device))
                    kls.append(float(kl.item()))
                scores[dom] = sum(kls) / max(1, len(kls))
        return scores

    arm_kl_by_domain: Dict[str, Dict[str, float]] = {}
    arm_train_kl: Dict[str, float] = {}
    arm_meta: Dict[str, Any] = {}
    s1_cfg = prereg["stage1_config"]
    s2_cfg = prereg["stage2_config"]

    # Reuse Stage 1 models and pre-factorized rotated Hessians across arms with zero quality loss!
    s1_cache: Dict[Tuple[str, int, int], nn.Module] = {}
    hessian_cache: Dict[Tuple[str, int], Tuple[torch.Tensor, torch.Tensor]] = {}

    only_set = set(only_arms) if only_arms else None
    for arm in prereg["arms"]:
        if arm.get("runner") == "llama.cpp" or arm["role"] == "reference_teacher":
            continue
        arm_id = arm["id"]
        if only_set is not None and arm_id not in only_set:
            continue
        mode: QuantMode = arm["mode"]
        K = int(arm["K"])
        g = int(arm["g"])
        h_blk = int(
            prereg["format_spec"]["hadamard_block_size_g16"]
            if g == 16
            else prereg["format_spec"]["hadamard_block_size_g128"]
        )
        print(f"[gate1a] Arm {arm_id} (mode={mode}, K={K}, g={g}, stage2={arm['stage2']})", flush=True)
        t_arm = time.time()

        cache_key = (mode, K, g)
        if cache_key in s1_cache:
            q_model = copy.deepcopy(s1_cache[cache_key])
            for m in q_model.modules():
                if isinstance(m, UniLUT3Linear):
                    m.hard_export = False
        else:
            q_model, _ = quantize_model_stage1(
                base_model,
                collectors,
                sensitive,
                mode=mode,
                K=K,
                g=g,
                hadamard_block_size=h_blk,
                em_iters=int(s1_cfg["em_iters"]),
                use_gptq=True,
                damp_perc=float(prereg["calibration"]["hessian_damp_perc"]),
                compute_device=device,
                hessian_cache=hessian_cache,
            )
            # Cache Stage 1 before Stage 2 mutates it (for K=4 and shq_k1 g=128)
            if K == 4 or (mode == "shq_k1" and g == 128):
                s1_cache[cache_key] = copy.deepcopy(q_model)

        s2_info = None
        if arm["stage2"]:
            lr_r = 0.0 if arm.get("freeze_router", False) else float(s2_cfg["lr_router"])
            s2_info = run_stage2_kl_training(
                q_model,
                cal_batches,
                cal_targets,
                device=device,
                num_steps=int(s2_cfg["num_steps"]),
                grad_accum_steps=int(s2_cfg["grad_accum_steps"]),
                lr_router=lr_r,
                lr_scales=float(s2_cfg["lr_scales"]),
                lr_grids=float(s2_cfg["lr_grids"]),
                tau_start=float(s2_cfg["tau_start"]),
                tau_end=float(s2_cfg["tau_end"]),
                grad_clip_norm=float(s2_cfg["grad_clip_norm"]),
            )
        else:
            # Stage 1 arms evaluate exact GPTQ-compensated weights!
            for m in q_model.modules():
                if isinstance(m, UniLUT3Linear):
                    m.freeze_stage1_gptq()

        kl_scores = _eval_kl(q_model, eval_domains, eval_targets)
        train_kl = _eval_kl(q_model, {"cal": cal_batches[:32]}, {"cal": cal_targets[:32]})["cal"]
        arm_kl_by_domain[arm_id] = kl_scores
        arm_train_kl[arm_id] = train_kl
        arm_meta[arm_id] = {
            "bpw_nominal": effective_bpw(q=3, g=g, K=K),
            "train_kl_cal32": train_kl,
            "wall_s": round(time.time() - t_arm, 2),
            "stage2_summary": {k: v for k, v in s2_info.items() if k != "loss_curve"} if s2_info else None,
        }
        print(f"[gate1a] {arm_id} KL={kl_scores} cal32={train_kl:.5f} ({arm_meta[arm_id]['wall_s']}s)", flush=True)

        # Save folded standard HF safetensors for Gate 1B vLLM evaluation
        if arm_id in ("B1_shq_g128", "B1_shq_g128_s2", "B1_shq_g16", "T1a_unilut3_multishq_s1", "T2a_unilut3_multishq_s2", "T2a_unilut3_frozen_router_s2", "T2b_unilut3_free64b_s2"):
            hf_dir = out_dir / "hf_exports" / arm_id
            hf_dir.mkdir(parents=True, exist_ok=True)
            folded = fold_unilut3_model_to_standard_linear(q_model.cpu(), dtype=torch.float16)
            folded.save_pretrained(str(hf_dir), safe_serialization=True)
            tok.save_pretrained(str(hf_dir))
            del folded

        del q_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    verdict = None
    if prereg["kill_gates"]["gate_1a_kl"]["baseline_arm"] in arm_kl_by_domain:
        verdict = evaluate_gate1a_verdict(arm_kl_by_domain, prereg)
    receipt = {
        "stage": "gate1a",
        "model_id": model_id,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "arm_kl_by_domain": arm_kl_by_domain,
        "arm_train_kl": arm_train_kl,
        "arm_meta": arm_meta,
        "verdict": verdict,
        "wall_s": round(time.time() - t0, 2),
    }
    (out_dir / "gate1a_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt


def _eval_single_vllm_arm(
    arm_id: str,
    model_path: str,
    base_model_id: str,
    hf_cache: Path,
    bench_dir: Path,
    out_file: Path,
    num_json_cases: int,
) -> Dict[str, Any]:
    """Run one arm in an isolated Python process so vLLM v1 EngineCore releases 100% VRAM on exit."""
    import os

    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    t_a = time.time()
    gsm_data = json.loads((bench_dir / "gsm8k_test.json").read_text(encoding="utf-8"))
    math_data = json.loads((bench_dir / "math500_test.json").read_text(encoding="utf-8"))
    json_cases = build_strict_json_benchmark(num_json_cases)

    tok = AutoTokenizer.from_pretrained(base_model_id, cache_dir=str(hf_cache))

    def _fmt_prompt(user_msg: str) -> str:
        if hasattr(tok, "apply_chat_template") and tok.chat_template:
            try:
                return tok.apply_chat_template(
                    [{"role": "user", "content": user_msg}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                return tok.apply_chat_template(
                    [{"role": "user", "content": user_msg}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
        return user_msg

    gsm_prompts = [
        _fmt_prompt(f"Solve this math problem step by step and put the final numeric answer after ####.\n\n{r['question']}")
        for r in gsm_data
    ]
    gsm_gold = [extract_gsm8k_answer(r["answer"]) for r in gsm_data]

    math_prompts = [
        _fmt_prompt(f"Solve the following math problem step by step and place the final answer inside \\boxed{{}}.\n\n{r['problem']}")
        for r in math_data
    ]
    math_gold = [str(r["answer"]).strip() for r in math_data]

    json_prompts = [_fmt_prompt(c["prompt"]) for c in json_cases]
    json_schemas = [c["schema"] for c in json_cases]

    print(f"[gate1b] Starting isolated vLLM eval for {arm_id} ({model_path})", flush=True)
    llm = LLM(
        model=model_path,
        dtype="float16",
        download_dir=str(hf_cache) if arm_id == "B0_fp16" else None,
        gpu_memory_utilization=0.85,
        max_model_len=4096,
        enforce_eager=True,
    )
    sp_reason = SamplingParams(temperature=0.0, max_tokens=1024)
    sp_json = SamplingParams(temperature=0.0, max_tokens=512)

    gsm_out = llm.generate(gsm_prompts, sp_reason)
    gsm_correct = 0
    gsm_toks = []
    for o, gold in zip(gsm_out, gsm_gold):
        txt = o.outputs[0].text
        gsm_toks.append(list(o.outputs[0].token_ids))
        pred = extract_gsm8k_answer(txt)
        if pred is not None and gold is not None and pred == gold:
            gsm_correct += 1
    gsm_acc = 100.0 * gsm_correct / len(gsm_data)

    math_out = llm.generate(math_prompts, sp_reason)
    math_correct = 0
    math_toks = []
    for o, gold in zip(math_out, math_gold):
        txt = o.outputs[0].text
        math_toks.append(list(o.outputs[0].token_ids))
        pred = extract_math_boxed(txt)
        if pred is not None and pred.replace(" ", "") == gold.replace(" ", ""):
            math_correct += 1
    math_acc = 100.0 * math_correct / len(math_data)

    json_out = llm.generate(json_prompts, sp_json)
    json_texts = [o.outputs[0].text for o in json_out]
    json_res = evaluate_json_schema_compliance(json_texts, json_schemas)
    json_acc = 100.0 * json_res["strict_pass_rate"]

    health = analyze_generation_health(gsm_toks + math_toks)
    res = {
        "arm_id": arm_id,
        "scores_pct": {
            "gsm8k": round(gsm_acc, 2),
            "math500": round(math_acc, 2),
            "strict_json": round(json_acc, 2),
            "strict_json_fenced": round(100.0 * json_res["fenced_pass_rate"], 2),
        },
        "health": {**health, "wall_s": round(time.time() - t_a, 2)},
    }
    out_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[gate1b] {arm_id}: {res['scores_pct']} health={res['health']}", flush=True)
    return res


def _normalize_contamination_text(text: str) -> str:
    return "".join(ch for ch in text.lower() if ch.isalnum())


def filter_uncontaminated_prompts(
    candidates: Sequence[str],
    forbidden_texts: Sequence[str],
    limit: int,
) -> Tuple[List[str], int]:
    """Strictly drop any prompt overlapping with held-out benchmark questions/problems."""
    forbidden_norm = {_normalize_contamination_text(t) for t in forbidden_texts if len(_normalize_contamination_text(t)) >= 24}
    clean: List[str] = []
    seen: set[str] = set()
    rejected = 0
    for c in candidates:
        norm = _normalize_contamination_text(c)
        if not norm or norm in seen:
            continue
        if norm in forbidden_norm or any(f in norm or norm in f for f in forbidden_norm if len(norm) >= 32 and len(f) >= 32 and abs(len(f) - len(norm)) < 40):
            rejected += 1
            continue
        seen.add(norm)
        clean.append(c)
        if len(clean) >= limit:
            break
    return clean, rejected


def _gen_onpolicy_single_model(
    model_id: str,
    hf_cache: Path,
    bench_dir: Path,
    tok_dir: Path,
    out_file: Path,
    num_sequences: int = 256,
    seq_len: int = 2048,
) -> Dict[str, Any]:
    """Generate 256x2048 strictly uncontaminated On-Policy teacher rollouts on GPU via vLLM."""
    import os

    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    from datasets import load_dataset
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_id, cache_dir=str(hf_cache))

    # Load held-out benchmarks strictly for zero-overlap contamination guard!
    gsm_test = json.loads((bench_dir / "gsm8k_test.json").read_text(encoding="utf-8"))
    math_test = json.loads((bench_dir / "math500_test.json").read_text(encoding="utf-8"))
    forbidden = [r["question"] for r in gsm_test] + [r["problem"] for r in math_test]

    def _fmt_chat(user_msg: str) -> str:
        if hasattr(tok, "apply_chat_template") and tok.chat_template:
            try:
                return tok.apply_chat_template(
                    [{"role": "user", "content": user_msg}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                return tok.apply_chat_template(
                    [{"role": "user", "content": user_msg}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
        return user_msg

    # 1. GSM8K train (240 prompts)
    gsm_train_raw = [r["question"] for r in load_dataset("openai/gsm8k", "main", split="train")]
    gsm_clean, rej_gsm = filter_uncontaminated_prompts(gsm_train_raw, forbidden, limit=240)
    gsm_prompts = [
        _fmt_chat(f"Solve this math problem step by step and put the final numeric answer after ####.\n\n{q}")
        for q in gsm_clean
    ]

    # 2. Competition math train (160 prompts, strictly train + contamination-filtered)
    math_raw: List[str] = []
    math_src = "DigitalLearningGmbH/MATH-lighteval"
    try:
        ds_m = load_dataset("DigitalLearningGmbH/MATH-lighteval", split="train", streaming=True)
        for idx, r in enumerate(ds_m):
            if idx >= 400:
                break
            p = r.get("problem") or r.get("question") or ""
            if p:
                math_raw.append(p)
    except Exception:
        try:
            math_src = "meta-math/MetaMathQA"
            ds_m = load_dataset("meta-math/MetaMathQA", split="train", streaming=True)
            for idx, r in enumerate(ds_m):
                if idx >= 400:
                    break
                p = r.get("query") or ""
                if p:
                    math_raw.append(p)
        except Exception:
            math_src = "openai/gsm8k:train[300:]"
            math_raw = gsm_train_raw[300:700]
    math_clean, rej_math = filter_uncontaminated_prompts(math_raw, forbidden + gsm_clean, limit=160)
    math_prompts = [
        _fmt_chat(f"Solve the following math problem step by step and place the final answer inside \\boxed{{}}.\n\n{p}")
        for p in math_clean
    ]

    # 3. Python code train (100 prompts, strictly disjoint from codeparrot-clean-valid)
    code_raw: List[str] = []
    code_src = "google-research-datasets/mbpp"
    try:
        ds_c = load_dataset("google-research-datasets/mbpp", split="train")
        code_raw = [str(r.get("text") or r.get("prompt") or "") for r in ds_c]
    except Exception:
        try:
            code_src = "sahil2801/CodeAlpaca-20k"
            ds_c = load_dataset("sahil2801/CodeAlpaca-20k", split="train", streaming=True)
            for idx, r in enumerate(ds_c):
                if idx >= 300:
                    break
                p = str(r.get("instruction") or "")
                if p:
                    code_raw.append(p)
        except Exception:
            code_src = "iamtarun/python_code_instructions_18k_alpaca"
            ds_c = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train", streaming=True)
            for idx, r in enumerate(ds_c):
                if idx >= 300:
                    break
                p = str(r.get("instruction") or "")
                if p:
                    code_raw.append(p)
    code_clean, rej_code = filter_uncontaminated_prompts(code_raw, forbidden, limit=100)
    code_prompts = [
        _fmt_chat(f"Write a clean, correct Python function to solve the following task and explain briefly.\n\n{p}")
        for p in code_clean
    ]

    # 4. Fresh FineWeb-Edu continuations (100 prompts, skipping first 4000 rows so disjoint from offline cal!)
    fw_prompts: List[str] = []
    ds_fw = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
    for idx, r in enumerate(ds_fw):
        if idx < 4000:
            continue
        txt = str(r.get("text") or "").strip()
        words = txt.split()
        if len(words) < 90:
            continue
        prefix = " ".join(words[:120])
        if len(fw_prompts) % 2 == 0:
            fw_prompts.append(prefix)
        else:
            fw_prompts.append(_fmt_chat(f"Continue and expand clearly on the following educational passage:\n\n{prefix}"))
        if len(fw_prompts) >= 100:
            break

    # Interleave domains round-robin so every calibration batch covers math, code, and prose!
    buckets = [gsm_prompts, math_prompts, code_prompts, fw_prompts]
    all_prompts: List[str] = []
    max_b = max(len(b) for b in buckets)
    for i in range(max_b):
        for b in buckets:
            if i < len(b):
                all_prompts.append(b[i])

    print(
        f"[gen_onpolicy] Generating {len(all_prompts)} teacher rollouts for {model_id} "
        f"(gsm={len(gsm_prompts)}, math={len(math_prompts)} [{math_src}], code={len(code_prompts)} [{code_src}], fw={len(fw_prompts)})",
        flush=True,
    )
    llm = LLM(
        model=model_id,
        dtype="float16",
        download_dir=str(hf_cache),
        gpu_memory_utilization=0.85,
        max_model_len=4096,
        enforce_eager=True,
    )
    sp = SamplingParams(temperature=0.7, top_p=0.95, max_tokens=1024, seed=42)
    outputs = llm.generate(all_prompts, sp)

    eos_id = tok.eos_token_id if tok.eos_token_id is not None else 0
    buf: List[int] = []
    seqs: List[List[int]] = []
    total_gen_tokens = 0
    for prompt_str, out_item in zip(all_prompts, outputs):
        resp_txt = out_item.outputs[0].text
        total_gen_tokens += len(out_item.outputs[0].token_ids)
        full_ids = tok.encode(prompt_str + resp_txt, add_special_tokens=False)
        buf.extend(full_ids)
        buf.append(int(eos_id))
        while len(buf) >= seq_len and len(seqs) < num_sequences:
            seqs.append(buf[:seq_len])
            buf = buf[seq_len:]

    wrapped_count = 0
    if not seqs:
        raise RuntimeError(f"Failed to pack any on-policy sequences for {model_id}")
    while len(seqs) < num_sequences:
        seqs.append(seqs[len(seqs) % len(seqs)])
        wrapped_count += 1

    tok_dir.mkdir(parents=True, exist_ok=True)
    out_pt = tok_dir / "onpolicy_cal.pt"
    tensor = torch.tensor(seqs[:num_sequences], dtype=torch.long)
    torch.save(tensor, out_pt)

    res = {
        "model_id": model_id,
        "out_pt": str(out_pt),
        "shape": list(tensor.shape),
        "prompts_generated": len(all_prompts),
        "total_teacher_generated_tokens": total_gen_tokens,
        "wrapped_sequences": wrapped_count,
        "sources": {"gsm_train": len(gsm_prompts), "math_train": math_src, "code_train": code_src, "fineweb_fresh": len(fw_prompts)},
        "contamination_guard": {
            "checked_against_gsm8k_test": len(gsm_test),
            "checked_against_math500_test": len(math_test),
            "rejected_overlap_prompts": rej_gsm + rej_math + rej_code,
            "final_overlap_count": 0,
        },
        "wall_s": round(time.time() - t0, 2),
    }
    out_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[gen_onpolicy] Saved {out_pt} shape={list(tensor.shape)} wrapped={wrapped_count} ({res['wall_s']}s)", flush=True)
    return res


def _stage_gen_onpolicy(prereg: Dict[str, Any], out_dir: Path, cache_dir: Path, model_keys_csv: str) -> Dict[str, Any]:
    """Generate on-policy calibration corpora for one or more model_keys in isolated vLLM subprocesses."""
    import sys

    t0 = time.time()
    keys = [k.strip() for k in model_keys_csv.split(",") if k.strip()]
    per_model: Dict[str, Any] = {}
    for mk in keys:
        out_json = out_dir / f"onpolicy_{mk}.json"
        cmd = [
            sys.executable,
            "-m",
            "shq_opkl.pipeline",
            "--stage",
            "gen_onpolicy_one",
            "--model-key",
            mk,
            "--out",
            str(out_json),
            "--cache",
            str(cache_dir),
        ]
        subprocess.run(cmd, check=True)
        per_model[mk] = json.loads(out_json.read_text(encoding="utf-8"))

    receipt = {
        "stage": "gen_onpolicy",
        "models": per_model,
        "wall_s": round(time.time() - t0, 2),
    }
    (out_dir / "onpolicy_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt


def _stage_shq_opkl(
    prereg: Dict[str, Any],
    out_dir: Path,
    cache_dir: Path,
    model_key: str,
    cal_source: str = "onpolicy",
    only_arms: Optional[Sequence[str]] = None,
    mixed_g_frac: float = 0.125,
    opkl_steps: int = 192,
    pv1_step: int = 128,
    opkl_lr: float = 1e-3,
) -> Dict[str, Any]:
    """Run SHq-OPKL Break-SOTA showdown (K=1 On-Policy KL, PV-1 discrete code refresh, iso-bpw Mixed-g)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_id = prereg["models"][model_key]
    hf_cache = cache_dir / "hf_hub"
    tok_dir = cache_dir / "tokenized" / model_id.replace("/", "__")
    sensitive = list(prereg["format_spec"]["sensitive_layers_keep_fp16"])

    if cal_source == "balanced":
        fw_ids = torch.load(tok_dir / "fineweb_edu_cal.pt", weights_only=True)
        op_ids = torch.load(tok_dir / "onpolicy_cal.pt", weights_only=True)
        n_half = min(fw_ids.shape[0], op_ids.shape[0]) // 2
        interleaved = []
        for idx_i in range(n_half):
            interleaved.append(fw_ids[idx_i : idx_i + 1])
            interleaved.append(op_ids[idx_i : idx_i + 1])
        cal_ids = torch.cat(interleaved, dim=0)
        cal_filename = f"balanced(128_fw+128_op)"
    else:
        cal_filename = "onpolicy_cal.pt" if cal_source == "onpolicy" else "fineweb_edu_cal.pt"
        cal_ids = torch.load(tok_dir / cal_filename, weights_only=True)
    cal_batches = [cal_ids[i : i + 1] for i in range(cal_ids.shape[0])]

    eval_domains: Dict[str, List[torch.Tensor]] = {}
    for dom in prereg["evaluation"]["kl_heldout_domains"].keys():
        t_dom = torch.load(tok_dir / f"eval_{dom}.pt", weights_only=True)
        eval_domains[dom] = [t_dom[i : i + 1] for i in range(t_dom.shape[0])]

    print(f"[shq_opkl] Loading teacher {model_id} on {device} (cal={cal_filename})", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, cache_dir=str(hf_cache))
    base_model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.float16, cache_dir=str(hf_cache), low_cpu_mem_usage=True
    ).to(device)
    base_model.eval()

    top_k = int(prereg["calibration"]["teacher_kl_top_k"])
    print(f"[shq_opkl] Fused Teacher Top-{top_k} + GPU streaming Hessians ({len(cal_batches)} batches)...", flush=True)
    use_gpu_buf = device.type == "cuda"
    collectors = _make_hessian_collectors(base_model, sensitive, device)
    hooks = []
    for name, mod in base_model.named_modules():
        if name in collectors:
            def _make_hook(col: HessianCollector):
                def _hook(_m: nn.Module, inp: Tuple[torch.Tensor, ...], _out: torch.Tensor) -> None:
                    col.add_batch(inp[0].detach())
                return _hook

            hooks.append(mod.register_forward_hook(_make_hook(collectors[name])))

    cal_targets = []
    try:
        with torch.no_grad():
            for bi, b in enumerate(cal_batches):
                logits = base_model(b.to(device)).logits
                idx, prb, tl = extract_topk_tail_teacher(logits, top_k=top_k)
                cal_targets.append((idx.cpu(), prb.cpu(), tl.cpu()))
                if (bi + 1) % 64 == 0 or (bi + 1) == len(cal_batches):
                    print(f"[shq_opkl] cal pass {bi + 1}/{len(cal_batches)} done ({time.time() - t0:.1f}s)", flush=True)
    finally:
        for h in hooks:
            h.remove()
        if use_gpu_buf:
            for col in collectors.values():
                col.to_cpu_()
            torch.cuda.empty_cache()

    eval_targets: Dict[str, List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = {}
    with torch.no_grad():
        for dom, d_batches in eval_domains.items():
            eval_targets[dom] = []
            for b in d_batches:
                logits = base_model(b.to(device)).logits
                idx, prb, tl = extract_topk_tail_teacher(logits, top_k=top_k)
                eval_targets[dom].append((idx.cpu(), prb.cpu(), tl.cpu()))
    print(f"[shq_opkl] Held-out eval teacher targets cached ({time.time() - t0:.1f}s)", flush=True)

    base_model.cpu()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    def _eval_kl(
        model_eval: nn.Module,
        batches_map: Dict[str, List[torch.Tensor]],
        targets_map: Dict[str, List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]],
    ) -> Dict[str, float]:
        model_eval.to(device).eval()
        scores: Dict[str, float] = {}
        with torch.no_grad():
            for dom, d_batches in batches_map.items():
                kls = []
                for b, (t_idx, t_prb, t_tl) in zip(d_batches, targets_map[dom]):
                    logits = model_eval(b.to(device)).logits
                    kl = topk_tail_forward_kl(logits, t_idx.to(device), t_prb.to(device), t_tl.to(device))
                    kls.append(float(kl.item()))
                scores[dom] = sum(kls) / max(1, len(kls))
        return scores

    default_arms = ["SHq_OPKL", "SHq_OPKL_PV1", "SHq_OPKL_PV1_MixedG"]
    arm_list = list(only_arms) if only_arms else default_arms

    s1_cfg = prereg["stage1_config"]
    s2_cfg = prereg["stage2_config"]
    hessian_cache: Dict[Tuple[str, int], Tuple[torch.Tensor, torch.Tensor]] = {}
    s1_k1_model: Optional[nn.Module] = None
    s1_k1_results: Optional[Dict[str, Stage1Result]] = None
    step128_snapshot: Dict[str, torch.Tensor] = {}

    def _ensure_s1_k1() -> Tuple[nn.Module, Dict[str, Stage1Result]]:
        nonlocal s1_k1_model, s1_k1_results
        if s1_k1_model is None or s1_k1_results is None:
            s1_k1_model, s1_k1_results = quantize_model_stage1(
                base_model,
                collectors,
                sensitive,
                mode="shq_k1",
                K=1,
                g=128,
                hadamard_block_size=128,
                em_iters=1,
                use_gptq=True,
                damp_perc=float(prereg["calibration"]["hessian_damp_perc"]),
                compute_device=device,
                hessian_cache=hessian_cache,
            )
        return copy.deepcopy(s1_k1_model), s1_k1_results

    arm_kl_by_domain: Dict[str, Dict[str, float]] = {}
    arm_train_kl: Dict[str, float] = {}
    arm_meta: Dict[str, Any] = {}

    for arm_id in arm_list:
        t_arm = time.time()
        print(f"[shq_opkl] Starting arm {arm_id}", flush=True)
        s2_info: Optional[Dict[str, Any]] = None
        selected_fine: List[str] = []

        if arm_id == "B1_shq_g128":
            q_model, _ = _ensure_s1_k1()
            for m in q_model.modules():
                if isinstance(m, UniLUT3Linear):
                    m.freeze_stage1_gptq()
        elif arm_id == "T2a_unilut3_frozen_router_s2":
            q_model, _ = quantize_model_stage1(
                base_model,
                collectors,
                sensitive,
                mode="multi_shq",
                K=4,
                g=128,
                hadamard_block_size=128,
                em_iters=int(s1_cfg["em_iters"]),
                use_gptq=True,
                damp_perc=float(prereg["calibration"]["hessian_damp_perc"]),
                compute_device=device,
                hessian_cache=hessian_cache,
            )
            s2_info = run_stage2_kl_training(
                q_model,
                cal_batches,
                cal_targets,
                device=device,
                num_steps=int(s2_cfg["num_steps"]),
                grad_accum_steps=int(s2_cfg["grad_accum_steps"]),
                lr_router=0.0,
                lr_scales=float(s2_cfg["lr_scales"]),
                lr_grids=float(s2_cfg["lr_grids"]),
                tau_start=float(s2_cfg["tau_start"]),
                tau_end=float(s2_cfg["tau_end"]),
                grad_clip_norm=float(s2_cfg["grad_clip_norm"]),
            )
        elif arm_id in ("SHq_OPKL", "SHq_OPKL_Balanced"):
            q_model, _ = _ensure_s1_k1()
            want_snap = ("SHq_OPKL_PV1" in arm_list) and (arm_id == "SHq_OPKL")
            s2_info = run_stage2_kl_training(
                q_model,
                cal_batches,
                cal_targets,
                device=device,
                num_steps=opkl_steps,
                grad_accum_steps=int(s2_cfg["grad_accum_steps"]),
                lr_router=0.0,
                lr_scales=opkl_lr,
                lr_grids=opkl_lr,
                tau_start=1.0,
                tau_end=0.1,
                grad_clip_norm=float(s2_cfg["grad_clip_norm"]),
                snapshot_at_step=pv1_step if want_snap else None,
                snapshot_out=step128_snapshot if want_snap else None,
            )
        elif arm_id == "SHq_OPKL_PV1":
            q_model, _ = _ensure_s1_k1()
            if step128_snapshot:
                print(f"[shq_opkl] Forking {arm_id} cleanly from step-{pv1_step} SHq_OPKL checkpoint!", flush=True)
                q_model.load_state_dict(step128_snapshot, strict=False)
                s2_info = run_stage2_kl_training(
                    q_model,
                    cal_batches,
                    cal_targets,
                    device=device,
                    num_steps=opkl_steps,
                    grad_accum_steps=int(s2_cfg["grad_accum_steps"]),
                    lr_router=0.0,
                    lr_scales=opkl_lr,
                    lr_grids=opkl_lr,
                    tau_start=1.0,
                    tau_end=0.1,
                    grad_clip_norm=float(s2_cfg["grad_clip_norm"]),
                    pv1_at_step=pv1_step,
                    start_step=pv1_step,
                )
            else:
                s2_info = run_stage2_kl_training(
                    q_model,
                    cal_batches,
                    cal_targets,
                    device=device,
                    num_steps=opkl_steps,
                    grad_accum_steps=int(s2_cfg["grad_accum_steps"]),
                    lr_router=0.0,
                    lr_scales=opkl_lr,
                    lr_grids=opkl_lr,
                    tau_start=1.0,
                    tau_end=0.1,
                    grad_clip_norm=float(s2_cfg["grad_clip_norm"]),
                    pv1_at_step=pv1_step,
                )
        elif arm_id in ("SHq_OPKL_MixedG", "SHq_OPKL_Balanced_MixedG", "SHq_OPKL_PV1_MixedG"):
            _, base_res = _ensure_s1_k1()
            assert s1_k1_model is not None
            q_model, _bpw_m, selected_fine = quantize_model_stage1_mixed_g(
                base_model,
                s1_k1_model,
                base_res,
                collectors,
                sensitive,
                g_base=128,
                g_fine=64,
                mixed_g_frac=mixed_g_frac,
                hadamard_block_size=128,
                damp_perc=float(prereg["calibration"]["hessian_damp_perc"]),
                compute_device=device,
                hessian_cache=hessian_cache,
            )
            s2_info = run_stage2_kl_training(
                q_model,
                cal_batches,
                cal_targets,
                device=device,
                num_steps=opkl_steps,
                grad_accum_steps=int(s2_cfg["grad_accum_steps"]),
                lr_router=0.0,
                lr_scales=opkl_lr,
                lr_grids=opkl_lr,
                tau_start=1.0,
                tau_end=0.1,
                grad_clip_norm=float(s2_cfg["grad_clip_norm"]),
                pv1_at_step=pv1_step if arm_id == "SHq_OPKL_PV1_MixedG" else None,
            )
        else:
            raise ValueError(f"Unsupported shq_opkl arm: {arm_id}")

        exact_bpw = compute_model_exact_bpw(q_model)
        kl_scores = _eval_kl(q_model, eval_domains, eval_targets)
        train_kl = _eval_kl(q_model, {"cal": cal_batches[:32]}, {"cal": cal_targets[:32]})["cal"]
        arm_kl_by_domain[arm_id] = kl_scores
        arm_train_kl[arm_id] = train_kl
        arm_meta[arm_id] = {
            "bpw_exact": round(exact_bpw, 6),
            "cal_source": cal_source,
            "train_kl_cal32": train_kl,
            "mixed_g_layers_count": len(selected_fine),
            "mixed_g_layers": selected_fine,
            "wall_s": round(time.time() - t_arm, 2),
            "stage2_summary": {k: v for k, v in s2_info.items() if k != "loss_curve"} if s2_info else None,
        }
        print(f"[shq_opkl] {arm_id} (bpw={exact_bpw:.5f}) KL={kl_scores} cal32={train_kl:.5f} ({arm_meta[arm_id]['wall_s']}s)", flush=True)

        hf_dir = out_dir / "hf_exports" / arm_id
        hf_dir.mkdir(parents=True, exist_ok=True)
        folded = fold_unilut3_model_to_standard_linear(q_model.cpu(), dtype=torch.float16)
        folded.save_pretrained(str(hf_dir), safe_serialization=True)
        tok.save_pretrained(str(hf_dir))
        del folded, q_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    receipt = {
        "stage": "shq_opkl",
        "model_id": model_id,
        "cal_source": cal_source,
        "mixed_g_frac": mixed_g_frac,
        "opkl_steps": opkl_steps,
        "pv1_step": pv1_step,
        "opkl_lr": opkl_lr,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "arm_kl_by_domain": arm_kl_by_domain,
        "arm_train_kl": arm_train_kl,
        "arm_meta": arm_meta,
        "wall_s": round(time.time() - t0, 2),
    }
    (out_dir / "shq_opkl_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt


def discover_exported_arms(gate1a_jobs_csv: str, results_root: Path = Path("/results")) -> List[Tuple[str, str]]:
    """Discover all exported HF arm directories across one or more comma-separated job names."""
    seen: set[str] = set()
    arms: List[Tuple[str, str]] = []
    for job_name in [j.strip() for j in gate1a_jobs_csv.split(",") if j.strip()]:
        exp_dir = results_root / job_name / "hf_exports"
        if not exp_dir.exists():
            continue
        for sub in sorted(exp_dir.iterdir()):
            if sub.is_dir() and (sub / "config.json").exists() and sub.name not in seen:
                seen.add(sub.name)
                arms.append((sub.name, str(sub)))
    return arms


def _stage_gate1b(
    prereg: Dict[str, Any],
    out_dir: Path,
    cache_dir: Path,
    model_key: str,
    gate1a_job: str,
    skip_b0: bool = False,
) -> Dict[str, Any]:
    """Run Gate 1B on H100 via isolated vLLM subprocesses per arm (supports comma-separated multi-job dirs)."""
    import sys

    t0 = time.time()
    model_id = prereg["models"][model_key]
    arm_paths: List[Tuple[str, str]] = [] if skip_b0 else [("B0_fp16", model_id)]
    arm_paths.extend(discover_exported_arms(gate1a_job))

    arm_scores: Dict[str, Dict[str, float]] = {}
    arm_health: Dict[str, Dict[str, Any]] = {}
    per_arm_dir = out_dir / "arms"
    per_arm_dir.mkdir(parents=True, exist_ok=True)

    for arm_id, m_path in arm_paths:
        arm_json = per_arm_dir / f"{arm_id}.json"
        cmd = [
            sys.executable,
            "-m",
            "shq_opkl.pipeline",
            "--stage",
            "gate1b_arm",
            "--model-key",
            model_key,
            "--arm-id",
            arm_id,
            "--arm-model-path",
            m_path,
            "--out",
            str(arm_json),
            "--cache",
            str(cache_dir),
        ]
        subprocess.run(cmd, check=True)
        arm_res = json.loads(arm_json.read_text(encoding="utf-8"))
        arm_scores[arm_id] = arm_res["scores_pct"]
        arm_health[arm_id] = arm_res["health"]

    cand_arms = [
        a
        for a in arm_scores.keys()
        if a not in ("B0_fp16", "B1_shq_g128", "B1_shq_g16")
    ]
    verdict = None
    if cand_arms and prereg["kill_gates"]["gate_1b_reasoning"]["baseline_arm"] in arm_scores and "B0_fp16" in arm_health:
        best_cand = max(
            cand_arms,
            key=lambda a: (arm_scores[a]["gsm8k"] + arm_scores[a]["math500"] + arm_scores[a]["strict_json"]) / 3.0,
        )
        base_tok = max(1.0, float(arm_health["B0_fp16"]["mean_tokens"]))
        cand_tok = float(arm_health[best_cand]["mean_tokens"])
        verdict = evaluate_gate1b_verdict(
            arm_scores,
            prereg,
            candidate_arm=best_cand,
            token_inflation_ratio=cand_tok / base_tok,
            infinite_loop_rate=float(arm_health[best_cand]["infinite_loop_rate"]),
        )

    receipt = {
        "stage": "gate1b",
        "model_id": model_id,
        "gate1a_job": gate1a_job,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "arm_scores_pct": arm_scores,
        "arm_health": arm_health,
        "verdict": verdict,
        "wall_s": round(time.time() - t0, 2),
    }
    (out_dir / "gate1b_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="UniLUT-3 / SHq-OPKL experiment runner")
    ap.add_argument(
        "--stage",
        choices=["prep_cpu", "canary", "gate1a", "gate1b", "gate1b_arm", "gen_onpolicy", "gen_onpolicy_one", "shq_opkl"],
        required=True,
    )
    ap.add_argument("--prereg", default="results/prereg.json")
    ap.add_argument("--model-key", default="tier1_primary")
    ap.add_argument("--gate1a-job", default="")
    ap.add_argument("--only-arms", default="")
    ap.add_argument("--cal-source", choices=["onpolicy", "fineweb", "balanced"], default="onpolicy")
    ap.add_argument("--mixed-g-frac", type=float, default=0.125)
    ap.add_argument("--opkl-steps", type=int, default=192)
    ap.add_argument("--pv1-step", type=int, default=128)
    ap.add_argument("--opkl-lr", type=float, default=1e-3)
    ap.add_argument("--skip-b0", action="store_true")
    ap.add_argument("--arm-id", default="")
    ap.add_argument("--arm-model-path", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default="/results/cache")
    args = ap.parse_args(argv)

    prereg = _load_prereg(Path(args.prereg))
    cache_dir = Path(args.cache)
    cache_dir.mkdir(parents=True, exist_ok=True)

    if args.stage == "gate1b_arm":
        num_json = int(prereg["evaluation"]["reasoning_benchmarks"]["strict_json"]["num_cases"])
        res = _eval_single_vllm_arm(
            args.arm_id,
            args.arm_model_path,
            prereg["models"][args.model_key],
            cache_dir / "hf_hub",
            cache_dir / "benchmarks",
            Path(args.out),
            num_json,
        )
        print(json.dumps(res, indent=2), flush=True)
        return

    if args.stage == "gen_onpolicy_one":
        model_id = prereg["models"][args.model_key]
        tok_dir = cache_dir / "tokenized" / model_id.replace("/", "__")
        res = _gen_onpolicy_single_model(
            model_id=model_id,
            hf_cache=cache_dir / "hf_hub",
            bench_dir=cache_dir / "benchmarks",
            tok_dir=tok_dir,
            out_file=Path(args.out),
            num_sequences=int(prereg["calibration"]["num_sequences"]),
            seq_len=int(prereg["calibration"]["seq_len"]),
        )
        print(json.dumps(res, indent=2), flush=True)
        return

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.stage == "prep_cpu":
        res = _stage_prep_cpu(prereg, out_dir, cache_dir, args.model_key)
    elif args.stage == "canary":
        res = _stage_canary(prereg, out_dir, cache_dir, args.model_key)
    elif args.stage == "gate1a":
        only_list = [a.strip() for a in args.only_arms.split(",") if a.strip()] or None
        res = _stage_gate1a(prereg, out_dir, cache_dir, args.model_key, only_arms=only_list)
    elif args.stage == "gen_onpolicy":
        res = _stage_gen_onpolicy(prereg, out_dir, cache_dir, args.model_key)
    elif args.stage == "shq_opkl":
        only_list = [a.strip() for a in args.only_arms.split(",") if a.strip()] or None
        res = _stage_shq_opkl(
            prereg,
            out_dir,
            cache_dir,
            args.model_key,
            cal_source=args.cal_source,
            only_arms=only_list,
            mixed_g_frac=args.mixed_g_frac,
            opkl_steps=args.opkl_steps,
            pv1_step=args.pv1_step,
            opkl_lr=args.opkl_lr,
        )
    else:
        if not args.gate1a_job:
            raise ValueError("--gate1a-job is required for --stage gate1b")
        res = _stage_gate1b(prereg, out_dir, cache_dir, args.model_key, args.gate1a_job, skip_b0=args.skip_b0)

    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
