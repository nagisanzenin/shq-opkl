#!/usr/bin/env python3
"""Standalone CLI for SHq-OPKL: 3.125-bit Single-LUT On-Policy KL Post-Training Quantization.

Compresses any HuggingFace causal LLM (Qwen3, Qwen2.5, Llama-3, Mistral, etc.) to
3.125 bpw (K=1 single 16-byte LUT, g=128) or 3.141 bpw (Mixed-g sensitivity allocation)
in ~10-35 minutes on a single 24-48 GB GPU, achieving 4-bit-class reasoning quality.

Example:
  python -m shq_opkl.cli \\
      --model Qwen/Qwen3-1.7B \\
      --cal-tokens /path/to/balanced_cal.pt \\
      --out ./qwen3_1p7b_shq_opkl \\
      --steps 160 --lr 7e-4
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch

from shq_opkl.eval_harness import extract_topk_tail_teacher
from shq_opkl.quantizers import UniLUT3Linear
from shq_opkl.pipeline import (
    _make_hessian_collectors,
    compute_model_exact_bpw,
    fold_unilut3_model_to_standard_linear,
    quantize_model_stage1,
    quantize_model_stage1_mixed_g,
    run_stage2_kl_training,
)


def export_packed_3bit_artifact(q_model: torch.nn.Module, out_path: Path) -> Dict[str, int]:
    """Export compact packed 3-bit integer codes + FP16 scales + 16-byte LUT per quantized layer."""
    tensors: Dict[str, torch.Tensor] = {}
    n_layers = 0
    for name, mod in q_model.named_modules():
        if isinstance(mod, UniLUT3Linear):
            exported = mod.export_hard_64b()
            prefix = name.replace(".", "_")
            tensors[f"{prefix}.lut_fp16"] = exported["grids_fp16"].cpu()
            tensors[f"{prefix}.scales_fp16"] = exported["scales_fp16"].cpu()
            # Pack 8 consecutive 3-bit codes into 3 bytes (exact 3.0 bits/weight on disk!)
            codes = exported["codes_u8"].reshape(-1).to(torch.int32).cpu()
            pad = (-codes.numel()) % 8
            if pad:
                codes = torch.cat([codes, torch.zeros(pad, dtype=torch.int32)])
            c8 = codes.reshape(-1, 8)
            packed24 = (
                c8[:, 0]
                | (c8[:, 1] << 3)
                | (c8[:, 2] << 6)
                | (c8[:, 3] << 9)
                | (c8[:, 4] << 12)
                | (c8[:, 5] << 15)
                | (c8[:, 6] << 18)
                | (c8[:, 7] << 21)
            )
            b0 = (packed24 & 0xFF).to(torch.uint8)
            b1 = ((packed24 >> 8) & 0xFF).to(torch.uint8)
            b2 = ((packed24 >> 16) & 0xFF).to(torch.uint8)
            tensors[f"{prefix}.codes_3bit_packed"] = torch.stack([b0, b1, b2], dim=-1).reshape(-1)
            n_layers += 1

    from safetensors.torch import save_file

    save_file(tensors, str(out_path))
    return {"quantized_layers": n_layers, "packed_bytes": out_path.stat().st_size}


def main(argv: Optional[Sequence[str]] = None) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ap = argparse.ArgumentParser(description="SHq-OPKL standalone 3.125-bit LLM quantizer")
    ap.add_argument("--model", required=True, help="HF model ID or local path (e.g. Qwen/Qwen3-1.7B)")
    ap.add_argument("--cal-tokens", required=True, help="Path to pre-tokenized (N, L) int64 .pt calibration tensor")
    ap.add_argument("--out", required=True, help="Output directory for folded HF model + packed 3-bit artifact")
    ap.add_argument("--group-size", type=int, default=128)
    ap.add_argument("--mixed-g-frac", type=float, default=0.0, help="Fraction of sensitive params upgraded to g=64 (0.125 -> 3.141 bpw)")
    ap.add_argument("--hadamard-block", type=int, default=128)
    ap.add_argument("--steps", type=int, default=160)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=7e-4)
    ap.add_argument("--top-k", type=int, default=128)
    ap.add_argument("--damp-perc", type=float, default=0.01)
    ap.add_argument("--export-folded-hf", action="store_true", default=True)
    ap.add_argument("--cache-dir", default=None)
    args = ap.parse_args(argv)

    t0 = time.time()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sensitive = ["embed_tokens", "lm_head", "norm", "layernorm", "rotary_emb"]

    print(f"[shq-opkl-cli] Loading {args.model} on {device}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model, cache_dir=args.cache_dir)
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, cache_dir=args.cache_dir, low_cpu_mem_usage=True
    ).to(device).eval()

    cal_ids = torch.load(args.cal_tokens, weights_only=True)
    cal_batches = [cal_ids[i : i + 1] for i in range(cal_ids.shape[0])]

    collectors = _make_hessian_collectors(base_model, sensitive, device)
    hooks = []
    for name, mod in base_model.named_modules():
        if name in collectors:
            def _mk(col):
                return lambda _m, inp, _out: col.add_batch(inp[0].detach())
            hooks.append(mod.register_forward_hook(_mk(collectors[name])))

    cal_targets = []
    try:
        with torch.no_grad():
            for b in cal_batches:
                logits = base_model(b.to(device)).logits
                idx, prb, tl = extract_topk_tail_teacher(logits, top_k=args.top_k)
                cal_targets.append((idx.cpu(), prb.cpu(), tl.cpu()))
    finally:
        for h in hooks:
            h.remove()
        for col in collectors.values():
            col.to_cpu_()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    base_model.cpu()
    hessian_cache = {}
    q_model, s1_res = quantize_model_stage1(
        base_model,
        collectors,
        sensitive,
        mode="shq_k1",
        K=1,
        g=args.group_size,
        hadamard_block_size=args.hadamard_block,
        em_iters=1,
        use_gptq=True,
        damp_perc=args.damp_perc,
        compute_device=device,
        hessian_cache=hessian_cache,
    )

    selected_fine: List[str] = []
    if args.mixed_g_frac > 0.0:
        q_model, _, selected_fine = quantize_model_stage1_mixed_g(
            base_model,
            q_model,
            s1_res,
            collectors,
            sensitive,
            g_base=args.group_size,
            g_fine=64,
            mixed_g_frac=args.mixed_g_frac,
            hadamard_block_size=args.hadamard_block,
            damp_perc=args.damp_perc,
            compute_device=device,
            hessian_cache=hessian_cache,
        )

    s2_info = run_stage2_kl_training(
        q_model,
        cal_batches,
        cal_targets,
        device=device,
        num_steps=args.steps,
        grad_accum_steps=args.grad_accum,
        lr_router=0.0,
        lr_scales=args.lr,
        lr_grids=args.lr,
        tau_start=1.0,
        tau_end=0.1,
    )

    exact_bpw = compute_model_exact_bpw(q_model)
    packed_meta = export_packed_3bit_artifact(q_model.cpu(), out_dir / "shq_opkl_packed_3bit.safetensors")

    if args.export_folded_hf:
        hf_dir = out_dir / "folded_fp16_hf"
        hf_dir.mkdir(parents=True, exist_ok=True)
        folded = fold_unilut3_model_to_standard_linear(q_model.cpu(), dtype=torch.float16)
        folded.save_pretrained(str(hf_dir), safe_serialization=True)
        tok.save_pretrained(str(hf_dir))

    summary = {
        "model": args.model,
        "exact_linear_bpw": round(exact_bpw, 6),
        "mixed_g_layers": len(selected_fine),
        "stage2_initial_kl": s2_info["initial_kl"],
        "stage2_final_kl": s2_info["final_kl"],
        "packed_3bit": packed_meta,
        "wall_s": round(time.time() - t0, 2),
    }
    (out_dir / "shq_opkl_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
