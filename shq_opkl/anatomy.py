"""Mechanistic anatomy of the KL-to-Reasoning Inversion (K=4 vs K=1).

Measures on teacher-forced reasoning trajectories (GSM8K test):
1. Token-class stratified Forward KL, top-1 flip rate, and margin erosion:
   - numeric_operator (digits, arithmetic operators, ####, decimals)
   - prose_word (alphabetic tokens)
   - structural_punct (newlines, brackets, punctuation)
2. Entropy-regime stratified KL & flip rate:
   - deterministic/sharp tokens (teacher top-1 prob >= 0.90)
   - moderate-entropy tokens (0.50 <= p_top1 < 0.90)
   - high-entropy tokens (p_top1 < 0.50)
3. Layer-wise residual-stream activation L2 drift and projection-wise weight distortion
   (overall relative Frobenius error + top-1% outlier weight error).
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_NUMERIC_OP_RE = re.compile(r"^[\s0-9+\-*/=^%$.,#]+$")
_ALPHA_RE = re.compile(r"[A-Za-z]")


def classify_token_string(tok_str: str) -> str:
    """Classify a decoded token piece into numeric_operator, prose_word, or structural_punct."""
    s = tok_str.strip()
    if not s:
        return "structural_punct"
    if any(ch.isdigit() for ch in s) or s in ("+", "-", "*", "/", "=", "==", "!=", "<", ">", "%", "####", "×", "÷"):
        return "numeric_operator"
    if _NUMERIC_OP_RE.match(s) and any(ch in "0123456789+-*/=#" for ch in s):
        return "numeric_operator"
    if _ALPHA_RE.search(s):
        return "prose_word"
    return "structural_punct"


@torch.no_grad()
def analyze_weight_distortion(
    teacher_model: nn.Module,
    student_model: nn.Module,
    sensitive_substrings: Sequence[str] = ("embed_tokens", "lm_head", "norm", "layernorm", "rotary_emb"),
) -> Dict[str, Any]:
    """Compare per-projection overall weight error vs top-1% outlier weight error."""
    t_mods = dict(teacher_model.named_modules())
    s_mods = dict(student_model.named_modules())

    proj_stats: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    layer_stats: List[Dict[str, Any]] = []

    for name, t_mod in t_mods.items():
        if not isinstance(t_mod, nn.Linear):
            continue
        low = name.lower()
        if any(sub in low for sub in sensitive_substrings):
            continue
        s_mod = s_mods.get(name)
        if not isinstance(s_mod, nn.Linear):
            continue

        wt = t_mod.weight.detach().float()
        ws = s_mod.weight.detach().float().to(wt.device)
        diff = wt - ws
        rel_frob = float((diff.norm() / wt.norm().clamp(min=1e-12)).item())

        # Top-1% magnitude outlier weight relative L2 error
        abs_w = wt.abs().reshape(-1)
        k_out = max(1, int(0.01 * abs_w.numel()))
        thresh = torch.topk(abs_w, k=k_out, largest=True, sorted=False).values.min()
        out_mask = wt.abs() >= thresh
        rel_outlier = float((diff[out_mask].norm() / wt[out_mask].norm().clamp(min=1e-12)).item())

        proj_type = name.split(".")[-1]
        proj_stats[proj_type].append((rel_frob, rel_outlier))
        layer_stats.append(
            {
                "name": name,
                "proj": proj_type,
                "rel_frob": round(rel_frob, 5),
                "rel_outlier_top1pct": round(rel_outlier, 5),
            }
        )

    by_proj: Dict[str, Dict[str, float]] = {}
    for proj, vals in proj_stats.items():
        by_proj[proj] = {
            "mean_rel_frob": round(sum(v[0] for v in vals) / len(vals), 5),
            "mean_rel_outlier_top1pct": round(sum(v[1] for v in vals) / len(vals), 5),
            "n_layers": len(vals),
        }

    overall_frob = sum(x["rel_frob"] for x in layer_stats) / max(1, len(layer_stats))
    overall_out = sum(x["rel_outlier_top1pct"] for x in layer_stats) / max(1, len(layer_stats))
    return {
        "overall_mean_rel_frob": round(overall_frob, 5),
        "overall_mean_rel_outlier_top1pct": round(overall_out, 5),
        "by_projection": by_proj,
        "worst_5_layers_by_outlier": sorted(layer_stats, key=lambda x: x["rel_outlier_top1pct"], reverse=True)[:5],
    }


def _find_transformer_blocks(model: nn.Module) -> List[nn.Module]:
    """Locate decoder block ModuleList across Qwen/Llama/TinyTransformerLM architectures."""
    for path in (("model", "layers"), ("transformer", "h"), ("layers",)):
        cur: Any = model
        ok = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and isinstance(cur, (nn.ModuleList, list)):
            return list(cur)
    return []


@torch.no_grad()
def analyze_trajectories_pair(
    teacher_model: nn.Module,
    student_model: nn.Module,
    sequences: Sequence[Tuple[torch.Tensor, int]],
    token_classifier: Callable[[int], str],
    device: torch.device,
) -> Dict[str, Any]:
    """Run teacher-forced trajectory comparison on (input_ids [1, T], prompt_len) pairs."""
    teacher_model.to(device).eval()
    student_model.to(device).eval()

    t_blocks = _find_transformer_blocks(teacher_model)
    s_blocks = _find_transformer_blocks(student_model)
    n_blocks = min(len(t_blocks), len(s_blocks))

    t_acts: List[torch.Tensor] = []
    s_acts: List[torch.Tensor] = []

    def _make_capture(store: List[torch.Tensor]):
        def _hook(_m: nn.Module, _inp: Tuple[torch.Tensor, ...], out: Any) -> None:
            h = out[0] if isinstance(out, tuple) else out
            store.append(h.detach().float())
        return _hook

    t_hooks = [t_blocks[i].register_forward_hook(_make_capture(t_acts)) for i in range(n_blocks)]
    s_hooks = [s_blocks[i].register_forward_hook(_make_capture(s_acts)) for i in range(n_blocks)]

    class_agg: Dict[str, Dict[str, float]] = {
        c: {"count": 0.0, "kl_sum": 0.0, "flip_sum": 0.0, "margin_drop_sum": 0.0}
        for c in ("numeric_operator", "prose_word", "structural_punct", "all")
    }
    entropy_agg: Dict[str, Dict[str, float]] = {
        b: {"count": 0.0, "kl_sum": 0.0, "flip_sum": 0.0}
        for b in ("sharp_p90", "mid_p50_90", "diffuse_lt50")
    }
    layer_rel_l2_sum = [0.0 for _ in range(n_blocks)]
    layer_cos_sum = [0.0 for _ in range(n_blocks)]
    first_flip_positions: List[float] = []
    first_num_flip_positions: List[float] = []
    n_seq_used = 0

    try:
        for seq_ids, prompt_len in sequences:
            seq_ids = seq_ids.to(device)
            if seq_ids.ndim == 1:
                seq_ids = seq_ids.unsqueeze(0)
            seq_len = seq_ids.shape[1]
            if seq_len <= prompt_len + 1:
                continue

            t_acts.clear()
            s_acts.clear()
            t_out = teacher_model(seq_ids)
            s_out = student_model(seq_ids)
            t_logits = (t_out.logits if hasattr(t_out, "logits") else t_out)[0].float()  # (T, V)
            s_logits = (s_out.logits if hasattr(s_out, "logits") else s_out)[0].float()

            # Response token predictions start at index prompt_len - 1 predicting token prompt_len
            start_pos = max(0, prompt_len - 1)
            end_pos = seq_len - 1
            tl = t_logits[start_pos:end_pos]
            sl = s_logits[start_pos:end_pos]
            target_toks = seq_ids[0, start_pos + 1 : end_pos + 1].tolist()

            log_p = F.log_softmax(tl, dim=-1)
            log_q = F.log_softmax(sl, dim=-1)
            p = log_p.exp()
            kl_vec = (p * (log_p - log_q)).sum(dim=-1)  # (L,)

            top2_p, top2_idx = torch.topk(p, k=2, dim=-1)
            t_top1 = top2_idx[:, 0]
            s_top1 = sl.argmax(dim=-1)
            flips = (t_top1 != s_top1).float()

            # Logit margin on teacher's top-1 vs runner-up
            t_margin = tl.gather(-1, top2_idx[:, 0:1]).squeeze(-1) - tl.gather(-1, top2_idx[:, 1:2]).squeeze(-1)
            s_margin = sl.gather(-1, top2_idx[:, 0:1]).squeeze(-1) - sl.gather(-1, top2_idx[:, 1:2]).squeeze(-1)
            margin_drop = t_margin - s_margin

            first_any: Optional[int] = None
            first_num: Optional[int] = None
            L = len(target_toks)
            p1_list = top2_p[:, 0].tolist()
            kl_list = kl_vec.tolist()
            flip_list = flips.tolist()
            md_list = margin_drop.tolist()

            for pos_i, tok_id in enumerate(target_toks):
                cls = token_classifier(int(tok_id))
                kv = float(kl_list[pos_i])
                fv = float(flip_list[pos_i])
                mv = float(md_list[pos_i])
                p1 = float(p1_list[pos_i])

                for bucket in (cls, "all"):
                    class_agg[bucket]["count"] += 1.0
                    class_agg[bucket]["kl_sum"] += kv
                    class_agg[bucket]["flip_sum"] += fv
                    class_agg[bucket]["margin_drop_sum"] += mv

                e_bin = "sharp_p90" if p1 >= 0.90 else ("mid_p50_90" if p1 >= 0.50 else "diffuse_lt50")
                entropy_agg[e_bin]["count"] += 1.0
                entropy_agg[e_bin]["kl_sum"] += kv
                entropy_agg[e_bin]["flip_sum"] += fv

                if fv > 0.5:
                    if first_any is None:
                        first_any = pos_i
                    if cls == "numeric_operator" and first_num is None:
                        first_num = pos_i

            first_flip_positions.append(float(first_any if first_any is not None else L) / max(1.0, float(L)))
            first_num_flip_positions.append(float(first_num if first_num is not None else L) / max(1.0, float(L)))

            # Residual-stream drift on response positions
            if len(t_acts) == n_blocks and len(s_acts) == n_blocks:
                for li in range(n_blocks):
                    ht = t_acts[li][0, start_pos:end_pos]
                    hs = s_acts[li][0, start_pos:end_pos]
                    rel_l2 = float(((ht - hs).norm(dim=-1) / ht.norm(dim=-1).clamp(min=1e-8)).mean().item())
                    cos = float(F.cosine_similarity(ht, hs, dim=-1).mean().item())
                    layer_rel_l2_sum[li] += rel_l2
                    layer_cos_sum[li] += cos

            n_seq_used += 1
    finally:
        for h in t_hooks + s_hooks:
            h.remove()

    def _summarize(agg: Mapping[str, Dict[str, float]]) -> Dict[str, Dict[str, float]]:
        out: Dict[str, Dict[str, float]] = {}
        for k, v in agg.items():
            c = max(1.0, v["count"])
            out[k] = {
                "tokens": int(v["count"]),
                "mean_kl": round(v["kl_sum"] / c, 5),
                "top1_flip_rate_pct": round(100.0 * v["flip_sum"] / c, 3),
            }
            if "margin_drop_sum" in v:
                out[k]["mean_margin_drop"] = round(v["margin_drop_sum"] / c, 4)
        return out

    denom = max(1, n_seq_used)
    return {
        "n_sequences": n_seq_used,
        "by_token_class": _summarize(class_agg),
        "by_entropy_regime": _summarize(entropy_agg),
        "mean_first_flip_rel_pos": round(sum(first_flip_positions) / max(1, len(first_flip_positions)), 4),
        "mean_first_numeric_flip_rel_pos": round(sum(first_num_flip_positions) / max(1, len(first_num_flip_positions)), 4),
        "layer_activation_drift": [
            {
                "layer": li,
                "mean_rel_l2": round(layer_rel_l2_sum[li] / denom, 5),
                "mean_cosine": round(layer_cos_sum[li] / denom, 5),
            }
            for li in range(n_blocks)
        ],
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ap = argparse.ArgumentParser(description="Mechanistic anatomy of K=4 vs K=1 KL-to-reasoning inversion")
    ap.add_argument("--prereg", default="results/prereg.json")
    ap.add_argument("--model-key", default="tier1_primary")
    ap.add_argument("--arms-spec", required=True, help="Comma-separated arm_id=/results/.../hf_exports/... pairs")
    ap.add_argument("--num-samples", type=int, default=64)
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default="/results/cache")
    args = ap.parse_args(argv)

    t0 = time.time()
    prereg = json.loads(Path(args.prereg).read_text(encoding="utf-8"))
    model_id = prereg["models"][args.model_key]
    cache_dir = Path(args.cache)
    hf_cache = cache_dir / "hf_hub"
    bench_dir = cache_dir / "benchmarks"
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tok = AutoTokenizer.from_pretrained(model_id, cache_dir=str(hf_cache))
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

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

    gsm_data = json.loads((bench_dir / "gsm8k_test.json").read_text(encoding="utf-8"))[: args.num_samples]
    prompts = [
        _fmt_prompt(f"Solve this math problem step by step and put the final numeric answer after ####.\n\n{r['question']}")
        for r in gsm_data
    ]

    print(f"[anatomy] Loading FP16 teacher {model_id} on {device}", flush=True)
    teacher = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.float16, cache_dir=str(hf_cache), low_cpu_mem_usage=True
    ).to(device).eval()

    # Generate greedy teacher trajectories in mini-batches of 16 (fast on L40S!)
    sequences: List[Tuple[torch.Tensor, int]] = []
    batch_sz = 16
    print(f"[anatomy] Generating {len(prompts)} greedy FP16 teacher GSM8K trajectories...", flush=True)
    for i in range(0, len(prompts), batch_sz):
        chunk = prompts[i : i + batch_sz]
        enc = tok(chunk, return_tensors="pt", padding=True).to(device)
        inp_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            gen = teacher.generate(
                **enc,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
        for bi in range(gen.shape[0]):
            row = gen[bi]
            # Strip left-padding and trailing pad/eos duplicates
            prompt_mask = enc["attention_mask"][bi]
            pad_left = int((prompt_mask == 0).sum().item())
            clean_prompt_len = inp_len - pad_left
            trimmed = row[pad_left:]
            eos_pos = (trimmed[clean_prompt_len:] == tok.eos_token_id).nonzero(as_tuple=False)
            if eos_pos.numel() > 0:
                trimmed = trimmed[: clean_prompt_len + int(eos_pos[0].item()) + 1]
            sequences.append((trimmed.cpu(), clean_prompt_len))

    tok_class_cache: Dict[int, str] = {}

    def _classify_id(tid: int) -> str:
        if tid not in tok_class_cache:
            tok_class_cache[tid] = classify_token_string(tok.decode([tid], skip_special_tokens=False))
        return tok_class_cache[tid]

    arm_reports: Dict[str, Any] = {}
    pairs = [p.strip() for p in args.arms_spec.split(",") if p.strip()]
    for spec in pairs:
        arm_id, arm_path = spec.split("=", 1)
        print(f"[anatomy] Evaluating arm {arm_id} ({arm_path})...", flush=True)
        student = AutoModelForCausalLM.from_pretrained(
            arm_path, torch_dtype=torch.float16, low_cpu_mem_usage=True
        ).to(device).eval()

        w_dist = analyze_weight_distortion(teacher, student)
        traj = analyze_trajectories_pair(teacher, student, sequences, _classify_id, device)
        arm_reports[arm_id] = {
            "weight_distortion": w_dist,
            "trajectory_anatomy": traj,
        }
        del student
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    receipt = {
        "stage": "anatomy",
        "model_id": model_id,
        "num_gsm8k_trajectories": len(sequences),
        "arms": arm_reports,
        "wall_s": round(time.time() - t0, 2),
    }
    (out_dir / "inversion_anatomy.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps({"stage": "anatomy", "arms": list(arm_reports.keys()), "wall_s": receipt["wall_s"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
