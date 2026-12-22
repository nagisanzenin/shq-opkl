"""Evaluation harness for UniLUT-3: Top-K+Tail KL, reasoning extractors, strict JSON, and Kill Gates."""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import jsonschema
import torch
import torch.nn.functional as F


@torch.no_grad()
def extract_topk_tail_teacher(
    logits: torch.Tensor,
    top_k: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract compact Top-K + Tail-Bucket FP16 teacher targets from logits (..., V).

    Returns:
        topk_indices: int32 (..., K)
        topk_probs: float16 (..., K)
        tail_prob: float16 (..., 1)
    """
    vocab_size = logits.shape[-1]
    k = min(top_k, vocab_size)
    probs = F.softmax(logits.float(), dim=-1)
    topk_probs, topk_indices = torch.topk(probs, k=k, dim=-1)
    tail_prob = (1.0 - topk_probs.sum(dim=-1, keepdim=True)).clamp(min=0.0)
    return (
        topk_indices.to(torch.int32),
        topk_probs.to(torch.float16),
        tail_prob.to(torch.float16),
    )


def topk_tail_forward_kl(
    student_logits: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_probs: torch.Tensor,
    tail_prob: torch.Tensor,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Differentiable Top-K + Tail-Bucket Forward KL(P_teacher || Q_student) in FP32."""
    log_q = F.log_softmax(student_logits.float(), dim=-1)
    idx = topk_indices.long()
    log_q_top = log_q.gather(dim=-1, index=idx)

    # Numerically safe tail probability Q_tail = max(1 - sum_{v in top_k} Q(v), eps)
    q_top_sum = log_q_top.exp().sum(dim=-1, keepdim=True)
    q_tail = (1.0 - q_top_sum).clamp(min=eps)

    p_top = topk_probs.float().clamp(min=0.0)
    p_tail = tail_prob.float().clamp(min=0.0)

    # Renormalize slightly in case of FP16 rounding so P_top + P_tail == 1
    p_total = (p_top.sum(dim=-1, keepdim=True) + p_tail).clamp(min=eps)
    p_top = p_top / p_total
    p_tail = p_tail / p_total

    p_top_safe = p_top.clamp(min=eps)
    p_tail_safe = p_tail.clamp(min=eps)

    kl_top = torch.where(
        p_top > 0.0,
        p_top * (p_top_safe.log() - log_q_top),
        torch.zeros_like(p_top),
    ).sum(dim=-1)

    kl_tail = torch.where(
        p_tail > 0.0,
        p_tail * (p_tail_safe.log() - q_tail.log()),
        torch.zeros_like(p_tail),
    ).squeeze(-1)

    return (kl_top + kl_tail).mean()


def exact_full_vocab_forward_kl(
    teacher_logits: torch.Tensor,
    student_logits: torch.Tensor,
) -> torch.Tensor:
    """Exact full-vocabulary Forward KL(P_teacher || Q_student) in FP32."""
    log_p = F.log_softmax(teacher_logits.float(), dim=-1)
    log_q = F.log_softmax(student_logits.float(), dim=-1)
    p = log_p.exp()
    return (p * (log_p - log_q)).sum(dim=-1).mean()


# ---------------------------------------------------------------------------
# Reasoning & Strict JSON Evaluation
# ---------------------------------------------------------------------------

_NUM_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")


def extract_gsm8k_answer(text: str) -> Optional[str]:
    """Extract normalized final numeric answer from GSM8K completion."""
    if "####" in text:
        tail = text.split("####")[-1]
        m = _NUM_RE.search(tail)
        if m:
            return _normalize_number(m.group(0))
    matches = _NUM_RE.findall(text)
    if not matches:
        return None
    return _normalize_number(matches[-1])


def _normalize_number(raw: str) -> str:
    cleaned = raw.replace(",", "").replace("$", "").strip()
    if "." in cleaned:
        cleaned = cleaned.rstrip("0").rstrip(".")
    return cleaned or "0"


def extract_math_boxed(text: str) -> Optional[str]:
    """Extract the contents of the last balanced \\boxed{...} expression."""
    marker = "\\boxed{"
    idx = text.rfind(marker)
    if idx == -1:
        return None
    i = idx + len(marker)
    depth = 1
    out: List[str] = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
            out.append(ch)
        elif ch == "}":
            depth -= 1
            if depth > 0:
                out.append(ch)
        else:
            out.append(ch)
        i += 1
    if depth != 0:
        return None
    return "".join(out).strip()


def build_strict_json_benchmark(num_cases: int = 200) -> List[Dict[str, Any]]:
    """Generate deterministic structured-output prompts paired with strict JSON Schemas."""
    schema_templates = [
        {
            "family": "incident_ticket",
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["ticket_id", "severity", "service", "affected_hosts", "mitigated"],
                "properties": {
                    "ticket_id": {"type": "string", "pattern": "^INC-[0-9]{4}$"},
                    "severity": {"type": "string", "enum": ["SEV1", "SEV2", "SEV3", "SEV4"]},
                    "service": {"type": "string", "minLength": 2},
                    "affected_hosts": {"type": "integer", "minimum": 0},
                    "mitigated": {"type": "boolean"},
                },
            },
            "prompt_fn": lambda idx: (
                f"Return ONLY a valid JSON object (no markdown fences) for incident INC-{1000 + idx}: "
                f"severity={'SEV' + str((idx % 4) + 1)}, service=edge-proxy-{idx % 7}, "
                f"affected_hosts={(idx * 3) % 25}, mitigated={'true' if idx % 2 == 0 else 'false'}."
            ),
        },
        {
            "family": "tool_call",
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["tool", "arguments", "timeout_ms"],
                "properties": {
                    "tool": {"type": "string", "enum": ["sql_query", "http_get", "kv_put"]},
                    "arguments": {
                        "type": "object",
                        "required": ["target", "dry_run"],
                        "properties": {
                            "target": {"type": "string", "minLength": 1},
                            "dry_run": {"type": "boolean"},
                        },
                        "additionalProperties": False,
                    },
                    "timeout_ms": {"type": "integer", "minimum": 100, "maximum": 60000},
                },
            },
            "prompt_fn": lambda idx: (
                f"Return ONLY a valid JSON object (no markdown fences) for a tool call with "
                f"tool={['sql_query', 'http_get', 'kv_put'][idx % 3]}, "
                f"arguments.target=node_{idx}, arguments.dry_run={'true' if idx % 3 == 0 else 'false'}, "
                f"timeout_ms={500 + (idx % 20) * 250}."
            ),
        },
        {
            "family": "invoice_line",
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["invoice_no", "currency", "items", "total"],
                "properties": {
                    "invoice_no": {"type": "string", "minLength": 4},
                    "currency": {"type": "string", "enum": ["USD", "EUR", "JPY"]},
                    "items": {
                        "type": "array",
                        "minItems": 1,
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["sku", "qty", "unit_price"],
                            "properties": {
                                "sku": {"type": "string"},
                                "qty": {"type": "integer", "minimum": 1},
                                "unit_price": {"type": "number", "minimum": 0},
                            },
                        },
                    },
                    "total": {"type": "number", "minimum": 0},
                },
            },
            "prompt_fn": lambda idx: (
                f"Return ONLY a valid JSON object (no markdown fences) for invoice INV-{2000 + idx} in "
                f"{['USD', 'EUR', 'JPY'][idx % 3]} with 1 item sku=SKU-{idx % 99:02d}, "
                f"qty={(idx % 5) + 1}, unit_price=10.5, total={((idx % 5) + 1) * 10.5:.1f}."
            ),
        },
        {
            "family": "route_config",
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["path", "methods", "rate_limit_rps", "auth_required"],
                "properties": {
                    "path": {"type": "string", "pattern": "^/"},
                    "methods": {
                        "type": "array",
                        "minItems": 1,
                        "items": {"type": "string", "enum": ["GET", "POST", "PUT", "DELETE"]},
                    },
                    "rate_limit_rps": {"type": "integer", "minimum": 1},
                    "auth_required": {"type": "boolean"},
                },
            },
            "prompt_fn": lambda idx: (
                f"Return ONLY a valid JSON object (no markdown fences) for route /v1/items/{idx % 12}, "
                f"methods=['GET', 'POST'], rate_limit_rps={50 + (idx % 10) * 10}, auth_required=true."
            ),
        },
    ]

    cases: List[Dict[str, Any]] = []
    for i in range(num_cases):
        tpl = schema_templates[i % len(schema_templates)]
        schema_str = json.dumps(tpl["schema"])
        base_prompt = tpl["prompt_fn"](i)
        cases.append(
            {
                "id": f"json_{i:04d}",
                "family": tpl["family"],
                "prompt": f"{base_prompt}\nYou MUST follow this exact JSON Schema (exact field names, no extra keys):\n{schema_str}",
                "schema": tpl["schema"],
            }
        )
    return cases


def _strip_json_fences(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    return s


def evaluate_json_schema_compliance(
    outputs: Sequence[str],
    schemas: Sequence[Mapping[str, Any]],
) -> Dict[str, float]:
    """Validate model outputs against strict JSON Schemas (both raw strict & fence-stripped)."""
    if len(outputs) != len(schemas) or not outputs:
        raise ValueError("outputs and schemas must be non-empty and have equal length")

    n = len(outputs)
    strict_pass = 0
    fenced_pass = 0
    parse_errors = 0
    schema_errors = 0

    for raw, schema in zip(outputs, schemas):
        # Raw strict check (must be pure JSON without extra prose or fences)
        try:
            obj = json.loads(raw.strip())
            jsonschema.validate(instance=obj, schema=schema)
            strict_pass += 1
            fenced_pass += 1
            continue
        except (json.JSONDecodeError, jsonschema.ValidationError):
            pass

        # Fence-stripped check
        cleaned = _strip_json_fences(raw)
        try:
            obj2 = json.loads(cleaned)
        except json.JSONDecodeError:
            parse_errors += 1
            continue
        try:
            jsonschema.validate(instance=obj2, schema=schema)
            fenced_pass += 1
        except jsonschema.ValidationError:
            schema_errors += 1

    return {
        "n": float(n),
        "strict_pass_rate": strict_pass / n,
        "fenced_pass_rate": fenced_pass / n,
        "parse_error_rate": parse_errors / n,
        "schema_error_rate": schema_errors / n,
    }


def analyze_generation_health(
    token_sequences: Sequence[Sequence[int]],
    ngram: int = 16,
    repeat_threshold: int = 5,
) -> Dict[str, float]:
    """Track token length distribution and degenerate n-gram repetition loops."""
    if not token_sequences:
        return {"mean_tokens": 0.0, "p95_tokens": 0.0, "infinite_loop_rate": 0.0}

    lengths = sorted(len(seq) for seq in token_sequences)
    n = len(lengths)
    mean_len = sum(lengths) / n
    p95_idx = min(n - 1, int(0.95 * (n - 1)))
    p95_len = float(lengths[p95_idx])

    loop_count = 0
    for seq in token_sequences:
        if len(seq) >= ngram * repeat_threshold:
            grams = [tuple(seq[i : i + ngram]) for i in range(len(seq) - ngram + 1)]
            if Counter(grams).most_common(1)[0][1] >= repeat_threshold:
                loop_count += 1

    return {
        "mean_tokens": mean_len,
        "p95_tokens": p95_len,
        "infinite_loop_rate": loop_count / n,
    }


def check_vllm_pytorch_logit_match(
    pytorch_logits: torch.Tensor,
    vllm_logits: torch.Tensor,
    max_abs_tol: float = 1e-2,
    min_top1: float = 0.999,
) -> Dict[str, Any]:
    """Verify serving backend (vLLM) matches PyTorch reference logits before Gate 1B."""
    if pytorch_logits.shape != vllm_logits.shape:
        raise ValueError(
            f"Logit shape mismatch: {tuple(pytorch_logits.shape)} vs {tuple(vllm_logits.shape)}"
        )
    diff = (pytorch_logits.float() - vllm_logits.float()).abs()
    max_abs = float(diff.max().item())
    top1_pt = pytorch_logits.argmax(dim=-1)
    top1_vl = vllm_logits.argmax(dim=-1)
    top1_agree = float((top1_pt == top1_vl).float().mean().item())
    passed = (max_abs <= max_abs_tol) and (top1_agree >= min_top1)
    return {
        "passed": passed,
        "max_abs_diff": max_abs,
        "top1_agreement": top1_agree,
        "max_abs_tol": max_abs_tol,
        "min_top1": min_top1,
    }


# ---------------------------------------------------------------------------
# Pre-Registered Kill Gate Evaluators
# ---------------------------------------------------------------------------

def evaluate_gate1a_verdict(
    arm_kl_by_domain: Mapping[str, Mapping[str, float]],
    prereg: Mapping[str, Any],
) -> Dict[str, Any]:
    """Compute automated Gate 1A verdict (STRONG_PASS / PASS / BORDERLINE / KILL)."""
    cfg = prereg["kill_gates"]["gate_1a_kl"]
    base_arm = cfg["baseline_arm"]
    if base_arm not in arm_kl_by_domain:
        raise KeyError(f"Missing baseline arm {base_arm} in results")

    base_kl = arm_kl_by_domain[base_arm]
    domains = list(base_kl.keys())
    arm_reports: Dict[str, Any] = {}
    best_min_red = -1e9
    best_arm = None

    for arm in cfg["candidate_arms"]:
        if arm not in arm_kl_by_domain:
            continue
        red_pct = {}
        for d in domains:
            b = max(float(base_kl[d]), 1e-12)
            c = float(arm_kl_by_domain[arm][d])
            red_pct[d] = 100.0 * (b - c) / b
        min_red = min(red_pct.values())
        mean_red = sum(red_pct.values()) / len(red_pct)
        arm_reports[arm] = {
            "rel_reduction_pct_by_domain": red_pct,
            "min_rel_reduction_pct": min_red,
            "mean_rel_reduction_pct": mean_red,
        }
        if min_red > best_min_red:
            best_min_red = min_red
            best_arm = arm

    if best_min_red >= cfg["strong_pass_rel_kl_reduction_pct"]:
        verdict = "STRONG_PASS"
    elif best_min_red >= cfg["pass_min_rel_kl_reduction_pct_all_domains"]:
        verdict = "PASS"
    elif best_min_red < cfg["kill_below_rel_kl_reduction_pct"]:
        verdict = "KILL"
    else:
        verdict = "BORDERLINE"

    return {
        "gate": "Gate 1A (3-Domain Held-Out KL)",
        "verdict": verdict,
        "best_candidate_arm": best_arm,
        "best_min_rel_reduction_pct": best_min_red,
        "arms": arm_reports,
    }


def evaluate_gate1b_verdict(
    arm_scores_pct: Mapping[str, Mapping[str, float]],
    prereg: Mapping[str, Any],
    candidate_arm: str,
    token_inflation_ratio: float = 1.0,
    infinite_loop_rate: float = 0.0,
) -> Dict[str, Any]:
    """Compute automated Gate 1B reasoning/JSON verdict."""
    cfg = prereg["kill_gates"]["gate_1b_reasoning"]
    base_arm = cfg["baseline_arm"]
    peer_arm = cfg["external_peer_arm"]

    tasks = ["gsm8k", "math500", "strict_json"]
    cand_avg = sum(float(arm_scores_pct[candidate_arm][t]) for t in tasks) / len(tasks)
    base_avg = sum(float(arm_scores_pct[base_arm][t]) for t in tasks) / len(tasks)
    delta_shq = cand_avg - base_avg

    delta_peer = None
    if peer_arm in arm_scores_pct:
        peer_avg = sum(float(arm_scores_pct[peer_arm][t]) for t in tasks) / len(tasks)
        delta_peer = cand_avg - peer_avg

    health_ok = (
        token_inflation_ratio <= cfg["max_mean_token_inflation_ratio"]
        and infinite_loop_rate <= cfg["max_infinite_loop_rate"]
    )
    if not health_ok:
        verdict = "KILL_DEGENERATE_OUTPUT"
    elif delta_shq >= cfg["pass_min_avg_delta_pp_vs_shq"] and (
        delta_peer is None or delta_peer >= cfg["pass_min_avg_delta_pp_vs_iq3_xxs"]
    ):
        verdict = "PASS"
    elif delta_shq < cfg["kill_below_avg_delta_pp_vs_shq"]:
        verdict = "KILL"
    else:
        verdict = "BORDERLINE"

    return {
        "gate": "Gate 1B (Reasoning + Strict JSON)",
        "verdict": verdict,
        "candidate_arm": candidate_arm,
        "candidate_avg_pct": cand_avg,
        "baseline_avg_pct": base_avg,
        "delta_vs_shq_pp": delta_shq,
        "delta_vs_iq3_xxs_pp": delta_peer,
        "token_inflation_ratio": token_inflation_ratio,
        "infinite_loop_rate": infinite_loop_rate,
    }
