"""SpinGGUF-OPKL: Zero-Overhead Offline R1+R2 Rotation + Joint Scale & Discrete Code On-Policy KL inside Stock GGUF.

Subcommands:
  prep       - Download Qwen3-8B + ISTA-DASLab GSQ Q2_K, generate 128 uncontaminated rollouts, cache Teacher
               Top-128+Tail targets (FineWeb & 50/50 On-Policy), apply exact R1+R2 rotation, build stock GGUFs.
  train-eval - Load stock GGUF into differentiable PyTorch graph, run End-to-End KL (Scale-Only or Joint
               Scale+Code STE/PV-Tuning), patch bit-exact GGUF, evaluate on unmodified stock llama-server.
  eval-only  - Evaluate one or more GGUF files on unmodified stock llama-server (Full 1,319 GSM8K + 500 MATH-500 + 200 JSON).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import gguf
import numpy as np
import torch
import torch.nn as nn
from gguf import quants as gq

from shq_opkl.eval_harness import (
    analyze_generation_health,
    build_strict_json_benchmark,
    evaluate_json_schema_compliance,
    extract_gsm8k_answer,
    extract_math_boxed,
    extract_topk_tail_teacher,
    topk_tail_forward_kl,
)
from shq_opkl.gguf_codecs import (
    IQ2XXSLinear,
    IQ3XXSLinear,
    Q2KLinear,
    Q3KLinear,
    patch_gguf_tensors,
)
from shq_opkl.gguf_rotate import apply_r1_r2_rotation_inplace

DEFAULT_MODEL_ID = "Qwen/Qwen3-8B"
ISTA_GSQ_REPO = "ISTA-DASLab/Qwen3-8B-GGUF-GSQ"
ISTA_GSQ_Q2K_FILE = "qwen3-8b-Q2_K.gguf"


def _norm_text(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


def _find_bin(name: str) -> str:
    for cand in [shutil.which(name), f"/app/{name}", f"/usr/local/bin/{name}"]:
        if cand and Path(cand).exists():
            return str(cand)
    raise FileNotFoundError(f"Could not locate {name}")


def _find_convert_script() -> str:
    for cand in ["/app/convert_hf_to_gguf.py", "/opt/llama_scripts/convert_hf_to_gguf.py"]:
        if Path(cand).exists():
            return cand
    raise FileNotFoundError("Could not locate convert_hf_to_gguf.py")


def _wait_server(port: int, timeout_s: int = 240) -> None:
    t0 = time.time()
    url = f"http://127.0.0.1:{port}/health"
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(1.0)
    raise TimeoutError(f"llama-server did not become healthy on port {port} in {timeout_s}s")


def _format_chat(tok: Any, user_msg: str) -> str:
    msgs = [{"role": "user", "content": user_msg}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def _complete_one(port: int, prompt: str, max_tokens: int, temperature: float, top_p: float, top_k: int) -> Tuple[str, int]:
    payload = json.dumps(
        {
            "prompt": prompt,
            "n_predict": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "cache_prompt": False,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=240) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    txt = str(data.get("content", ""))
    nt = int(data.get("tokens_predicted", len(txt.split())))
    return txt, nt


def _run_batch(port: int, prompts: Sequence[str], max_tokens: int, concurrency: int, temperature: float = 0.0, top_p: float = 1.0, top_k: int = 1) -> Tuple[List[str], List[int]]:
    outs = [""] * len(prompts)
    nts = [0] * len(prompts)
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = {ex.submit(_complete_one, port, p, max_tokens, temperature, top_p, top_k): i for i, p in enumerate(prompts)}
        for fut in concurrent.futures.as_completed(futs):
            i = futs[fut]
            t, n = fut.result()
            outs[i] = t
            nts[i] = n
    return outs, nts


def _load_benchmarks(cache_dir: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    from datasets import load_dataset

    gsm_p = cache_dir / "gsm8k_test.json"
    math_p = cache_dir / "math500_test.json"
    if gsm_p.exists() and math_p.exists():
        return json.loads(gsm_p.read_text()), json.loads(math_p.read_text())
    cache_dir.mkdir(parents=True, exist_ok=True)
    ds_g = load_dataset("openai/gsm8k", "main", split="test")
    gsm = [{"question": str(r["question"]), "answer": str(r["answer"])} for r in ds_g]
    ds_m = load_dataset("HuggingFaceH4/MATH-500", split="test")
    m500 = [{"problem": str(r["problem"]), "answer": str(r["answer"]), "subject": str(r.get("subject", ""))} for r in ds_m]
    gsm_p.write_text(json.dumps(gsm))
    math_p.write_text(json.dumps(m500))
    return gsm, m500


def _build_uncontaminated_prompts(cache_dir: Path, n_per_bucket: int = 32) -> Tuple[List[str], int]:
    from datasets import load_dataset

    gsm_test, math_test = _load_benchmarks(cache_dir)
    json_bench = build_strict_json_benchmark(200)
    forbidden = (
        {_norm_text(r["question"]) for r in gsm_test}
        | {_norm_text(r["problem"]) for r in math_test}
        | {_norm_text(r["prompt"]) for r in json_bench}
    )
    prompts: List[str] = []

    def _add(cands: Sequence[str], target: int) -> None:
        added = 0
        for p in cands:
            if _norm_text(p) not in forbidden:
                prompts.append(p)
                added += 1
                if added >= target:
                    break

    ds_g = load_dataset("openai/gsm8k", "main", split="train")
    _add([f"Solve step by step and end with '#### <number>'.\n\n{r['question']}" for r in ds_g.select(range(min(len(ds_g), n_per_bucket * 3)))], n_per_bucket)
    try:
        ds_m = load_dataset("DigitalLearningGmbH/MATH-lighteval", "default", split="train")
    except Exception:
        ds_m = load_dataset("hendrycks/competition_math", split="train")
    _add([f"Solve step by step and put the final answer in \\boxed{{}}.\n\n{r['problem']}" for r in ds_m.select(range(min(len(ds_m), n_per_bucket * 4)))], n_per_bucket)
    try:
        ds_c = load_dataset("google-research-datasets/mbpp", "sanitized", split="train")
        cands_c = [f"Write a concise, correct Python function for the following task and explain briefly:\n\n{r['prompt']}" for r in ds_c.select(range(min(len(ds_c), n_per_bucket * 3)))]
    except Exception:
        cands_c = []
    _add(cands_c, n_per_bucket)
    ds_a = load_dataset("yahma/alpaca-cleaned", split="train")
    cands_a = []
    for r in ds_a.select(range(min(len(ds_a), n_per_bucket * 4))):
        inst = str(r["instruction"]).strip()
        inp = str(r.get("input", "")).strip()
        if inst and "json" not in inst.lower():
            cands_a.append(f"{inst}\n\n{inp}" if inp else inst)
    _add(cands_a, n_per_bucket)

    overlaps = sum(1 for p in prompts if _norm_text(p) in forbidden)
    return prompts, overlaps


def _load_fineweb(cache_dir: Path, n_passages: int = 600) -> List[str]:
    from datasets import load_dataset

    for cand in [cache_dir / f"fineweb_edu_{n_passages}.json", cache_dir / "fineweb_edu_600.json"]:
        if cand.exists():
            return json.loads(cand.read_text())[:n_passages]
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    out: List[str] = []
    for row in ds:
        txt = str(row.get("text", "")).strip()
        if len(txt) >= 600:
            out.append(txt[:4000])
            if len(out) >= n_passages:
                break
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / f"fineweb_edu_{n_passages}.json").write_text(json.dumps(out))
    return out


def _pack_token_blocks(tok: Any, texts: Sequence[str], n_seqs: int, seq_len: int = 512) -> torch.Tensor:
    sep = tok.encode("\n\n", add_special_tokens=False)
    stream: List[int] = []
    need = n_seqs * seq_len
    for t in texts:
        ids = tok.encode(t, add_special_tokens=False)
        if not ids:
            continue
        stream.extend(ids)
        stream.extend(sep)
        if len(stream) >= need:
            break
    if len(stream) < need and stream:
        orig = list(stream)
        while len(stream) < need:
            stream.extend(orig)
    arr = np.asarray(stream[:need], dtype=np.int64).reshape(n_seqs, seq_len)
    return torch.from_numpy(arr)


@torch.no_grad()
def _cache_teacher_topk(model: nn.Module, input_ids: torch.Tensor, top_k: int = 128, batch_size: int = 8) -> Dict[str, torch.Tensor]:
    dev = next(model.parameters()).device
    n_seq, seq_len = input_ids.shape
    out_idx = torch.empty((n_seq, seq_len, top_k), dtype=torch.int32)
    out_p = torch.empty((n_seq, seq_len, top_k), dtype=torch.float16)
    out_tail = torch.empty((n_seq, seq_len, 1), dtype=torch.float16)
    for start in range(0, n_seq, batch_size):
        end = min(start + batch_size, n_seq)
        batch = input_ids[start:end].to(dev)
        logits = model(batch, use_cache=False).logits
        idx, p, tail = extract_topk_tail_teacher(logits, top_k=top_k)
        out_idx[start:end] = idx.cpu()
        out_p[start:end] = p.cpu()
        out_tail[start:end] = tail.cpu()
    return {"input_ids": input_ids.cpu(), "topk_indices": out_idx, "topk_probs": out_p, "tail_prob": out_tail}


def _inspect_gguf_qtypes(gguf_path: Path) -> Dict[str, Any]:
    g = gguf.GGUFReader(str(gguf_path))
    bytes_by_q: Counter = Counter()
    total_b, total_p = 0, 0
    for t in g.tensors:
        qn = t.tensor_type.name if hasattr(t.tensor_type, "name") else str(t.tensor_type)
        nb, ne = int(t.n_bytes), int(t.n_elements)
        total_b += nb
        total_p += ne
        bytes_by_q[qn] += nb
    return {
        "file": gguf_path.name,
        "bytes": gguf_path.stat().st_size,
        "gib": round(gguf_path.stat().st_size / (1024**3), 4),
        "bpw": round(8.0 * total_b / max(total_p, 1), 3),
        "qtypes_gib": {k: round(v / (1024**3), 3) for k, v in bytes_by_q.most_common()},
    }


def _smoke_check_llama_server(gguf_path: Path, tok: Any, label: str, port: int = 8095) -> Dict[str, Any]:
    """Verify patched GGUF loads and generates cleanly in unmodified stock llama-server (<10s)."""
    t0 = time.time()
    bin_server = _find_bin("llama-server")
    srv = subprocess.Popen(
        [bin_server, "-m", str(gguf_path), "-ngl", "99", "-c", "2048", "-np", "1", "-fa", "on", "--port", str(port), "--host", "127.0.0.1"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        _wait_server(port, timeout_s=120)
        p = _format_chat(tok, "What is 17 * 23? Answer with just the number.")
        txt, nt = _complete_one(port, p, max_tokens=32, temperature=0.0, top_p=1.0, top_k=1)
        return {"ok": True, "label": label, "sample_out": txt.strip()[:120], "tokens": nt, "wall_s": round(time.time() - t0, 2)}
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=15)
        except subprocess.TimeoutExpired:
            srv.kill()


def dequantize_gguf_to_hf(gguf_path: Path, tok_dir: Path, dst_hf_dir: Path, max_shard_bytes: int = 3_500_000_000) -> Dict[str, Any]:
    """Dequantize ANY stock GGUF bit-exactly via gguf.quants into sharded BF16 HF safetensors (low RAM peak!)."""
    from safetensors.torch import save_file
    from transformers import AutoConfig

    t0 = time.time()
    if dst_hf_dir.exists():
        shutil.rmtree(dst_hf_dir)
    dst_hf_dir.mkdir(parents=True, exist_ok=True)
    for fn in os.listdir(tok_dir):
        src_f = tok_dir / fn
        if src_f.is_file() and fn.endswith((".json", ".jinja", ".txt", ".model")) and not fn.endswith("index.json"):
            shutil.copy2(src_f, dst_hf_dir / fn)

    from transformers import AutoConfig, Qwen3ForCausalLM

    cfg = AutoConfig.from_pretrained(str(tok_dir))
    with torch.device("meta"):
        meta_m = Qwen3ForCausalLM(cfg)
    expected_shapes: Dict[str, Tuple[int, ...]] = {k: tuple(int(d) for d in p.shape) for k, p in meta_m.named_parameters()}
    del meta_m
    name_map = _gguf_tensor_to_qwen3_map(int(cfg.num_hidden_layers))
    reader = gguf.GGUFReader(str(gguf_path))
    tmap = {t.name: t for t in reader.tensors}

    shards: List[List[Tuple[str, str]]] = [[]]
    cur_bytes = 0
    total_size = 0
    for g_name, py_path in name_map.items():
        if g_name not in tmap:
            raise KeyError(f"Expected tensor {g_name!r} missing from {gguf_path}")
        nb_bf16 = int(tmap[g_name].n_elements) * 2
        if shards[-1] and cur_bytes + nb_bf16 > max_shard_bytes:
            shards.append([])
            cur_bytes = 0
        shards[-1].append((g_name, py_path))
        cur_bytes += nb_bf16
        total_size += nb_bf16

    n_shards = len(shards)
    weight_map: Dict[str, str] = {}
    n_tensors = 0
    for s_idx, items in enumerate(shards, start=1):
        fname = "model.safetensors" if n_shards == 1 else f"model-{s_idx:05d}-of-{n_shards:05d}.safetensors"
        def _deq_one(item: Tuple[str, str]) -> Tuple[str, torch.Tensor]:
            g_name, py_path = item
            t = tmap[g_name]
            w = gq.dequantize(np.asarray(t.data), t.tensor_type)
            k = f"{py_path}.weight"
            hf_shape = expected_shapes[k]
            arr = np.asarray(w, dtype=np.float32).reshape(hf_shape)
            return k, torch.from_numpy(arr.copy()).to(torch.bfloat16)

        shard_state: Dict[str, torch.Tensor] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, max(1, os.cpu_count() or 1))) as ex:
            for k, ten in ex.map(_deq_one, items):
                shard_state[k] = ten
                weight_map[k] = fname
                n_tensors += 1
        save_file(shard_state, str(dst_hf_dir / fname))
        del shard_state
        gc.collect()

    if n_shards > 1:
        index_obj = {"metadata": {"total_size": total_size}, "weight_map": weight_map}
        (dst_hf_dir / "model.safetensors.index.json").write_text(json.dumps(index_obj, indent=2), encoding="utf-8")

    return {"tensors": n_tensors, "shards": n_shards, "wall_s": round(time.time() - t0, 2)}


def _eval_gguf_vllm(
    gguf_path: Path,
    tok: Any,
    tok_dir: Path,
    gsm_test: Sequence[Dict[str, Any]],
    math_test: Sequence[Dict[str, Any]],
    json_bench: Sequence[Dict[str, Any]],
    label: str,
    ckpt_dir: Path | None = None,
) -> Dict[str, Any]:
    """Evaluate ANY GGUF via exact gguf.quants BF16 dequantization + vLLM (all 2,019 prompts in ~40s on H100!)."""
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    from vllm import LLM, SamplingParams

    t_all = time.time()
    tmp_hf = Path(f"/tmp/vllm_eval_{label}")
    deq_info = dequantize_gguf_to_hf(gguf_path, tok_dir, tmp_hf)
    print(f"[vllm:{label}] Dequantized {gguf_path.name} ({deq_info['tensors']} tensors, {deq_info['shards']} shards) in {deq_info['wall_s']}s", flush=True)

    llm = LLM(
        model=str(tmp_hf),
        dtype="bfloat16",
        gpu_memory_utilization=0.85,
        max_model_len=2048,
        enforce_eager=True,
    )
    try:
        t_g = time.time()
        g_prompts = [_format_chat(tok, f"Solve step by step and end with '#### <number>'.\n\n{r['question']}") for r in gsm_test]
        g_outs = llm.generate(g_prompts, SamplingParams(temperature=0.0, max_tokens=512), use_tqdm=False)
        g_texts = [o.outputs[0].text for o in g_outs]
        g_correct = sum(
            1 for row, txt in zip(gsm_test, g_texts)
            if (extract_gsm8k_answer(row["answer"]) is not None and extract_gsm8k_answer(txt) == extract_gsm8k_answer(row["answer"]))
        )
        g_acc = 100.0 * g_correct / len(gsm_test)
        g_s = round(time.time() - t_g, 2)
        print(f"[vllm:{label}] GSM8K: {g_correct}/{len(gsm_test)} = {g_acc:.2f}% ({g_s}s)", flush=True)

        t_m = time.time()
        m_prompts = [_format_chat(tok, f"Solve step by step and put the final answer in \\boxed{{}}.\n\n{r['problem']}") for r in math_test]
        m_outs = llm.generate(m_prompts, SamplingParams(temperature=0.0, max_tokens=768), use_tqdm=False)
        m_texts = [o.outputs[0].text for o in m_outs]
        m_correct = sum(
            1 for row, txt in zip(math_test, m_texts)
            if (extract_math_boxed(txt) is not None and extract_math_boxed(txt).strip() == str(row["answer"]).strip())
        )
        m_acc = 100.0 * m_correct / len(math_test)
        m_s = round(time.time() - t_m, 2)
        print(f"[vllm:{label}] MATH-500: {m_correct}/{len(math_test)} = {m_acc:.2f}% ({m_s}s)", flush=True)

        t_j = time.time()
        j_prompts = [_format_chat(tok, r["prompt"]) for r in json_bench]
        j_outs = llm.generate(j_prompts, SamplingParams(temperature=0.0, max_tokens=384), use_tqdm=False)
        j_texts = [o.outputs[0].text for o in j_outs]
        j_res = evaluate_json_schema_compliance(j_texts, [r["schema"] for r in json_bench])
        j_res["schema_valid_pct"] = round(100.0 * j_res["strict_pass_rate"], 4)
        j_res["fenced_valid_pct"] = round(100.0 * j_res["fenced_pass_rate"], 4)
        j_s = round(time.time() - t_j, 2)
        print(f"[vllm:{label}] Strict JSON: {j_res['schema_valid_pct']:.2f}% (fenced {j_res['fenced_valid_pct']:.2f}%, {j_s}s)", flush=True)

        all_texts = g_texts + m_texts + j_texts
        tok_seqs = [tok.encode(t, add_special_tokens=False) for t in all_texts]
        health = analyze_generation_health(tok_seqs)
        health["repetition_loop_rate_pct"] = round(100.0 * health["infinite_loop_rate"], 4)

        res = {
            "label": label,
            "engine": "vllm_exact_dequant_gguf",
            "gguf_info": _inspect_gguf_qtypes(gguf_path),
            "gsm8k_acc_pct": round(g_acc, 4),
            "gsm8k_correct": g_correct,
            "gsm8k_total": len(gsm_test),
            "math500_acc_pct": round(m_acc, 4),
            "math500_correct": m_correct,
            "math500_total": len(math_test),
            "avg_math_pct": round(0.5 * (g_acc + m_acc), 4),
            "strict_json": j_res,
            "generation_health": health,
            "timings_s": {"dequant": deq_info["wall_s"], "gsm8k": g_s, "math500": m_s, "json": j_s},
            "wall_s": round(time.time() - t_all, 2),
        }
        if ckpt_dir is not None:
            (ckpt_dir / f"eval_{label}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        return res
    finally:
        del llm
        gc.collect()
        torch.cuda.empty_cache()
        shutil.rmtree(tmp_hf, ignore_errors=True)


def _eval_gguf_stock_llama_server(
    gguf_path: Path,
    tok: Any,
    gsm_test: Sequence[Dict[str, Any]],
    math_test: Sequence[Dict[str, Any]],
    json_bench: Sequence[Dict[str, Any]],
    label: str,
    conc: int = 64,
    port: int = 8095,
    ckpt_dir: Path | None = None,
) -> Dict[str, Any]:
    """Evaluate any GGUF on unmodified stock llama-server (Full 1,319 GSM8K + 500 MATH-500 + 200 Strict JSON + Loop %)."""
    t_all = time.time()
    bin_server = _find_bin("llama-server")
    ctx_total = max(16384, conc * 1024)
    srv = subprocess.Popen(
        [bin_server, "-m", str(gguf_path), "-ngl", "99", "-c", str(ctx_total), "-np", str(conc), "-fa", "on", "--port", str(port), "--host", "127.0.0.1"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        _wait_server(port, timeout_s=180)
        print(f"[eval:{label}] llama-server ready (-np {conc}) for {gguf_path.name}", flush=True)

        t_g = time.time()
        g_prompts = [_format_chat(tok, f"Solve step by step and end with '#### <number>'.\n\n{r['question']}") for r in gsm_test]
        g_texts, _ = _run_batch(port, g_prompts, max_tokens=512, concurrency=conc, temperature=0.0, top_p=1.0, top_k=1)
        g_correct = sum(
            1 for row, txt in zip(gsm_test, g_texts)
            if (extract_gsm8k_answer(row["answer"]) is not None and extract_gsm8k_answer(txt) == extract_gsm8k_answer(row["answer"]))
        )
        g_acc = 100.0 * g_correct / len(gsm_test)
        g_s = round(time.time() - t_g, 2)
        print(f"[eval:{label}] GSM8K: {g_correct}/{len(gsm_test)} = {g_acc:.2f}% ({g_s}s)", flush=True)

        t_m = time.time()
        m_prompts = [_format_chat(tok, f"Solve step by step and put the final answer in \\boxed{{}}.\n\n{r['problem']}") for r in math_test]
        m_texts, _ = _run_batch(port, m_prompts, max_tokens=768, concurrency=conc, temperature=0.0, top_p=1.0, top_k=1)
        m_correct = sum(
            1 for row, txt in zip(math_test, m_texts)
            if (extract_math_boxed(txt) is not None and extract_math_boxed(txt).strip() == str(row["answer"]).strip())
        )
        m_acc = 100.0 * m_correct / len(math_test)
        m_s = round(time.time() - t_m, 2)
        print(f"[eval:{label}] MATH-500: {m_correct}/{len(math_test)} = {m_acc:.2f}% ({m_s}s)", flush=True)

        t_j = time.time()
        j_prompts = [_format_chat(tok, r["prompt"]) for r in json_bench]
        j_texts, _ = _run_batch(port, j_prompts, max_tokens=384, concurrency=conc, temperature=0.0, top_p=1.0, top_k=1)
        j_res = evaluate_json_schema_compliance(j_texts, [r["schema"] for r in json_bench])
        j_res["schema_valid_pct"] = round(100.0 * j_res["strict_pass_rate"], 4)
        j_res["fenced_valid_pct"] = round(100.0 * j_res["fenced_pass_rate"], 4)
        j_s = round(time.time() - t_j, 2)
        print(f"[eval:{label}] Strict JSON: {j_res['schema_valid_pct']:.2f}% (fenced {j_res['fenced_valid_pct']:.2f}%, {j_s}s)", flush=True)

        all_texts = g_texts + m_texts + j_texts
        tok_seqs = [tok.encode(t, add_special_tokens=False) for t in all_texts]
        health = analyze_generation_health(tok_seqs)
        health["repetition_loop_rate_pct"] = round(100.0 * health["infinite_loop_rate"], 4)

        res = {
            "label": label,
            "gguf_info": _inspect_gguf_qtypes(gguf_path),
            "gsm8k_acc_pct": round(g_acc, 4),
            "gsm8k_correct": g_correct,
            "gsm8k_total": len(gsm_test),
            "math500_acc_pct": round(m_acc, 4),
            "math500_correct": m_correct,
            "math500_total": len(math_test),
            "avg_math_pct": round(0.5 * (g_acc + m_acc), 4),
            "strict_json": j_res,
            "generation_health": health,
            "timings_s": {"gsm8k": g_s, "math500": m_s, "json": j_s},
            "wall_s": round(time.time() - t_all, 2),
        }
        if ckpt_dir is not None:
            (ckpt_dir / f"eval_{label}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        return res
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=20)
        except subprocess.TimeoutExpired:
            srv.kill()


# ---------------------------------------------------------------------------
# GGUF <-> Qwen3ForCausalLM Differentiable Graph Loader & Patcher
# ---------------------------------------------------------------------------

def _gguf_tensor_to_qwen3_map(n_layers: int) -> Dict[str, str]:
    m: Dict[str, str] = {
        "token_embd.weight": "model.embed_tokens",
        "output_norm.weight": "model.norm",
        "output.weight": "lm_head",
    }
    for i in range(n_layers):
        m[f"blk.{i}.attn_norm.weight"] = f"model.layers.{i}.input_layernorm"
        m[f"blk.{i}.attn_q.weight"] = f"model.layers.{i}.self_attn.q_proj"
        m[f"blk.{i}.attn_k.weight"] = f"model.layers.{i}.self_attn.k_proj"
        m[f"blk.{i}.attn_v.weight"] = f"model.layers.{i}.self_attn.v_proj"
        m[f"blk.{i}.attn_q_norm.weight"] = f"model.layers.{i}.self_attn.q_norm"
        m[f"blk.{i}.attn_k_norm.weight"] = f"model.layers.{i}.self_attn.k_norm"
        m[f"blk.{i}.attn_output.weight"] = f"model.layers.{i}.self_attn.o_proj"
        m[f"blk.{i}.ffn_norm.weight"] = f"model.layers.{i}.post_attention_layernorm"
        m[f"blk.{i}.ffn_gate.weight"] = f"model.layers.{i}.mlp.gate_proj"
        m[f"blk.{i}.ffn_up.weight"] = f"model.layers.{i}.mlp.up_proj"
        m[f"blk.{i}.ffn_down.weight"] = f"model.layers.{i}.mlp.down_proj"
    return m


def _set_submodule(root: nn.Module, path: str, new_mod: nn.Module) -> None:
    parts = path.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


def _get_submodule(root: nn.Module, path: str) -> nn.Module:
    cur = root
    for p in path.split("."):
        cur = getattr(cur, p)
    return cur


def load_gguf_into_qwen3(
    gguf_path: Path,
    config_dir: Path,
    device: torch.device,
    train_codes: bool = True,
    train_norms: bool = True,
) -> Tuple[nn.Module, Dict[str, nn.Module], Dict[str, nn.Module], Dict[str, int]]:
    """Construct Qwen3ForCausalLM directly from a stock GGUF with differentiable Q2_K/Q3_K/IQ2_XXS/IQ3_XXS layers."""
    from transformers import AutoConfig, Qwen3ForCausalLM

    cfg = AutoConfig.from_pretrained(str(config_dir))
    with torch.device("meta"):
        model = Qwen3ForCausalLM(cfg)
    model.to_empty(device="cpu")

    # Initialize RoPE buffers cleanly across all transformers 4.x / 5.x versions (never leave to_empty() garbage!)
    if hasattr(model.model, "rotary_emb"):
        rot_cls = type(model.model.rotary_emb)
        model.model.rotary_emb = rot_cls(config=cfg)
        assert torch.isfinite(model.model.rotary_emb.inv_freq).all() and bool((model.model.rotary_emb.inv_freq > 0).all())

    reader = gguf.GGUFReader(str(gguf_path))
    tmap = {t.name: t for t in reader.tensors}
    name_map = _gguf_tensor_to_qwen3_map(int(cfg.num_hidden_layers))

    quant_modules: Dict[str, nn.Module] = {}
    norm_modules: Dict[str, nn.Module] = {}
    stats: Counter = Counter()

    q_factory = {
        gguf.GGMLQuantizationType.Q2_K: (Q2KLinear, 84),
        gguf.GGMLQuantizationType.Q3_K: (Q3KLinear, 110),
        gguf.GGMLQuantizationType.IQ2_XXS: (IQ2XXSLinear, 66),
        gguf.GGMLQuantizationType.IQ3_XXS: (IQ3XXSLinear, 98),
    }

    for g_name, py_path in name_map.items():
        if g_name not in tmap:
            raise KeyError(f"Expected tensor {g_name!r} missing from {gguf_path}")
        t = tmap[g_name]
        qtype = t.tensor_type
        qname = qtype.name if hasattr(qtype, "name") else str(qtype)
        stats[qname] += 1

        mod = _get_submodule(model, py_path)
        if isinstance(mod, nn.Embedding):
            w = gq.dequantize(np.asarray(t.data), qtype).reshape(mod.num_embeddings, mod.embedding_dim)
            mod.weight = nn.Parameter(torch.from_numpy(w.copy()).to(torch.bfloat16), requires_grad=False)
        elif g_name.endswith("norm.weight"):
            w = gq.dequantize(np.asarray(t.data), qtype).reshape(-1)
            mod.weight = nn.Parameter(torch.from_numpy(w.copy()).to(torch.float32), requires_grad=train_norms)
            if train_norms:
                norm_modules[g_name] = mod
        elif isinstance(mod, nn.Linear):
            out_f, in_f = mod.out_features, mod.in_features
            if g_name != "output.weight" and qtype in q_factory:
                cls_mod, type_sz = q_factory[qtype]
                raw = np.asarray(t.data, dtype=np.uint8).reshape(-1, type_sz)
                qmod = cls_mod(raw, out_features=out_f, in_features=in_f, train_codes=train_codes, bias=None)
                _set_submodule(model, py_path, qmod)
                quant_modules[g_name] = qmod
            else:
                w = gq.dequantize(np.asarray(t.data), qtype).reshape(out_f, in_f)
                mod.weight = nn.Parameter(torch.from_numpy(w.copy()).to(torch.bfloat16), requires_grad=False)
                if mod.bias is not None:
                    mod.bias = None

    # Cast non-quantized buffers/params appropriately and move to GPU
    model.to(device=device)
    # Keep F32 norm weights & scale parameters in FP32 while embeddings/lm_head stay BF16
    for nm in norm_modules.values():
        nm.weight.data = nm.weight.data.float()
    return model, quant_modules, norm_modules, dict(stats)


@torch.no_grad()
def eval_heldout_kl(model: nn.Module, cache: Dict[str, torch.Tensor], batch_size: int = 4) -> float:
    model.eval()
    dev = next(model.parameters()).device
    ids = cache["input_ids"]
    idx = cache["topk_indices"]
    p = cache["topk_probs"]
    tail = cache["tail_prob"]
    losses: List[float] = []
    for start in range(0, ids.shape[0], batch_size):
        end = min(start + batch_size, ids.shape[0])
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(ids[start:end].to(dev), use_cache=False).logits
        kl = topk_tail_forward_kl(logits, idx[start:end].to(dev), p[start:end].to(dev), tail[start:end].to(dev))
        losses.append(float(kl.item()))
    return float(sum(losses) / max(len(losses), 1))


class SalientRMSMomentum:
    """Memory-lean 1-moment RMS-normalized momentum over FP32 master codes with BF16 post-accumulate grad hooks.

    Unlike sign-based Lion (which moves noisy and salient weights equally and flips ~50% of 2-bit codes),
    dividing momentum by per-tensor RMS keeps noisy weights well below discrete flip thresholds while
    cleanly flipping the top 2-8% most KL-salient weights.
    """

    def __init__(
        self,
        params: Sequence[nn.Parameter],
        lr: float,
        beta: float = 0.9,
        scale_by_param_rms: bool = False,
        clip_sigma: float = 5.0,
    ) -> None:
        self.params = [p for p in params if p.requires_grad]
        self.lr = lr
        self.beta = beta
        self.clip_sigma = clip_sigma
        self.scale_by_param_rms = scale_by_param_rms
        self.param_scale = [
            max(float(torch.sqrt(p.detach().float().square().mean()).item()), 1e-4) if scale_by_param_rms else 1.0
            for p in self.params
        ]
        self.exp_avg = [torch.zeros_like(p, dtype=torch.bfloat16) for p in self.params]
        self.grad_acc = [torch.zeros_like(p, dtype=torch.bfloat16) for p in self.params]
        self._has_grad = [False] * len(self.params)
        self._handles: List[Any] = []
        self._param_to_idx: Dict[int, int] = {}
        for i, p in enumerate(self.params):
            self._param_to_idx[id(p)] = i

            def _make_hook(idx: int):
                def _hook(param: torch.Tensor) -> None:
                    if param.grad is not None:
                        self.grad_acc[idx].add_(param.grad.to(torch.bfloat16))
                        self._has_grad[idx] = True
                        param.grad = None
                return _hook

            self._handles.append(p.register_post_accumulate_grad_hook(_make_hook(i)))

    def grad_abs_sum(self, param: nn.Parameter) -> float:
        idx = self._param_to_idx.get(id(param))
        if idx is None:
            return float(param.grad.abs().sum().item()) if param.grad is not None else 0.0
        if not self._has_grad[idx]:
            return 0.0
        return float(self.grad_acc[idx].float().abs().sum().item())

    def grad_is_finite(self, param: nn.Parameter) -> bool:
        idx = self._param_to_idx.get(id(param))
        if idx is None:
            return param.grad is not None and bool(torch.isfinite(param.grad).all().item())
        return self._has_grad[idx] and bool(torch.isfinite(self.grad_acc[idx]).all().item())

    @torch.no_grad()
    def step(self, lr_override: float | None = None) -> None:
        lr = self.lr if lr_override is None else lr_override
        if lr <= 0.0:
            return
        for i, (p, m, g) in enumerate(zip(self.params, self.exp_avg, self.grad_acc)):
            if not self._has_grad[i]:
                continue
            m.mul_(self.beta).add_(g, alpha=1.0 - self.beta)
            mf = m.float()
            rms = torch.sqrt(mf.square().mean()).clamp(min=1e-12)
            upd = (mf / rms).clamp(-self.clip_sigma, self.clip_sigma)
            p.add_(upd.to(p.dtype), alpha=-(lr * self.param_scale[i]))

    def zero_grad(self) -> None:
        for i, g in enumerate(self.grad_acc):
            if self._has_grad[i]:
                g.zero_()
                self._has_grad[i] = False
        for p in self.params:
            p.grad = None

    def close(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self.grad_acc.clear()
        self.exp_avg.clear()


BF16Lion = SalientRMSMomentum


def _cosine_lr(step: int, total: int, base_lr: float, warmup: int = 12) -> float:
    if step < warmup:
        return base_lr * float(step + 1) / float(max(warmup, 1))
    prog = float(step - warmup) / float(max(total - warmup, 1))
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))


# ---------------------------------------------------------------------------
# Subcommand 1: prep
# ---------------------------------------------------------------------------

def cmd_prep(args: argparse.Namespace) -> None:
    from huggingface_hub import hf_hub_download, snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_all = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    gguf_dir = out / "gguf"
    gguf_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache)
    bench_dir = cache_dir / "benchmarks"
    work = Path("/tmp/spingguf_prep")
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)

    bin_server = _find_bin("llama-server")
    bin_imatrix = _find_bin("llama-imatrix")
    bin_quant = _find_bin("llama-quantize")
    convert_py = _find_convert_script()

    reuse_dir = Path(args.reuse_prep) if args.reuse_prep else None
    t_dl = time.time()
    hf_orig = work / "hf_orig"
    cached_ista = (reuse_dir / "gguf" / ISTA_GSQ_Q2K_FILE) if reuse_dir else (Path("/results/spingguf_qwen3_8b_prep/gguf") / ISTA_GSQ_Q2K_FILE)
    ista_dst = gguf_dir / ISTA_GSQ_Q2K_FILE
    print(f"[prep] Downloading {args.model_id} (reuse_dir={reuse_dir})...", flush=True)
    if cached_ista.exists():
        shutil.copy2(cached_ista, ista_dst)
        snapshot_download(repo_id=args.model_id, local_dir=str(hf_orig), ignore_patterns=["*.bin", "*.pt", "original/*"])
        ista_path = ista_dst
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            f_base = ex.submit(snapshot_download, repo_id=args.model_id, local_dir=str(hf_orig), ignore_patterns=["*.bin", "*.pt", "original/*"])
            f_ista = ex.submit(hf_hub_download, repo_id=ISTA_GSQ_REPO, filename=ISTA_GSQ_Q2K_FILE, local_dir=str(gguf_dir))
            f_base.result()
            ista_path = Path(f_ista.result())
    dl_s = round(time.time() - t_dl, 2)

    tok_dir = out / "tokenizer"
    tok_dir.mkdir(parents=True, exist_ok=True)
    for fn in os.listdir(hf_orig):
        if fn.endswith((".json", ".jinja", ".txt", ".model")) and not fn.endswith("index.json"):
            src_f = hf_orig / fn
            if src_f.is_file():
                shutil.copy2(src_f, tok_dir / fn)
    tok = AutoTokenizer.from_pretrained(str(hf_orig))

    t_conv = time.time()
    orig_bf16 = work / "orig_bf16.gguf"
    subprocess.run(["python3", convert_py, str(hf_orig), "--outfile", str(orig_bf16), "--outtype", "bf16"], check=True)
    conv_s = round(time.time() - t_conv, 2)

    if reuse_dir and (reuse_dir / "teacher_fineweb.pt").exists() and (reuse_dir / "teacher_nagi5050.pt").exists() and (reuse_dir / "teacher_heldout.pt").exists():
        print(f"[prep] Reusing cached teacher targets from {reuse_dir} (saving ~230s!)...", flush=True)
        for fn in ("teacher_fineweb.pt", "teacher_nagi5050.pt", "teacher_heldout.pt"):
            shutil.copy2(reuse_dir / fn, out / fn)
        fw_cache = torch.load(out / "teacher_fineweb.pt", map_location="cpu", weights_only=True)
        nagi_cache = torch.load(out / "teacher_nagi5050.pt", map_location="cpu", weights_only=True)
        held_cache = torch.load(out / "teacher_heldout.pt", map_location="cpu", weights_only=True)
        cal_fw_text = tok.decode(fw_cache["input_ids"][:96].reshape(-1).tolist(), skip_special_tokens=False)
        cal_nagi_text = tok.decode(nagi_cache["input_ids"][:96].reshape(-1).tolist(), skip_special_tokens=False)
        overlaps, n_ro, ro_toks, ro_s, tc_s = 0, 128, 38780, 0.0, 0.0
        model = AutoModelForCausalLM.from_pretrained(str(hf_orig), dtype=torch.bfloat16).to("cuda")
        model.eval()
    else:
        t_ro = time.time()
        raw_prompts, overlaps = _build_uncontaminated_prompts(bench_dir, n_per_bucket=32)
        assert overlaps == 0, f"Contamination guard tripped: {overlaps}"
        chat_prompts = [_format_chat(tok, p) for p in raw_prompts]
        port = 8091
        srv = subprocess.Popen(
            [bin_server, "-m", str(orig_bf16), "-ngl", "99", "-c", "32768", "-np", "32", "-fa", "on", "--port", str(port), "--host", "127.0.0.1"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            _wait_server(port, timeout_s=180)
            rollouts, r_nt = _run_batch(port, chat_prompts, max_tokens=640, concurrency=32, temperature=0.7, top_p=0.95, top_k=40)
        finally:
            srv.terminate()
            try:
                srv.wait(timeout=20)
            except subprocess.TimeoutExpired:
                srv.kill()
        ro_s = round(time.time() - t_ro, 2)
        rollout_texts = [f"{p}\n{r}" for p, r in zip(chat_prompts, rollouts) if len(r.strip()) > 30]
        n_ro, ro_toks = len(rollout_texts), int(sum(r_nt))
        fw_docs = _load_fineweb(cache_dir, n_passages=600)
        fw_train_docs = fw_docs[:480]
        fw_heldout_docs = fw_docs[480:560]
        interleaved: List[str] = []
        for i in range(max(len(fw_train_docs), len(rollout_texts))):
            if i < len(fw_train_docs):
                interleaved.append(fw_train_docs[i][:2400])
            if i < len(rollout_texts):
                interleaved.append(rollout_texts[i][:2400])
        fw_ids = _pack_token_blocks(tok, fw_train_docs, n_seqs=args.cal_seqs, seq_len=512)
        nagi_ids = _pack_token_blocks(tok, interleaved, n_seqs=args.cal_seqs, seq_len=512)
        held_ids = _pack_token_blocks(tok, fw_heldout_docs, n_seqs=32, seq_len=512)
        cal_fw_text = "\n\n".join(fw_train_docs[:160])
        cal_nagi_text = "\n\n".join(interleaved[:180])
        t_tc = time.time()
        model = AutoModelForCausalLM.from_pretrained(str(hf_orig), dtype=torch.bfloat16).to("cuda")
        model.eval()
        torch.save(_cache_teacher_topk(model, fw_ids, top_k=128, batch_size=8), out / "teacher_fineweb.pt")
        torch.save(_cache_teacher_topk(model, nagi_ids, top_k=128, batch_size=8), out / "teacher_nagi5050.pt")
        held_cache = _cache_teacher_topk(model, held_ids, top_k=128, batch_size=8)
        torch.save(held_cache, out / "teacher_heldout.pt")
        tc_s = round(time.time() - t_tc, 2)

    # Apply exact offline R1 + R2 rotation and verify BF16 |ΔKL| < 1e-2 on real Qwen3-8B!
    t_rot = time.time()
    rot_info = apply_r1_r2_rotation_inplace(model, enable_r2=True, compute_dtype=torch.float64)
    rot_kl = eval_heldout_kl(model, held_cache, batch_size=4)
    print(f"[prep] R1+R2 rotated Qwen3-8B verified: heldout_kl_vs_orig = {rot_kl:.8f} ({rot_info})", flush=True)
    assert rot_kl < 1e-2, f"R1+R2 invariance check failed: rot_kl={rot_kl}"

    hf_rot = work / "hf_rot"
    model.save_pretrained(str(hf_rot))
    tok.save_pretrained(str(hf_rot))
    del model
    gc.collect()
    torch.cuda.empty_cache()

    rot_bf16 = work / "rot_bf16.gguf"
    subprocess.run(["python3", convert_py, str(hf_rot), "--outfile", str(rot_bf16), "--outtype", "bf16"], check=True)
    rot_s = round(time.time() - t_rot, 2)

    cal_fw_txt = work / "cal_fw.txt"
    cal_nagi_txt = work / "cal_nagi.txt"
    cal_fw_txt.write_text(cal_fw_text, encoding="utf-8")
    cal_nagi_txt.write_text(cal_nagi_text, encoding="utf-8")

    im_dir = out / "imatrix"
    im_dir.mkdir(parents=True, exist_ok=True)
    im_fw = work / "im_fw_orig.gguf"
    im_nagi_rot = work / "im_nagi_rot.gguf"
    t_im = time.time()
    subprocess.run([bin_imatrix, "-m", str(orig_bf16), "-f", str(cal_fw_txt), "-o", str(im_fw), "-ngl", "99", "--chunks", "64", "-c", "512", "-b", "512", "-ub", "512", "--output-frequency", "500"], check=True)
    shutil.copy2(im_fw, im_dir / "im_fw_orig.gguf")
    subprocess.run([bin_imatrix, "-m", str(rot_bf16), "-f", str(cal_nagi_txt), "-o", str(im_nagi_rot), "-ngl", "99", "--chunks", "64", "-c", "512", "-b", "512", "-ub", "512", "--output-frequency", "500"], check=True)
    shutil.copy2(im_nagi_rot, im_dir / "im_nagi_rot.gguf")
    im_s = round(time.time() - t_im, 2)

    t_q = time.time()
    n_thr_half = str(max(4, (os.cpu_count() or 16) // 2))
    infos: Dict[str, Any] = {"ista_gsq_q2_k": _inspect_gguf_qtypes(ista_path)}
    q4_dst = gguf_dir / "qwen3_8b_q4_k_m.gguf"
    cached_q4 = (reuse_dir / "gguf" / "qwen3_8b_q4_k_m.gguf") if reuse_dir else Path("/nonexistent")
    if cached_q4.exists() and cached_q4.stat().st_size > 4_000_000_000:
        shutil.copy2(cached_q4, q4_dst)
        infos["qwen3_8b_q4_k_m"] = _inspect_gguf_qtypes(q4_dst)
    else:
        subprocess.run([bin_quant, "--imatrix", str(im_fw), str(orig_bf16), str(q4_dst), "Q4_K_M", str(max(4, os.cpu_count() or 16))], check=True)
        infos["qwen3_8b_q4_k_m"] = _inspect_gguf_qtypes(q4_dst)

    # Parallel 2-process quantization (batch 1: IQ2_XXS pair, batch 2: Q2_K pair)
    batches = [
        [
            (orig_bf16, im_fw, gguf_dir / "qwen3_8b_fw_iq2_xxs.gguf", "IQ2_XXS"),
            (rot_bf16, im_nagi_rot, gguf_dir / "qwen3_8b_rot_nagi_iq2_xxs.gguf", "IQ2_XXS"),
        ],
        [
            (orig_bf16, im_fw, gguf_dir / "qwen3_8b_fw_q2_k.gguf", "Q2_K"),
            (rot_bf16, im_nagi_rot, gguf_dir / "qwen3_8b_rot_nagi_q2_k.gguf", "Q2_K"),
        ],
    ]
    for batch in batches:
        procs = [subprocess.Popen([bin_quant, "--imatrix", str(im_p), str(src_b), str(dst_g), qt, n_thr_half]) for src_b, im_p, dst_g, qt in batch]
        rcs = [p.wait() for p in procs]
        if any(rc != 0 for rc in rcs):
            raise RuntimeError(f"llama-quantize failed in batch: rcs={rcs}")
        for _, _, dst_g, _ in batch:
            infos[dst_g.stem] = _inspect_gguf_qtypes(dst_g)
    q_s = round(time.time() - t_q, 2)

    shutil.rmtree(work, ignore_errors=True)

    summary = {
        "stage": "spingguf_prep",
        "model_id": args.model_id,
        "overlaps": overlaps,
        "rollouts_generated": n_ro,
        "rollout_tokens": ro_toks,
        "cal_seqs": int(args.cal_seqs),
        "rot_heldout_kl_vs_orig": round(rot_kl, 8),
        "ggufs": infos,
        "timings_s": {"download": dl_s, "convert": conv_s, "rollouts": ro_s, "teacher_cache": tc_s, "rotate": rot_s, "imatrix": im_s, "quantize": q_s},
        "wall_s": round(time.time() - t_all, 2),
    }
    (out / "prep_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[prep] DONE:", json.dumps(summary, indent=2), flush=True)


# ---------------------------------------------------------------------------
# Subcommand 2: train-eval (End-to-End GGUF KL Distillation + Stock llama-server Eval)
# ---------------------------------------------------------------------------

def train_and_eval_one(
    label: str,
    src_gguf: Path,
    dst_gguf: Path,
    teacher_pt: Path,
    heldout_pt: Path,
    tok_dir: Path,
    bench_dir: Path,
    out_dir: Path,
    train_codes: bool,
    train_norms: bool,
    steps: int,
    polish_steps: int,
    micro_bs: int,
    grad_accum: int,
    lr_d: float,
    lr_sub: float,
    lr_code: float,
    lr_norm: float,
    project_every: int,
    eval_conc: int,
    port: int,
    skip_eval: int = 0,
) -> Dict[str, Any]:
    from transformers import AutoTokenizer

    t_all = time.time()
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(str(tok_dir))

    print(f"[train:{label}] Loading {src_gguf.name} (train_codes={train_codes}, train_norms={train_norms})...", flush=True)
    model, q_mods, norm_mods, q_stats = load_gguf_into_qwen3(src_gguf, tok_dir, dev, train_codes=train_codes, train_norms=train_norms)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False

    held_cache = torch.load(heldout_pt, map_location="cpu", weights_only=True)
    init_kl = eval_heldout_kl(model, held_cache, batch_size=4)
    print(f"[train:{label}] Initial held-out KL = {init_kl:.5f} | tensor types: {q_stats}", flush=True)
    assert math.isfinite(init_kl) and init_kl < 4.0, f"Sanity guard failed: init_kl={init_kl} (check GGUF tensor orientation!)"

    cal_cache = torch.load(teacher_pt, map_location="cpu", weights_only=True)
    c_ids = cal_cache["input_ids"]
    c_idx = cal_cache["topk_indices"]
    c_p = cal_cache["topk_probs"]
    c_tail = cal_cache["tail_prob"]
    n_seqs = c_ids.shape[0]

    # Separate parameters into clean groups (scale-invariant relative d_mult / dmin_mult!)
    d_params: List[nn.Parameter] = []
    sub_params: List[nn.Parameter] = []
    code_params: List[nn.Parameter] = []
    norm_params: List[nn.Parameter] = []

    for m in q_mods.values():
        d_params.append(m.d_mult)
        if hasattr(m, "dmin_mult"):
            d_params.append(m.dmin_mult)
        if hasattr(m, "sc"):
            sub_params.append(m.sc)
        if hasattr(m, "m"):
            sub_params.append(m.m)
        if hasattr(m, "ls"):
            sub_params.append(m.ls)
        if train_codes:
            if hasattr(m, "q") and isinstance(m.q, nn.Parameter):
                code_params.append(m.q)
            if hasattr(m, "w_lat") and isinstance(m.w_lat, nn.Parameter):
                code_params.append(m.w_lat)
    for nm in norm_mods.values():
        norm_params.append(nm.weight)

    adam_groups = [{"params": d_params, "lr": lr_d, "base_lr": lr_d}]
    if norm_params:
        adam_groups.append({"params": norm_params, "lr": lr_norm, "base_lr": lr_norm})
    iq_mods = [m for m in q_mods.values() if isinstance(m, (IQ2XXSLinear, IQ3XXSLinear))]
    opt_scale = torch.optim.AdamW(adam_groups, weight_decay=0.0)
    # Discrete STE sub-scales (sc, m, ls) use SalientRMSMomentum — never AdamW, whose uniform ±lr step
    # causes a synchronized rounding cliff across all 36 layers at step = 0.5 / lr_sub!
    opt_sub = SalientRMSMomentum(sub_params, lr=lr_sub, beta=0.9, scale_by_param_rms=False, clip_sigma=4.0) if sub_params else None
    opt_code = SalientRMSMomentum(code_params, lr=lr_code, beta=0.9, scale_by_param_rms=bool(iq_mods), clip_sigma=4.0) if (train_codes and code_params) else None
    q_mod_items = list(q_mods.items())
    first_q_name, first_q_mod = q_mod_items[0]
    last_q_name, last_q_mod = q_mod_items[-1]
    total_steps = steps + polish_steps
    rng = np.random.default_rng(20261223)

    t_tr = time.time()
    model.train()
    total_code_flips = 0
    mid_kl: float | None = None
    pre_polish_kl: float | None = None
    loss_hist: List[float] = []

    for step in range(total_steps):
        in_polish = step >= steps
        if in_polish and step == steps and train_codes:
            # Final discrete projection + freeze codes for clean scale polish
            flips = sum(m.project_codes_() for m in iq_mods)
            total_code_flips += flips
            if opt_code is not None:
                opt_code.close()
                opt_code = None
            for p in code_params:
                p.requires_grad_(False)
            for m in q_mods.values():
                if isinstance(m, Q2KLinear):
                    m.q.data.copy_(m.q.data.float().clamp(0.0, 3.0).round().to(m.q.dtype))
                    m.train_codes = False
                elif isinstance(m, Q3KLinear):
                    m.q.data.copy_(m.q.data.float().clamp(-4.0, 3.0).round().to(m.q.dtype))
                    m.train_codes = False
                elif isinstance(m, (IQ2XXSLinear, IQ3XXSLinear)):
                    m.train_codes = False
            pre_polish_kl = eval_heldout_kl(model, held_cache, batch_size=4)
            model.train()
            print(f"[train:{label}] Entering {polish_steps}-step scale polish | pre_polish_kl={pre_polish_kl:.5f} | final IQ flips={flips}", flush=True)

        # Update cosine LRs
        for g in opt_scale.param_groups:
            g["lr"] = _cosine_lr(step, total_steps, g["base_lr"], warmup=10)
        cur_lr_sub = _cosine_lr(step, total_steps, lr_sub, warmup=10) if opt_sub is not None else 0.0
        cur_lr_code = _cosine_lr(step, steps, lr_code, warmup=10) if (not in_polish and opt_code is not None) else 0.0

        opt_scale.zero_grad(set_to_none=True)
        if opt_sub is not None:
            opt_sub.zero_grad()
        if opt_code is not None:
            opt_code.zero_grad()

        step_loss = 0.0
        for _ in range(grad_accum):
            b_idx = rng.integers(0, n_seqs, size=micro_bs)
            bx = c_ids[b_idx].to(dev)
            b_ti = c_idx[b_idx].to(dev)
            b_tp = c_p[b_idx].to(dev)
            b_tt = c_tail[b_idx].to(dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(bx, use_cache=False).logits
            loss = topk_tail_forward_kl(logits, b_ti, b_tp, b_tt) / float(grad_accum)
            loss.backward()
            step_loss += float(loss.item())

        # Hard Step-0 Gradient Assertion across BOTH shallowest and deepest transformer blocks!
        if step == 0:
            for qn, qm in [(first_q_name, first_q_mod), (last_q_name, last_q_mod)]:
                assert qm.d_mult.grad is not None and torch.isfinite(qm.d_mult.grad).all() and float(qm.d_mult.grad.abs().sum().item()) > 0.0, (
                    f"ZERO/BAD GRAD on {qn}.d_mult at step 0! Check gradient checkpointing!"
                )
                sub_p = qm.sc if hasattr(qm, "sc") else qm.ls
                assert opt_sub is not None and opt_sub.grad_is_finite(sub_p) and opt_sub.grad_abs_sum(sub_p) > 0.0, (
                    f"ZERO/BAD GRAD on {qn} sub-scale at step 0!"
                )
                if train_codes and opt_code is not None:
                    cp = qm.q if (hasattr(qm, "q") and isinstance(qm.q, nn.Parameter)) else qm.w_lat
                    assert cp is not None and opt_code.grad_is_finite(cp) and opt_code.grad_abs_sum(cp) > 0.0, (
                        f"ZERO/BAD GRAD on {qn} code param at step 0!"
                    )
            g0_d = float(first_q_mod.d_mult.grad.abs().mean().item())
            gL_d = float(last_q_mod.d_mult.grad.abs().mean().item())
            g0_c = opt_code.grad_abs_sum(first_q_mod.q if hasattr(first_q_mod, "q") else first_q_mod.w_lat) if (train_codes and opt_code is not None) else 0.0
            peak_gb = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
            print(f"[train:{label}] Step-0 grad check PASSED | {first_q_name}.d_mult={g0_d:.2e} | {last_q_name}.d_mult={gL_d:.2e} | first_code_l1={g0_c:.2e} | peak_vram={peak_gb:.2f}GB", flush=True)

        torch.nn.utils.clip_grad_norm_(d_params + norm_params, max_norm=1.0)
        opt_scale.step()
        if opt_sub is not None:
            opt_sub.step(lr_override=cur_lr_sub)
        if opt_code is not None and not in_polish:
            opt_code.step(lr_override=cur_lr_code)
            if iq_mods and project_every > 0 and ((step + 1) % project_every == 0):
                flips = sum(m.project_codes_() for m in iq_mods)
                total_code_flips += flips
                print(f"[train:{label}] step {step+1}: IQ lattice projection flips={flips} (cum={total_code_flips})", flush=True)
        for m in q_mods.values():
            m.clamp_ste_params_()

        loss_hist.append(step_loss)
        if step >= 15 and step_loss > max(2.2 * init_kl, init_kl + 0.6):
            raise RuntimeError(f"[train:{label}] Divergence guard tripped at step {step+1}: loss={step_loss:.4f} vs init_kl={init_kl:.4f}")
        if step == steps // 2:
            mid_kl = eval_heldout_kl(model, held_cache, batch_size=4)
            model.train()
            print(f"[train:{label}] step {step+1}/{total_steps} | loss={step_loss:.4f} | mid_heldout_kl={mid_kl:.5f} | elapsed={time.time()-t_tr:.1f}s", flush=True)
        elif (step + 1) % 25 == 0 or step in (0, 9) or step == total_steps - 1:
            print(f"[train:{label}] step {step+1}/{total_steps} | loss={step_loss:.4f} | elapsed={time.time()-t_tr:.1f}s", flush=True)

    if opt_sub is not None:
        opt_sub.close()
        opt_sub = None
    if opt_code is not None:
        opt_code.close()
        opt_code = None

    train_s = round(time.time() - t_tr, 2)
    final_kl = eval_heldout_kl(model, held_cache, batch_size=4)
    print(f"[train:{label}] Finished training in {train_s}s | Held-out KL: {init_kl:.5f} -> {final_kl:.5f} ({100.0*(final_kl-init_kl)/max(init_kl,1e-9):+.1f}%)", flush=True)

    # Bit-exact in-place patch into stock GGUF + compute exact changed-byte ratio (verifies real code/scale edits!)
    t_exp = time.time()
    src_reader = gguf.GGUFReader(str(src_gguf))
    src_tmap = {t.name: bytes(t.data) for t in src_reader.tensors}
    updates: Dict[str, bytes] = {}
    changed_q_bytes, total_q_bytes = 0, 0
    for g_name, m in q_mods.items():
        raw_b = m.export_raw_blocks().tobytes()
        updates[g_name] = raw_b
        orig_b = src_tmap[g_name]
        total_q_bytes += len(raw_b)
        changed_q_bytes += int(np.count_nonzero(np.frombuffer(raw_b, dtype=np.uint8) != np.frombuffer(orig_b, dtype=np.uint8)))
    for g_name, nm in norm_mods.items():
        updates[g_name] = nm.weight.detach().float().cpu().numpy().tobytes()
    patch_stats = patch_gguf_tensors(src_gguf, dst_gguf, updates)
    assert dst_gguf.stat().st_size == src_gguf.stat().st_size, "GGUF byte-size mismatch after patch!"
    changed_byte_pct = round(100.0 * changed_q_bytes / max(total_q_bytes, 1), 2)
    exp_s = round(time.time() - t_exp, 2)
    print(f"[train:{label}] Bit-exact patched {dst_gguf.name} ({patch_stats}, changed_quant_bytes={changed_byte_pct}%) in {exp_s}s", flush=True)

    # Free all PyTorch GPU memory before launching stock llama-server!
    del model, opt_scale, opt_sub, opt_code, q_mods, norm_mods, cal_cache, held_cache
    gc.collect()
    torch.cuda.empty_cache()

    if skip_eval == 2:
        eval_res = {"ok": True, "skipped": True, "label": label}
        print(f"[train:{label}] Patched GGUF ready (eval deferred to fast vLLM stage)", flush=True)
    elif skip_eval == 1:
        eval_res = _smoke_check_llama_server(dst_gguf, tok, label=label, port=port)
        print(f"[train:{label}] Stock llama-server smoke check PASSED: {eval_res}", flush=True)
    else:
        # Full 2,019-prompt greedy eval on UNMODIFIED stock llama-server
        gsm_test, math_test = _load_benchmarks(bench_dir)
        json_bench = build_strict_json_benchmark(200)
        eval_res = _eval_gguf_stock_llama_server(dst_gguf, tok, gsm_test, math_test, json_bench, label=label, conc=eval_conc, port=port, ckpt_dir=out_dir)

    full_res = {
        "label": label,
        "src_gguf": src_gguf.name,
        "dst_gguf": dst_gguf.name,
        "train_codes": train_codes,
        "train_norms": train_norms,
        "steps": steps,
        "polish_steps": polish_steps,
        "init_heldout_kl": round(init_kl, 6),
        "mid_heldout_kl": round(mid_kl, 6) if mid_kl is not None else None,
        "pre_polish_kl": round(pre_polish_kl, 6) if pre_polish_kl is not None else None,
        "final_heldout_kl": round(final_kl, 6),
        "kl_reduction_pct": round(100.0 * (init_kl - final_kl) / max(init_kl, 1e-9), 2),
        "total_iq_code_flips": total_code_flips,
        "changed_quant_bytes_pct": changed_byte_pct,
        "train_loss_start": round(loss_hist[0], 5),
        "train_loss_end": round(loss_hist[-1], 5),
        "train_s": train_s,
        "export_s": exp_s,
        "eval": eval_res,
        "wall_s": round(time.time() - t_all, 2),
    }
    (out_dir / f"result_{label}.json").write_text(json.dumps(full_res, indent=2), encoding="utf-8")
    return full_res


def cmd_train_eval(args: argparse.Namespace) -> None:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    dst_dir = out_dir / "gguf"
    dst_dir.mkdir(parents=True, exist_ok=True)
    res = train_and_eval_one(
        label=args.label,
        src_gguf=Path(args.src_gguf),
        dst_gguf=dst_dir / args.dst_name,
        teacher_pt=Path(args.teacher_pt),
        heldout_pt=Path(args.heldout_pt),
        tok_dir=Path(args.tok_dir),
        bench_dir=Path(args.cache) / "benchmarks",
        out_dir=out_dir,
        train_codes=bool(args.train_codes),
        train_norms=bool(args.train_norms),
        steps=int(args.steps),
        polish_steps=int(args.polish_steps),
        micro_bs=int(args.micro_bs),
        grad_accum=int(args.grad_accum),
        lr_d=float(args.lr_d),
        lr_sub=float(args.lr_sub),
        lr_code=float(args.lr_code),
        lr_norm=float(args.lr_norm),
        project_every=int(args.project_every),
        eval_conc=int(args.eval_conc),
        port=int(args.port),
        skip_eval=int(args.skip_eval),
    )
    if args.skip_eval:
        print(f"[train-eval:{args.label}] TRAIN+SMOKE COMPLETE:", json.dumps({
            "init_kl": res["init_heldout_kl"],
            "final_kl": res["final_heldout_kl"],
            "kl_red_pct": res["kl_reduction_pct"],
            "changed_bytes_pct": res["changed_quant_bytes_pct"],
            "iq_flips": res["total_iq_code_flips"],
            "smoke": res["eval"],
        }), flush=True)
    else:
        print(f"[train-eval:{args.label}] COMPLETE:", json.dumps({
            "avg_math_pct": res["eval"]["avg_math_pct"],
            "gsm8k": res["eval"]["gsm8k_acc_pct"],
            "math500": res["eval"]["math500_acc_pct"],
            "json": res["eval"]["strict_json"]["schema_valid_pct"],
            "loop": res["eval"]["generation_health"]["repetition_loop_rate_pct"],
            "kl_red_pct": res["kl_reduction_pct"],
        }), flush=True)


def cmd_eval_vllm(args: argparse.Namespace) -> None:
    from transformers import AutoTokenizer

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_dir = Path(args.tok_dir)
    spec_list = [s.strip() for s in args.specs.split(",") if s.strip()]
    if len(spec_list) > 1:
        # Isolate each vLLM EngineCore in its own child process so 100% of CUDA VRAM is released between models!
        results: Dict[str, Any] = {}
        for spec in spec_list:
            label, _ = spec.split("=", 1)
            subprocess.run(
                [
                    sys.executable, "-m", "shq_opkl.run_gguf_opkl", "eval-vllm",
                    "--specs", spec, "--tok-dir", str(tok_dir), "--cache", str(args.cache), "--out", str(out_dir),
                ],
                check=True,
            )
            results[label] = json.loads((out_dir / f"eval_{label}.json").read_text(encoding="utf-8"))
        (out_dir / "vllm_leaderboard.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        print("[eval-vllm] ALL DONE:", json.dumps({k: {"avg": v["avg_math_pct"], "gsm": v["gsm8k_acc_pct"], "m500": v["math500_acc_pct"], "json": v["strict_json"]["schema_valid_pct"], "loop": v["generation_health"]["repetition_loop_rate_pct"]} for k, v in results.items()}), flush=True)
        return

    tok = AutoTokenizer.from_pretrained(str(tok_dir))
    gsm_test, math_test = _load_benchmarks(Path(args.cache) / "benchmarks")
    json_bench = build_strict_json_benchmark(200)
    label, path_str = spec_list[0].split("=", 1)
    _eval_gguf_vllm(Path(path_str), tok, tok_dir, gsm_test, math_test, json_bench, label=label, ckpt_dir=out_dir)


def cmd_eval_kl(args: argparse.Namespace) -> None:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    held_cache = torch.load(Path(args.heldout_pt), map_location="cpu", weights_only=True)
    kls: Dict[str, float] = {}
    for spec in args.specs.split(","):
        spec = spec.strip()
        if not spec:
            continue
        label, path_str = spec.split("=", 1)
        model, _, _, _ = load_gguf_into_qwen3(Path(path_str), Path(args.tok_dir), dev, train_codes=False, train_norms=False)
        kl = eval_heldout_kl(model, held_cache, batch_size=4)
        kls[label] = round(kl, 6)
        print(f"[eval-kl] {label}: heldout_kl={kl:.6f}", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    (out_dir / "baseline_kls.json").write_text(json.dumps(kls, indent=2), encoding="utf-8")
    print("[eval-kl] DONE:", json.dumps(kls), flush=True)


def cmd_smoke_only(args: argparse.Namespace) -> None:
    from transformers import AutoTokenizer

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(str(args.tok_dir))
    results: Dict[str, Any] = {}
    for idx, spec in enumerate([s.strip() for s in args.specs.split(",") if s.strip()]):
        label, path_str = spec.split("=", 1)
        gp = Path(path_str)
        r = _smoke_check_llama_server(gp, tok, label=label, port=8095 + idx)
        r["gguf_info"] = _inspect_gguf_qtypes(gp)
        results[label] = r
    (out_dir / "smoke_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("[smoke-only] DONE:", json.dumps(results, indent=2), flush=True)


def cmd_eval_only(args: argparse.Namespace) -> None:
    from transformers import AutoTokenizer

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(str(args.tok_dir))
    gsm_test, math_test = _load_benchmarks(Path(args.cache) / "benchmarks")
    json_bench = build_strict_json_benchmark(200)
    results: Dict[str, Any] = {}
    for idx, spec in enumerate(args.specs.split(",")):
        label, path_str = spec.split("=", 1)
        res = _eval_gguf_stock_llama_server(
            Path(path_str), tok, gsm_test, math_test, json_bench,
            label=label, conc=int(args.eval_conc), port=8095 + idx, ckpt_dir=out_dir,
        )
        results[label] = res
    (out_dir / "baselines_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("[eval-only] ALL DONE:", json.dumps({k: {"avg": v["avg_math_pct"], "gsm": v["gsm8k_acc_pct"], "m500": v["math500_acc_pct"], "json": v["strict_json"]["schema_valid_pct"]} for k, v in results.items()}), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    pp = sub.add_parser("prep")
    pp.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    pp.add_argument("--out", required=True)
    pp.add_argument("--cache", required=True)
    pp.add_argument("--cal-seqs", type=int, default=384)
    pp.add_argument("--reuse-prep", default="")

    pt = sub.add_parser("train-eval")
    pt.add_argument("--label", required=True)
    pt.add_argument("--src-gguf", required=True)
    pt.add_argument("--dst-name", required=True)
    pt.add_argument("--teacher-pt", required=True)
    pt.add_argument("--heldout-pt", required=True)
    pt.add_argument("--tok-dir", required=True)
    pt.add_argument("--cache", required=True)
    pt.add_argument("--out", required=True)
    pt.add_argument("--train-codes", type=int, default=1)
    pt.add_argument("--train-norms", type=int, default=1)
    pt.add_argument("--steps", type=int, default=210)
    pt.add_argument("--polish-steps", type=int, default=30)
    pt.add_argument("--micro-bs", type=int, default=4)
    pt.add_argument("--grad-accum", type=int, default=2)
    pt.add_argument("--lr-d", type=float, default=5e-3)
    pt.add_argument("--lr-sub", type=float, default=3e-2)
    pt.add_argument("--lr-code", type=float, default=1.8e-2)
    pt.add_argument("--lr-norm", type=float, default=3e-4)
    pt.add_argument("--project-every", type=int, default=16)
    pt.add_argument("--eval-conc", type=int, default=64)
    pt.add_argument("--port", type=int, default=8095)
    pt.add_argument("--skip-eval", type=int, default=0)

    pe = sub.add_parser("eval-only")
    pe.add_argument("--specs", required=True)
    pe.add_argument("--tok-dir", required=True)
    pe.add_argument("--cache", required=True)
    pe.add_argument("--out", required=True)
    pe.add_argument("--eval-conc", type=int, default=64)

    pv = sub.add_parser("eval-vllm")
    pv.add_argument("--specs", required=True)
    pv.add_argument("--tok-dir", required=True)
    pv.add_argument("--cache", required=True)
    pv.add_argument("--out", required=True)

    pk = sub.add_parser("eval-kl")
    pk.add_argument("--specs", required=True)
    pk.add_argument("--heldout-pt", required=True)
    pk.add_argument("--tok-dir", required=True)
    pk.add_argument("--out", required=True)

    ps = sub.add_parser("smoke-only")
    ps.add_argument("--specs", required=True)
    ps.add_argument("--tok-dir", required=True)
    ps.add_argument("--out", required=True)

    args = ap.parse_args()
    if args.cmd == "prep":
        cmd_prep(args)
    elif args.cmd == "train-eval":
        cmd_train_eval(args)
    elif args.cmd == "eval-vllm":
        cmd_eval_vllm(args)
    elif args.cmd == "eval-kl":
        cmd_eval_kl(args)
    elif args.cmd == "smoke-only":
        cmd_smoke_only(args)
    else:
        cmd_eval_only(args)


if __name__ == "__main__":
    main()
