from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import platform
import tempfile
import time
from typing import Any

import numpy as np
import torch

from nodus_eval.baselines import QuantEvalConfig
from nodus_eval.benchmarks import (
    compute_model_memory_stats,
    evaluate_lm_streaming,
    generate_greedy_text,
    run_tinyml_end_to_end_benchmark,
)
from nodus_eval.pytorch_hybrid import calibrate_and_quantize_model


REPO_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_LLM_MODELS = [
    "HuggingFaceTB/SmolLM2-135M",
    "HuggingFaceTB/SmolLM2-360M",
    "Qwen/Qwen2.5-0.5B",
]

SAMPLE_PROMPTS = [
    "The capital of France is Paris, and the capital of Japan is",
    "def fibonacci(n):\n    if n <= 1:\n        return n\n    return",
    "Neural network quantization compresses model weights so embedded devices can",
]


def _get_variants(group_size: int = 64) -> list[tuple[str, QuantEvalConfig, bool]]:
    return [
        ("FP32 (Referans)", QuantEvalConfig(method="fp32"), True),
        ("W8A8 RTN", QuantEvalConfig(method="w8a8"), True),
        (f"W4A8 RTN (g={group_size})", QuantEvalConfig(method="w4a8", group_size=group_size), True),
        ("Naive 1.58b RTN", QuantEvalConfig(method="rtn_158"), True),
        (
            "Nodus Legacy v2 (Sentetik + Bias Yok)",
            QuantEvalConfig(
                method="nodus_legacy_v2",
                group_size=None,
                per_row=True,
                drop_bias_legacy=True,
            ),
            False,
        ),
        (
            f"Nodus v3 (g={group_size} + Calib + Bias)",
            QuantEvalConfig(
                method="nodus_v3",
                group_size=group_size,
                per_row=True,
                hadamard_block_size=None,
            ),
            True,
        ),
        (
            f"Nodus Salient+ (g={group_size} + 10% Artık)",
            QuantEvalConfig(
                method="nodus_salient",
                group_size=group_size,
                per_row=True,
                hadamard_block_size=None,
                salient_ratio=0.10,
            ),
            True,
        ),
    ]


def _load_wikitext2_tokens(
    tokenizer: Any,
    n_calib_seqs: int,
    calib_seq_len: int,
    n_eval_seqs: int,
    eval_seq_len: int,
) -> tuple[list[torch.Tensor], list[torch.Tensor], dict[str, int]]:
    local_split = REPO_ROOT / "tests" / "data" / "wikitext2_splits.json"
    if local_split.is_file():
        payload = json.loads(local_split.read_text(encoding="utf-8"))
        calib_text = str(payload["calib_text"])
        eval_text = str(payload["eval_text"])
    else:
        from datasets import load_dataset

        ds_train = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
        ds_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        calib_text = "\n\n".join(t for t in ds_train["text"] if len(t.strip()) > 32)[:250000]
        eval_text = "\n\n".join(t for t in ds_test["text"] if len(t.strip()) > 32)[:160000]

    calib_ids = tokenizer(calib_text, return_tensors="pt")["input_ids"][0]
    eval_ids = tokenizer(eval_text, return_tensors="pt")["input_ids"][0]

    calib_batches: list[torch.Tensor] = []
    for i in range(n_calib_seqs):
        start = i * calib_seq_len
        end = start + calib_seq_len
        if end > calib_ids.shape[0]:
            break
        calib_batches.append(calib_ids[start:end].unsqueeze(0))

    eval_batches: list[torch.Tensor] = []
    for i in range(n_eval_seqs):
        start = i * eval_seq_len
        end = start + eval_seq_len
        if end > eval_ids.shape[0]:
            break
        eval_batches.append(eval_ids[start:end].unsqueeze(0))

    return calib_batches, eval_batches, {
        "n_calib_seqs": len(calib_batches),
        "calib_seq_len": calib_seq_len,
        "total_calib_tokens": sum(int(b.numel()) for b in calib_batches),
        "n_eval_seqs": len(eval_batches),
        "eval_seq_len": eval_seq_len,
        "total_eval_tokens": sum(int(b.numel() - 1) for b in eval_batches),
    }


def _load_hf_model(model_id: str, local_only: bool):
    from transformers import AutoModelForCausalLM

    try:
        return AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True,
            local_files_only=local_only,
        )
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch.float32,
            low_cpu_mem_usage=True,
            local_files_only=local_only,
        )


def _get_sample_prompts() -> list[str]:
    cfg_path = REPO_ROOT / "tests" / "data" / "benchmark_config.json"
    if cfg_path.is_file():
        try:
            prompts = json.loads(cfg_path.read_text(encoding="utf-8")).get("sample_prompts")
            if isinstance(prompts, list) and prompts:
                return [str(p) for p in prompts]
        except Exception:
            pass
    return SAMPLE_PROMPTS


def benchmark_single_hf_model(
    model_id: str,
    n_calib_seqs: int = 16,
    calib_seq_len: int = 128,
    n_eval_seqs: int = 12,
    eval_seq_len: int = 128,
    group_size: int = 64,
    run_qwen_failure_ablations: bool = True,
) -> dict[str, Any]:
    from transformers import AutoTokenizer

    print(f"\n=== Benchmarking LLM: {model_id} ===", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    calib_batches, eval_batches, split_info = _load_wikitext2_tokens(
        tokenizer,
        n_calib_seqs=n_calib_seqs,
        calib_seq_len=calib_seq_len,
        n_eval_seqs=n_eval_seqs,
        eval_seq_len=eval_seq_len,
    )
    print(
        f"  WikiText-2 split ready: {split_info['total_calib_tokens']} calib tokens, "
        f"{split_info['total_eval_tokens']} eval tokens",
        flush=True,
    )

    variants = list(_get_variants(group_size=group_size))
    # Qwen2.5 üzerinde başarısızlık kök-nedeni ablazyonları:
    # (1) Legacy'de bias olmadan da real calib mi yoksa group_size mı kurtarıyor?
    # (2) lm_head 1.58-bit kuantalama 152K sözlükte nasıl çöküş yaratıyor?
    if run_qwen_failure_ablations and "qwen" in model_id.lower():
        variants.extend(
            [
                (
                    "Ablation: v2 Per-Row (Bias Var, Real Calib)",
                    QuantEvalConfig(method="nodus_v3", group_size=None, per_row=True, drop_bias_legacy=False),
                    True,
                ),
                (
                    f"Ablation: v3 (g={group_size}, Bias Düşürülmüş)",
                    QuantEvalConfig(method="nodus_v3", group_size=group_size, per_row=True, drop_bias_legacy=True),
                    True,
                ),
                (
                    f"Ablation: v3 (g={group_size} + LM Head 1.58b)",
                    QuantEvalConfig(method="nodus_v3", group_size=group_size, per_row=True, quantize_lm_head=True),
                    True,
                ),
            ]
        )

    rows: list[dict[str, Any]] = []
    samples_by_method: dict[str, list[dict[str, str]]] = {}
    arch_info: dict[str, Any] = {}

    with tempfile.TemporaryDirectory() as cache_tmp:
        cache_dir = Path(cache_tmp) / "fp32_logits"
        cache_dir.mkdir(parents=True, exist_ok=True)

        for idx, (label, qcfg, use_real) in enumerate(variants):
            # İlk yükleme indirir, sonraki varyantlar yerel SSD önbelleğinden okur
            local_only = idx > 0
            model = _load_hf_model(model_id, local_only=local_only)
            if idx == 0:
                cfg = model.config
                has_qkv_bias = any(
                    getattr(mod, "bias", None) is not None
                    for name, mod in model.named_modules()
                    if any(k in name for k in ("q_proj", "k_proj", "v_proj"))
                )
                arch_info = {
                    "model_id": model_id,
                    "architectures": getattr(cfg, "architectures", []),
                    "hidden_size": int(getattr(cfg, "hidden_size", 0)),
                    "intermediate_size": int(getattr(cfg, "intermediate_size", 0)),
                    "num_hidden_layers": int(getattr(cfg, "num_hidden_layers", 0)),
                    "num_attention_heads": int(getattr(cfg, "num_attention_heads", 0)),
                    "num_key_value_heads": int(getattr(cfg, "num_key_value_heads", 0)),
                    "vocab_size": int(getattr(cfg, "vocab_size", 0)),
                    "rope_theta": float(getattr(cfg, "rope_theta", 10000.0)),
                    "has_qkv_bias": bool(has_qkv_bias),
                    "total_params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
                }

            calib_stat = calibrate_and_quantize_model(
                model,
                calib_batches if use_real else None,
                qcfg,
                max_sample_rows=512,
                use_real_calib=use_real,
                seed=42,
            )
            eval_stat = evaluate_lm_streaming(
                model,
                eval_batches,
                ref_cache_dir=cache_dir,
                save_as_ref=(idx == 0),
            )
            mem_stat = compute_model_memory_stats(model)

            # Ana karşılaştırma modlarında niteliksel metin üretimi örneği topla
            if not label.startswith("Ablation:"):
                samples_by_method[label] = generate_greedy_text(
                    model, tokenizer, _get_sample_prompts(), max_new_tokens=28
                )

            row = {
                "method": label,
                "use_real_calib": bool(use_real),
                "calib_sec": calib_stat.get("elapsed_sec", 0.0),
                **eval_stat,
                **mem_stat,
            }
            rows.append(row)
            print(
                f"  [{idx+1}/{len(variants)}] {label:42s} | "
                f"PPL={row['perplexity']:9.3f} | KL={row.get('kl_divergence', 0.0):7.4f} | "
                f"Top1={row.get('top1_match_pct', 100.0):5.1f}% | "
                f"Lin={row['linear_mb']:6.1f}MB ({row['eff_bits_per_linear_weight']:.2f}b) | "
                f"Calib={row['calib_sec']:.1f}s",
                flush=True,
            )

            del model
            gc.collect()

    return {
        "architecture": arch_info,
        "dataset_split": {"dataset": "wikitext-2-raw-v1", **split_info},
        "results": rows,
        "sample_generations": samples_by_method,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Nodus Compiler Kapsamlı Karşılaştırmalı Benchmark Çalıştırıcısı")
    parser.add_argument(
        "--models",
        nargs="*",
        default=DEFAULT_LLM_MODELS,
        help="HuggingFace model kimlikleri",
    )
    parser.add_argument(
        "--out",
        default=str(REPO_ROOT / "benchmark_results.json"),
        help="Çıktı JSON dosyası",
    )
    parser.add_argument("--calib-seqs", type=int, default=16)
    parser.add_argument("--calib-len", type=int, default=128)
    parser.add_argument("--eval-seqs", type=int, default=12)
    parser.add_argument("--eval-len", type=int, default=128)
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--skip-llm", action="store_true")
    args = parser.parse_args(argv)

    torch.set_num_threads(min(4, max(1, os.cpu_count() or 4)))

    t_start = time.perf_counter()
    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "cpu_threads": torch.get_num_threads(),
        },
        "tinyml": None,
        "llms": [],
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print("=== Running TinyML Sensor MLP + Stress MLP + C99 Benchmarks ===", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        payload["tinyml"] = run_tinyml_end_to_end_benchmark(
            runtime_c_dir=REPO_ROOT / "runtime_c",
            work_dir=Path(tmp),
            hard_regime=False,
        )
        payload["tinyml_hard"] = run_tinyml_end_to_end_benchmark(
            runtime_c_dir=REPO_ROOT / "runtime_c",
            work_dir=Path(tmp),
            hard_regime=True,
        )
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"TinyML Easy FP32={payload['tinyml']['fp32_accuracy_pct']}% -> C99={payload['tinyml']['c99_deployment']['c99_accuracy_pct']}% | "
        f"Hard FP32={payload['tinyml_hard']['fp32_accuracy_pct']}% -> C99={payload['tinyml_hard']['c99_deployment']['c99_accuracy_pct']}%",
        flush=True,
    )

    if not args.skip_llm:
        for model_id in args.models:
            res = benchmark_single_hf_model(
                model_id=model_id,
                n_calib_seqs=args.calib_seqs,
                calib_seq_len=args.calib_len,
                n_eval_seqs=args.eval_seqs,
                eval_seq_len=args.eval_len,
                group_size=args.group_size,
            )
            payload["llms"].append(res)
            out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            gc.collect()

    payload["total_wall_sec"] = round(time.perf_counter() - t_start, 2)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nBenchmark suite finished in {payload['total_wall_sec']}s -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
