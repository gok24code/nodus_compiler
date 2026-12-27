from __future__ import annotations

import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from compiler import CompileConfig, compile_model_ir
from frontend.ir import LayerIR, ModelIR, TensorIR
from nodus_eval.baselines import RehabilitatedLinear
from simulator.bit_accurate import NodusSimulator


def compute_model_memory_stats(model: nn.Module) -> dict[str, float]:
    """
    Modelin doğrusal blokları ve tam ayak izi için gerçek bit-paketli bellek
    istatistiklerini (MB, bit/ağırlık, sıkıştırma oranı) hesaplar.
    """
    linear_params = 0
    linear_payload_bytes = 0.0
    linear_extra_bytes = 0.0

    other_params = 0
    other_fp16_bytes = 0.0
    other_fp32_bytes = 0.0

    # Bağlı (tied) embed_tokens / lm_head çift sayımını engelle
    seen_ptrs: set[int] = set()

    for name, mod in model.named_modules():
        if isinstance(mod, RehabilitatedLinear):
            linear_params += mod.in_features * mod.out_features
            wb, eb = mod.effective_bytes()
            linear_payload_bytes += wb
            linear_extra_bytes += eb
        elif isinstance(mod, nn.Linear):
            n_p = mod.in_features * mod.out_features
            if "lm_head" in name:
                other_params += n_p
                other_fp32_bytes += float(n_p * 4)
                other_fp16_bytes += float(n_p * 2)
                seen_ptrs.add(mod.weight.data_ptr())
            else:
                linear_params += n_p
                linear_payload_bytes += float(n_p * 4)
                if mod.bias is not None:
                    linear_extra_bytes += float(mod.bias.numel() * 4)
        elif isinstance(mod, nn.Embedding):
            if mod.weight.data_ptr() not in seen_ptrs:
                n_p = int(mod.weight.numel())
                other_params += n_p
                other_fp32_bytes += float(n_p * 4)
                other_fp16_bytes += float(n_p * 2)
                seen_ptrs.add(mod.weight.data_ptr())
        elif len(list(mod.children())) == 0:
            for p in mod.parameters(recurse=False):
                n_p = int(p.numel())
                other_params += n_p
                other_fp32_bytes += float(n_p * 4)
                other_fp16_bytes += float(n_p * 2)

    linear_total_bytes = linear_payload_bytes + linear_extra_bytes
    linear_fp32_bytes = float(linear_params * 4)
    linear_fp16_bytes = float(linear_params * 2)

    total_bytes_with_fp16_emb = linear_total_bytes + other_fp16_bytes
    total_fp32_bytes = linear_fp32_bytes + other_fp32_bytes
    total_fp16_bytes = linear_fp16_bytes + other_fp16_bytes

    eff_bits_linear = (linear_total_bytes * 8.0 / float(linear_params)) if linear_params > 0 else 32.0
    comp_linear_vs_fp16 = (linear_fp16_bytes / linear_total_bytes) if linear_total_bytes > 0 else 1.0
    comp_linear_vs_fp32 = (linear_fp32_bytes / linear_total_bytes) if linear_total_bytes > 0 else 1.0
    comp_total_vs_fp16 = (total_fp16_bytes / total_bytes_with_fp16_emb) if total_bytes_with_fp16_emb > 0 else 1.0

    return {
        "linear_params_m": round(linear_params / 1e6, 3),
        "other_params_m": round(other_params / 1e6, 3),
        "linear_mb": round(linear_total_bytes / (1024.0 * 1024.0), 3),
        "linear_fp16_mb": round(linear_fp16_bytes / (1024.0 * 1024.0), 3),
        "total_with_fp16_emb_mb": round(total_bytes_with_fp16_emb / (1024.0 * 1024.0), 3),
        "total_fp16_mb": round(total_fp16_bytes / (1024.0 * 1024.0), 3),
        "total_fp32_mb": round(total_fp32_bytes / (1024.0 * 1024.0), 3),
        "eff_bits_per_linear_weight": round(eff_bits_linear, 3),
        "linear_compression_vs_fp16": round(comp_linear_vs_fp16, 2),
        "linear_compression_vs_fp32": round(comp_linear_vs_fp32, 2),
        "total_compression_vs_fp16": round(comp_total_vs_fp16, 2),
    }


def evaluate_lm_streaming(
    model: nn.Module,
    eval_batches: list[torch.Tensor],
    ref_cache_dir: Path | None = None,
    save_as_ref: bool = False,
) -> dict[str, float]:
    """
    Sabit eval dizileri üzerinde Perplexity (PPL) ve opsiyonel FP32 referans
    disk önbelleğine karşı KL-Divergence, Top-1 / Top-5 Eşleşme (%) ve
    Logit Kosinüs Benzerliği ölçer. Büyük vokabülerlerde dahi Düşük RAM harcar.
    """
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    total_kl = 0.0
    top1_hits = 0
    top5_hits = 0
    cos_sum = 0.0
    n_kl_tokens = 0

    t0 = time.perf_counter()
    with torch.no_grad():
        for b_idx, input_ids in enumerate(eval_batches):
            out = model(input_ids=input_ids, use_cache=False)
            logits = out.logits if hasattr(out, "logits") else out
            # Kaydırmalı sonraki-token tahmini
            shift_logits = logits[:, :-1, :].float()
            shift_labels = input_ids[:, 1:]
            bsz, t_len, vocab = shift_logits.shape
            flat_logits = shift_logits.reshape(-1, vocab)
            flat_labels = shift_labels.reshape(-1)

            loss = F.cross_entropy(flat_logits, flat_labels, reduction="sum")
            total_nll += float(loss.item())
            total_tokens += int(flat_labels.numel())

            if ref_cache_dir is not None:
                cache_file = ref_cache_dir / f"logits_{b_idx}.pt"
                if save_as_ref:
                    torch.save(flat_logits.half().cpu(), cache_file)
                    ref_logits = flat_logits
                else:
                    ref_logits = torch.load(cache_file, map_location="cpu").float()

                p_ref = F.softmax(ref_logits, dim=-1)
                log_p_ref = F.log_softmax(ref_logits, dim=-1)
                log_p_q = F.log_softmax(flat_logits, dim=-1)
                # KL(P_ref || P_q) = sum P_ref * (log P_ref - log P_q)
                kl = torch.sum(p_ref * (log_p_ref - log_p_q), dim=-1)
                kl = torch.clamp(kl, min=0.0)
                total_kl += float(torch.sum(kl).item())

                ref_top1 = torch.argmax(ref_logits, dim=-1)
                q_top1 = torch.argmax(flat_logits, dim=-1)
                q_top5 = torch.topk(flat_logits, k=min(5, vocab), dim=-1).indices
                top1_hits += int(torch.sum(q_top1 == ref_top1).item())
                top5_hits += int(torch.sum(q_top5 == ref_top1.unsqueeze(1)).item())

                cos_vec = F.cosine_similarity(ref_logits, flat_logits, dim=-1)
                cos_sum += float(torch.sum(cos_vec).item())
                n_kl_tokens += int(flat_labels.numel())

                del ref_logits, p_ref, log_p_ref, log_p_q

    elapsed = max(1e-6, time.perf_counter() - t0)
    avg_nll = total_nll / float(max(1, total_tokens))
    ppl = math.exp(min(avg_nll, 30.0))

    res: dict[str, float] = {
        "n_eval_tokens": float(total_tokens),
        "nll": round(avg_nll, 5),
        "perplexity": round(ppl, 4),
        "eval_sec": round(elapsed, 3),
        "tok_per_sec": round(float(total_tokens) / elapsed, 1),
    }
    if n_kl_tokens > 0:
        res["kl_divergence"] = round(total_kl / float(n_kl_tokens), 5)
        res["top1_match_pct"] = round(100.0 * float(top1_hits) / float(n_kl_tokens), 2)
        res["top5_match_pct"] = round(100.0 * float(top5_hits) / float(n_kl_tokens), 2)
        res["logit_cosine"] = round(cos_sum / float(n_kl_tokens), 5)
    return res


def generate_greedy_text(
    model: nn.Module,
    tokenizer: Any,
    prompts: list[str],
    max_new_tokens: int = 32,
) -> list[dict[str, str]]:
    """Kıyaslama raporu için deterministik greedy metin üretim örnekleri üretir."""
    model.eval()
    outputs: list[dict[str, str]] = []
    eos_id = getattr(tokenizer, "eos_token_id", None)
    with torch.no_grad():
        for prompt in prompts:
            enc = tokenizer(prompt, return_tensors="pt")
            ids = enc["input_ids"]
            orig_len = ids.shape[1]
            for _ in range(max_new_tokens):
                out = model(input_ids=ids, use_cache=False)
                next_logits = out.logits[:, -1, :].float()
                next_tok = torch.argmax(next_logits, dim=-1, keepdim=True)
                ids = torch.cat([ids, next_tok], dim=1)
                if eos_id is not None and int(next_tok.item()) == int(eos_id):
                    break
            gen_text = tokenizer.decode(ids[0, orig_len:], skip_special_tokens=True)
            outputs.append({"prompt": prompt, "completion": gen_text})
    return outputs


def build_imu_tinyml_dataset(
    n_train: int = 1800,
    n_test: int = 500,
    in_dim: int = 64,
    n_classes: int = 6,
    seed: int = 2026,
    hard_regime: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Gömülü / robotik çoklu spektral IMU/Radar sensör sınıflandırma görevi üretir.
    hard_regime=True iken kanallar arası 20x ölçek farkı, ince genlik/faz ayrımı
    ve bias-bağımlı kaydırılmış karar sınırları içerir.
    """
    rng = np.random.default_rng(seed)

    def _sample(n: int) -> tuple[np.ndarray, np.ndarray]:
        t = np.linspace(0.0, 1.0, in_dim, dtype=np.float32)
        X = np.zeros((n, in_dim), dtype=np.float32)
        y = np.zeros(n, dtype=np.int64)
        ch_scales = np.ones(in_dim, dtype=np.float32)
        if hard_regime:
            ch_scales[: in_dim // 4] = 0.25
            ch_scales[in_dim // 4 : in_dim // 2] = 6.0
            ch_scales[in_dim // 2 : (3 * in_dim) // 4] = 0.4
            ch_scales[(3 * in_dim) // 4 :] = 12.0
        for i in range(n):
            c = i % n_classes
            if not hard_regime:
                freq = 1.5 + 1.15 * c
                phase = rng.uniform(0.0, 2.0 * np.pi)
                amp = 1.0 + 0.12 * c + rng.normal(0.0, 0.08)
                sig = amp * np.sin(2.0 * np.pi * freq * t + phase)
                if c >= 3:
                    sig += 0.55 * np.cos(2.0 * np.pi * (freq * 2.1) * t - 0.5 * phase)
                pulse_pos = int((c + 1) * in_dim // (n_classes + 2))
                sig[pulse_pos] += (2.4 if c % 2 == 0 else -2.4)
                sig += rng.normal(0.0, 0.22, size=in_dim).astype(np.float32)
            else:
                # 16 sınıf: sıkışık frekans/faz aralığı + ortak DC/bias kayması + yüksek dinamik aralık
                f1 = 2.0 + 0.45 * (c // 2)
                f2 = 5.5 + 0.70 * (c % 4)
                phase = 0.35 * (c % 2) + rng.normal(0.0, 0.15)
                sig = (
                    0.85 * np.sin(2.0 * np.pi * f1 * t + phase)
                    + 0.45 * np.cos(2.0 * np.pi * f2 * t - 0.4 * phase)
                )
                # Darbe kodu kanalları
                idx_a = (c * 3 + 5) % (in_dim // 2)
                idx_b = (in_dim // 2) + ((c * 5 + 3) % (in_dim // 2))
                sig[idx_a] += 1.6
                sig[idx_b] -= 1.4
                # Bias'ı kritik hale getiren sınıf-bağımlı DC ofseti + heterojen kanal ölçeği
                sig = (sig + 1.25 + 0.08 * c) * ch_scales
                sig += rng.normal(0.0, 0.14, size=in_dim).astype(np.float32) * ch_scales
            X[i] = sig
            y[i] = c
        perm = rng.permutation(n)
        return X[perm], y[perm]

    X_tr, y_tr = _sample(n_train)
    X_te, y_te = _sample(n_test)
    return (
        torch.from_numpy(X_tr),
        torch.from_numpy(y_tr),
        torch.from_numpy(X_te),
        torch.from_numpy(y_te),
    )


class TinyMLSensorMLP(nn.Module):
    """QAT olmadan standart FP32 eğitilen kompakt C99-uyumlu MLP sınıflandırıcı."""

    def __init__(self, in_dim: int = 64, hidden_dim: int = 128, n_classes: int = 6):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim, bias=True)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.fc3 = nn.Linear(hidden_dim, n_classes, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.fc1(x))
        h = F.relu(self.fc2(h))
        return self.fc3(h)


def run_tinyml_end_to_end_benchmark(
    runtime_c_dir: Path,
    work_dir: Path,
    seed: int = 2026,
    hard_regime: bool = False,
) -> dict[str, Any]:
    """
    QAT'sız eğitilmiş TinyML MLP ağını tüm kuantalama modlarında ve gerçek
    C99 ikili derlemesinde uçtan uca test edip bit-exact doğrular.
    """
    torch.manual_seed(seed)
    n_classes = 16 if hard_regime else 6
    n_train = 2800 if hard_regime else 1800
    n_test = 600 if hard_regime else 500
    epochs = 280 if hard_regime else 180
    X_tr, y_tr, X_te, y_te = build_imu_tinyml_dataset(
        n_train=n_train, n_test=n_test, in_dim=64, n_classes=n_classes, seed=seed, hard_regime=hard_regime
    )

    model_fp32 = TinyMLSensorMLP(in_dim=64, hidden_dim=128, n_classes=n_classes)
    opt = torch.optim.AdamW(model_fp32.parameters(), lr=3e-3, weight_decay=1e-4)
    for _ in range(epochs):
        opt.zero_grad()
        logits = model_fp32(X_tr)
        loss = F.cross_entropy(logits, y_tr)
        loss.backward()
        opt.step()

    model_fp32.eval()
    with torch.no_grad():
        fp32_logits = model_fp32(X_te)
        fp32_preds = torch.argmax(fp32_logits, dim=-1)
        fp32_acc = float(torch.mean((fp32_preds == y_te).float()).item() * 100.0)

    # Katman bazlı gerçek aktivasyonları topla
    with torch.no_grad():
        h1_calib = F.relu(model_fp32.fc1(X_tr[:256])).numpy()
        h2_calib = F.relu(model_fp32.fc2(torch.from_numpy(h1_calib))).numpy()
        calib_map = {
            "fc1.weight": X_tr[:256].numpy(),
            "fc2.weight": h1_calib,
            "fc3.weight": h2_calib,
        }

    # Karşılaştırma 1: PyTorch üzerinden W8A8, W4A8, Naive RTN 1.58b, Nodus v3, Nodus Salient+
    import copy
    from nodus_eval.baselines import QuantEvalConfig
    from nodus_eval.pytorch_hybrid import calibrate_and_quantize_model

    calib_batches = [X_tr[i : i + 64] for i in range(0, 256, 64)]
    variants: list[tuple[str, QuantEvalConfig, bool]] = [
        ("FP32", QuantEvalConfig(method="fp32"), True),
        ("W8A8 RTN", QuantEvalConfig(method="w8a8"), True),
        ("W4A8 RTN (g=32)", QuantEvalConfig(method="w4a8", group_size=32), True),
        ("Naive 1.58b RTN", QuantEvalConfig(method="rtn_158"), True),
        ("Nodus Legacy v2 (No Bias/Noise)", QuantEvalConfig(method="nodus_legacy_v2", group_size=None, per_row=True, drop_bias_legacy=True), False),
        ("Nodus v3 (g=32 + Bias + Calib)", QuantEvalConfig(method="nodus_v3", group_size=32, per_row=True), True),
        ("Nodus Salient+ (g=32 + 10%)", QuantEvalConfig(method="nodus_salient", group_size=32, per_row=True, salient_ratio=0.10), True),
    ]

    tinyml_results: list[dict[str, Any]] = []
    for label, qcfg, use_real in variants:
        m = copy.deepcopy(model_fp32)
        if qcfg.method != "fp32":
            calibrate_and_quantize_model(m, calib_batches, qcfg, use_real_calib=use_real, seed=seed)
        with torch.no_grad():
            q_logits = m(X_te).float()
            q_preds = torch.argmax(q_logits, dim=-1)
            acc = float(torch.mean((q_preds == y_te).float()).item() * 100.0)
            agree = float(torch.mean((q_preds == fp32_preds).float()).item() * 100.0)
            cos = float(torch.mean(F.cosine_similarity(fp32_logits, q_logits, dim=-1)).item())
        mem = compute_model_memory_stats(m)
        tinyml_results.append(
            {
                "method": label,
                "accuracy_pct": round(acc, 2),
                "fp32_agreement_pct": round(agree, 2),
                "logit_cosine": round(cos, 5),
                "weight_bytes_kb": round(mem["linear_mb"] * 1024.0, 2),
                "eff_bits": mem["eff_bits_per_linear_weight"],
            }
        )

    # Karşılaştırma 2: Gerçek Nodus Compiler IR -> .nodus v3 + C99 derlemesi & çalıştırma
    layers_ir = []
    for lid, (lname, lin) in enumerate([("fc1", model_fp32.fc1), ("fc2", model_fp32.fc2), ("fc3", model_fp32.fc3)]):
        w_np = lin.weight.detach().numpy().astype(np.float32)
        b_np = lin.bias.detach().numpy().astype(np.float32)
        layers_ir.append(
            LayerIR(
                layer_id=lid,
                op_type="linear",
                weight=TensorIR(name=f"{lname}.weight", data=w_np, dtype="float32"),
                in_features=int(lin.in_features),
                out_features=int(lin.out_features),
                bias=TensorIR(name=f"{lname}.bias", data=b_np, dtype="float32"),
            )
        )

    model_ir = ModelIR(
        arch=("tinyml_hard_16cls_mlp" if hard_regime else "tinyml_sensor_mlp"),
        dim=64,
        hidden_dim=128,
        n_layers=3,
        n_heads=1,
        vocab_size=n_classes,
        seq_len=1,
        layers=layers_ir,
        original_vocab_size=n_classes,
    )

    c99_dir = Path(work_dir) / ("tinyml_hard_c99_out" if hard_regime else "tinyml_c99_out")
    c99_dir.mkdir(parents=True, exist_ok=True)
    report = compile_model_ir(
        model_ir,
        out_dir=c99_dir,
        config=CompileConfig(
            max_vocab=64,
            max_sram_bytes=65536,
            group_size=32,
            per_row_scales=True,
            verify_bit_accurate=True,
            symbol_prefix="tinyml",
        ),
        calibration_inputs=calib_map,
    )

    sim = NodusSimulator.from_file(report.nodus_bin_path)
    c99_correct = 0
    py_sim_correct = 0
    max_c_py_diff = 0.0

    # C99 sürücü üret ve test örneklerini GERÇEK C99 kodunda koştur
    x_test_np = X_te.numpy().astype(np.float32)
    n_test_samples = int(x_test_np.shape[0])
    flat_inputs = ", ".join(f"{float(v):.9g}f" for v in x_test_np.reshape(-1))
    drv_c = c99_dir / "tinyml_bench.c"
    drv_c.write_text(
        f"""
#include <stdio.h>
#include <stdint.h>
#include <time.h>
#include "nodus_runtime.h"
#include "tinyml_model.h"

static uint8_t arena_buf[TINYML_ARENA_SIZE];
static const float test_inputs[{n_test_samples} * 64] = {{ {flat_inputs} }};

int main(void) {{
    NodusModel model;
    NodusArena arena;
    float scratch_f32[128];
    int8_t scratch_i8[128];
    int n, i;
    clock_t t0, t1;
    double elapsed_ms;

    if (nodus_init(&model, tinyml_weights_flash) != NODUS_OK) return 10;
    if (nodus_arena_init(&arena, arena_buf, sizeof(arena_buf), model.header) != NODUS_OK) return 11;

    t0 = clock();
    for (n = 0; n < {n_test_samples}; ++n) {{
        const float* x_in = test_inputs + ((size_t)n * 64u);
        if (nodus_layer_forward(&model, 0u, arena.hb, x_in, scratch_f32, scratch_i8) != NODUS_OK) return 12;
        for (i = 0; i < 128; ++i) {{
            if (arena.hb[i] < 0.0f) arena.hb[i] = 0.0f;
        }}
        if (nodus_layer_forward(&model, 1u, scratch_f32, arena.hb, arena.xb, scratch_i8) != NODUS_OK) return 13;
        for (i = 0; i < 128; ++i) {{
            if (scratch_f32[i] < 0.0f) scratch_f32[i] = 0.0f;
        }}
        if (nodus_layer_forward(&model, 2u, arena.logits, scratch_f32, arena.xb, scratch_i8) != NODUS_OK) return 14;
        if (n == 0) {{
            for (i = 0; i < {n_classes}; ++i) printf("LOGIT0 %.9g\\n", arena.logits[i]);
        }}
        int best = 0;
        for (i = 1; i < {n_classes}; ++i) {{
            if (arena.logits[i] > arena.logits[best]) best = i;
        }}
        printf("PRED %d\\n", best);
    }}
    t1 = clock();
    elapsed_ms = (double)(t1 - t0) * 1000.0 / (double)CLOCKS_PER_SEC;
    printf("TIME_MS %.6f\\n", elapsed_ms);
    return 0;
}}
""",
        encoding="utf-8",
    )

    cc_bin = shutil.which("cc") or shutil.which("clang") or "cc"
    exe_path = c99_dir / "tinyml_bench"
    subprocess.run(
        [
            cc_bin,
            "-O2",
            "-std=c99",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pedantic",
            f"-I{runtime_c_dir}",
            f"-I{c99_dir}",
            str(runtime_c_dir / "nodus_runtime.c"),
            str(drv_c),
            "-o",
            str(exe_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    res_run = subprocess.run([str(exe_path)], check=True, capture_output=True, text=True)

    c_logits0: list[float] = []
    c_preds: list[int] = []
    c_time_ms = 0.0
    for line in res_run.stdout.strip().splitlines():
        if line.startswith("LOGIT0 "):
            c_logits0.append(float(line.split()[1]))
        elif line.startswith("PRED "):
            c_preds.append(int(line.split()[1]))
        elif line.startswith("TIME_MS "):
            c_time_ms = float(line.split()[1])

    y_te_np = y_te.numpy()
    for n in range(x_test_np.shape[0]):
        h0 = np.maximum(sim.forward_layer(0, x_test_np[n]), 0.0)
        h1 = np.maximum(sim.forward_layer(1, h0), 0.0)
        logits_py = sim.forward_layer(2, h1)
        if n == 0:
            max_c_py_diff = float(np.max(np.abs(np.array(c_logits0, dtype=np.float32) - logits_py)))
        if int(np.argmax(logits_py)) == int(y_te_np[n]):
            py_sim_correct += 1
        if c_preds[n] == int(y_te_np[n]):
            c99_correct += 1

    task_desc = (
        "16-Class High-Dynamic-Range (48x Scale Disparity + Bias Offset) Stress MLP (64->128->128->16, QAT-Free)"
        if hard_regime
        else "6-Class Non-Linear IMU Sensor Waveform + Impulse Classification (64->128->128->6, QAT-Free)"
    )
    return {
        "task": task_desc,
        "fp32_accuracy_pct": round(fp32_acc, 2),
        "variants": tinyml_results,
        "c99_deployment": {
            "nodus_version": 3,
            "group_size": 32,
            "fp32_bytes": report.fp32_weight_bytes,
            "nodus_bytes": report.nodus_binary_bytes,
            "compression_ratio": round(report.compression_ratio, 2),
            "sram_arena_bytes": report.arena_plan["total_bytes"],
            "c99_accuracy_pct": round(100.0 * float(c99_correct) / float(x_test_np.shape[0]), 2),
            "python_sim_accuracy_pct": round(100.0 * float(py_sim_correct) / float(x_test_np.shape[0]), 2),
            "c99_vs_python_max_diff": max_c_py_diff,
            "n_test_samples": n_test_samples,
            "c99_total_ms": round(c_time_ms, 3),
            "c99_us_per_inference": round((c_time_ms * 1000.0) / float(x_test_np.shape[0]), 2),
        },
    }
