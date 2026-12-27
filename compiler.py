from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import numpy as np

from backend.bit_packer import export_nodus_binary
from backend.c99_codegen import generate_c_model_header
from backend.memory_planner import compute_arena_plan, compute_paged_sram_plan
from frontend.ir import ModelIR
from frontend.loader import load_model_to_ir
from nodus_math.core.gptq_ternary import (
    evaluate_cosine_similarity,
    rehabilitate_and_quantize_layer,
)
from nodus_math.core.transformer_calib import collect_transformer_calibration_activations
from simulator.bit_accurate import NodusSimulator


@dataclass
class CompileConfig:
    max_vocab: int = 4096
    max_sram_bytes: int = 262144  # 256 KB varsayılan MCU SRAM sınırı
    max_seq_len: int | None = None
    weight_slab_bytes: int = 4096
    hadamard_block_size: int | None = None  # None = otomatik, 0 = kapalı
    enable_smoothquant: bool = False
    smooth_alpha: float = 0.5
    damp_percent: float = 0.05
    gptq_block_size: int = 128
    actorder: bool | None = None
    per_row_scales: bool = True
    group_size: int | None = None
    salient_ratio: float = 0.0
    sparse_ffn_layout: bool = True
    verify_bit_accurate: bool = True
    symbol_prefix: str = "nodus"
    keep_token_ids: list[int] | None = None
    seed: int = 42


@dataclass
class CompileReport:
    model_arch: str
    n_layers: int
    original_vocab_size: int
    pruned_vocab_size: int
    fp32_weight_bytes: int
    nodus_binary_bytes: int
    compression_ratio: float
    arena_plan: dict
    nodus_bin_path: str
    c_header_path: str
    layer_reports: list[dict] = field(default_factory=list)
    mean_baseline_cosine: float = 0.0
    mean_rehabilitated_cosine: float = 0.0
    mean_sim_cosine: float | None = None


def _resolve_layer_calibration(
    layer_name: str,
    in_features: int,
    calibration_inputs: np.ndarray | dict[str, np.ndarray] | None,
    running_acts: np.ndarray | None,
    rng: np.random.Generator,
) -> np.ndarray | None:
    if isinstance(calibration_inputs, dict):
        if layer_name in calibration_inputs:
            arr = np.asarray(calibration_inputs[layer_name], dtype=np.float64)
            return arr[None, :] if arr.ndim == 1 else arr
    if running_acts is not None and running_acts.shape[-1] == in_features:
        return running_acts
    if isinstance(calibration_inputs, np.ndarray):
        arr = np.asarray(calibration_inputs, dtype=np.float64)
        arr_2d = arr[None, :] if arr.ndim == 1 else arr
        if arr_2d.shape[1] == in_features:
            return arr_2d
    # Kalibrasyon verisi verilmediyse sentetik Gauss kalibrasyon örneklemesi üret
    n_samples = max(64, min(256, in_features * 2))
    return rng.standard_normal((n_samples, in_features))


def compile_model_ir(
    model_ir: ModelIR,
    out_dir: str | os.PathLike[str],
    config: CompileConfig | None = None,
    calibration_inputs: np.ndarray | dict[str, np.ndarray] | None = None,
    calibration_tokens: np.ndarray | None = None,
) -> CompileReport:
    """
    ModelIR üzerinde tam Nodus derleme hattını çalıştırır:
      1. Transformer ise gerçek ileri yayılım (RMSNorm + RoPE + GQA + SwiGLU) kalibrasyonu
      2. Katman-bazlı rehabilitasyon (Hadamard rotasyonu + Hessian GPTQ 1.58-bit)
      3. Statik SRAM (veya v5 Demand-Paged Streaming SRAM) bellek planlaması ve sınır kontrolü
      4. 2-bit ağırlık paketleme ve 32-bayt hizalı .nodus ikili dosyası ihracı (v1–v5)
      5. MCU Flash gömülü C99 .h başlık dosyası üretimi
      6. Bit-accurate donanım simülatörü ile doğrulama
    """
    cfg = config or CompileConfig()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # 1. SRAM bütçesini erken doğrula (Transformer için paged streaming planı, MLP için düz arena)
    if model_ir.is_transformer:
        arena_plan = compute_paged_sram_plan(
            model_ir,
            max_sram_bytes=cfg.max_sram_bytes,
            max_seq_len=cfg.max_seq_len,
            weight_slab_bytes=cfg.weight_slab_bytes,
        )
    else:
        arena_plan = compute_arena_plan(model_ir, cfg.max_sram_bytes)

    rng = np.random.default_rng(cfg.seed)

    # Transformer modellerinde gerçek ileri yayılım kalibrasyon aktivasyonlarını topla
    resolved_calib: np.ndarray | dict[str, np.ndarray] | None = calibration_inputs
    if model_ir.is_transformer and model_ir.embed_tokens is not None and not isinstance(calibration_inputs, dict):
        if calibration_tokens is not None:
            tok_seq = np.asarray(calibration_tokens, dtype=np.int64)
        else:
            seq_len_c = min(32, max(8, int(model_ir.seq_len)))
            vocab_c = max(1, int(model_ir.embed_tokens.data.shape[0]))
            tok_seq = rng.integers(0, vocab_c, size=(4, seq_len_c), dtype=np.int64)
        resolved_calib = collect_transformer_calibration_activations(model_ir, tok_seq)

    down_proj_ids = (
        {int(blk.down_proj) for blk in model_ir.blocks}
        if (model_ir.is_transformer and cfg.sparse_ffn_layout)
        else set()
    )

    fp32_weight_bytes = 0
    fp32_originals: list[tuple[np.ndarray, np.ndarray | None, np.ndarray]] = []
    layer_reports: list[dict] = []

    running_acts: np.ndarray | None = None
    if isinstance(resolved_calib, np.ndarray):
        arr = np.asarray(resolved_calib, dtype=np.float64)
        running_acts = arr[None, :] if arr.ndim == 1 else arr

    # 2. Rehabilitasyon + 1.58-bit GPTQ kuantalama
    for layer in model_ir.layers:
        W_fp32 = np.asarray(layer.weight.data, dtype=np.float64)
        fp32_weight_bytes += int(W_fp32.size * 4)

        X_calib = _resolve_layer_calibration(
            layer.weight.name,
            layer.in_features,
            resolved_calib,
            running_acts,
            rng,
        )

        # Sparse FFN sütun-sıralı down_proj için Hadamard rotasyonu kapatılır (aktif nöron atlamasını korumak için)
        layer_hblock = 0 if int(layer.layer_id) in down_proj_ids else cfg.hadamard_block_size
        layer_salient = 0.0 if int(layer.layer_id) in down_proj_ids else cfg.salient_ratio

        rehab = rehabilitate_and_quantize_layer(
            W_fp32,
            X_calib=X_calib,
            hadamard_block_size=layer_hblock,
            enable_smoothquant=cfg.enable_smoothquant,
            smooth_alpha=cfg.smooth_alpha,
            damp_percent=cfg.damp_percent,
            gptq_block_size=cfg.gptq_block_size,
            actorder=cfg.actorder,
            per_row=cfg.per_row_scales,
            group_size=cfg.group_size,
            salient_ratio=layer_salient,
        )

        layer.salient_indices = rehab.salient_indices
        layer.residual_weights = rehab.W_q2
        layer.residual_scales = rehab.gamma2
        layer.weight.data = rehab.W_q
        layer.weight.scale = (
            np.asarray(rehab.gamma, dtype=np.float32)
            if (cfg.per_row_scales or rehab.group_size > 0)
            else float(rehab.gamma)
        )
        layer.weight.dtype = "ternary_158"
        layer.hadamard_block_size = int(rehab.hadamard_block_size)
        layer.group_size = int(rehab.group_size)
        layer.smooth_scales = rehab.smooth_scales
        layer.metrics = {
            "baseline_cosine": rehab.baseline_metrics.cosine_similarity,
            "rehabilitated_cosine": rehab.rehabilitated_metrics.cosine_similarity,
            "baseline_snr_db": rehab.baseline_metrics.snr_db,
            "rehabilitated_snr_db": rehab.rehabilitated_metrics.snr_db,
            "sparsity": rehab.rehabilitated_metrics.sparsity,
            "group_size": float(rehab.group_size),
            "salient_ratio": float(rehab.salient_ratio),
        }

        bias_arr = np.asarray(layer.bias.data, dtype=np.float64) if layer.bias is not None else None
        probe_x = X_calib[: min(16, X_calib.shape[0])] if X_calib is not None else rng.standard_normal((8, layer.in_features))
        fp32_originals.append((W_fp32, bias_arr, probe_x))

        # Sıralı katmanlarda bir sonraki katman için aktivasyonları ilerlet
        if running_acts is not None and running_acts.shape[1] == layer.in_features:
            running_acts = running_acts @ W_fp32.T
            if bias_arr is not None:
                running_acts = running_acts + bias_arr

        gamma_arr = np.asarray(rehab.gamma, dtype=np.float64)
        scale_mode = (
            "per_group"
            if rehab.group_size > 0
            else ("per_row" if cfg.per_row_scales else "per_tensor")
        )
        layer_entry: dict = {
            "layer_id": layer.layer_id,
            "name": layer.weight.name,
            "shape": [layer.out_features, layer.in_features],
            "gamma": float(np.mean(gamma_arr)) if gamma_arr.ndim > 0 else float(gamma_arr),
            "scale_mode": scale_mode,
            "group_size": int(rehab.group_size),
            "hadamard_block_size": int(rehab.hadamard_block_size),
            "baseline_cosine": rehab.baseline_metrics.cosine_similarity,
            "rehabilitated_cosine": rehab.rehabilitated_metrics.cosine_similarity,
            "baseline_snr_db": rehab.baseline_metrics.snr_db,
            "rehabilitated_snr_db": rehab.rehabilitated_metrics.snr_db,
            "sparsity": rehab.rehabilitated_metrics.sparsity,
        }
        if gamma_arr.ndim > 0:
            layer_entry["gamma_min"] = float(np.min(gamma_arr))
            layer_entry["gamma_max"] = float(np.max(gamma_arr))
        layer_reports.append(layer_entry)

    model_ir.quant_mode = 2 if any(l.hadamard_block_size > 1 for l in model_ir.layers) else 1

    # 3. 2-bit paketleme ve .nodus binary üretimi
    nodus_bin_path = out_path / f"{cfg.symbol_prefix}_model.nodus"
    pack_info = export_nodus_binary(
        model_ir,
        nodus_bin_path,
        sparse_down_col_major=cfg.sparse_ffn_layout,
    )

    # 4. C99 MCU Flash header üretimi
    c_header_path = out_path / f"{cfg.symbol_prefix}_model.h"
    generate_c_model_header(
        nodus_bin_path=nodus_bin_path,
        arena_plan=arena_plan,
        out_header_path=c_header_path,
        symbol_prefix=cfg.symbol_prefix,
    )

    # 5. Bit-accurate donanım simülasyonu doğrulaması
    mean_sim_cos: float | None = None
    if cfg.verify_bit_accurate:
        sim = NodusSimulator.from_file(nodus_bin_path)
        sim_cosines: list[float] = []
        for idx, (W_fp32, bias_arr, probe_x) in enumerate(fp32_originals):
            y_refs = probe_x @ W_fp32.T
            if bias_arr is not None:
                y_refs = y_refs + bias_arr
            y_sims = np.stack([sim.forward_layer(idx, row) for row in probe_x], axis=0)
            cos = evaluate_cosine_similarity(y_refs, y_sims)
            layer_reports[idx]["sim_cosine"] = cos
            sim_cosines.append(cos)
        mean_sim_cos = float(np.mean(sim_cosines)) if sim_cosines else 1.0

    nodus_bytes = int(pack_info["total_bytes"])
    compression_ratio = float(fp32_weight_bytes) / float(max(nodus_bytes, 1))
    mean_base = float(np.mean([r["baseline_cosine"] for r in layer_reports]))
    mean_rehab = float(np.mean([r["rehabilitated_cosine"] for r in layer_reports]))

    return CompileReport(
        model_arch=model_ir.arch,
        n_layers=len(model_ir.layers),
        original_vocab_size=model_ir.original_vocab_size,
        pruned_vocab_size=model_ir.vocab_size,
        fp32_weight_bytes=fp32_weight_bytes,
        nodus_binary_bytes=nodus_bytes,
        compression_ratio=compression_ratio,
        arena_plan=arena_plan,
        nodus_bin_path=str(nodus_bin_path),
        c_header_path=str(c_header_path),
        layer_reports=layer_reports,
        mean_baseline_cosine=mean_base,
        mean_rehabilitated_cosine=mean_rehab,
        mean_sim_cosine=mean_sim_cos,
    )


def compile_model(
    model_path: str | os.PathLike[str],
    out_dir: str | os.PathLike[str],
    config: CompileConfig | None = None,
    calibration_inputs: np.ndarray | dict[str, np.ndarray] | None = None,
    calibration_tokens: np.ndarray | None = None,
) -> CompileReport:
    """
    Diskteki .safetensors klasörünü/dosyasını veya .onnx modelini okuyup uçtan uca
    .nodus ikili dosyası ve C99 .h başlık dosyasına derler.
    """
    cfg = config or CompileConfig()
    model_ir = load_model_to_ir(
        model_path,
        max_vocab=cfg.max_vocab,
        keep_token_ids=cfg.keep_token_ids,
    )
    return compile_model_ir(
        model_ir,
        out_dir=out_dir,
        config=cfg,
        calibration_inputs=calibration_inputs,
        calibration_tokens=calibration_tokens,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Nodus Compiler: 1.58-bit Model Rehabilitasyon ve C99 MCU Transcompiler"
    )
    parser.add_argument("--model", required=True, help="Model klasörü, .safetensors veya .onnx dosyası")
    parser.add_argument("--out-dir", required=True, help=".nodus ve .h çıktı dizini")
    parser.add_argument("--sram", type=int, default=262144, help="Hedef MCU SRAM bütçesi (bayt)")
    parser.add_argument("--max-seq-len", type=int, default=None, help="v5 paged KV-cache bağlam uzunluğu")
    parser.add_argument("--weight-slab", type=int, default=4096, help="v5 SRAM ağırlık akış tamponu boyutu (bayt)")
    parser.add_argument("--max-vocab", type=int, default=4096, help="Sözlük budama sınırı (0 = budama yok)")
    parser.add_argument(
        "--hadamard-block",
        type=int,
        default=None,
        help="Hadamard blok boyutu (2'nin kuvveti; 0=kapalı, boş=otomatik)",
    )
    parser.add_argument(
        "--scale-mode",
        choices=("per-row", "per-tensor"),
        default="per-row",
        help="Ağırlık ölçekleme granülaritesi (per-row = satır başına, per-tensor = katman başına)",
    )
    parser.add_argument("--group-size", type=int, default=None, help="Grup başına ölçek boyutu (v3)")
    parser.add_argument("--salient-ratio", type=float, default=0.0, help="2. artık düzlem salient sütun oranı")
    parser.add_argument("--no-sparse-down", action="store_true", help="v5 down_proj sütun-sıralı sparse düzenini kapat")
    parser.add_argument("--calibration", default=None, help="Kalibrasyon aktivasyonları (.npy veya .npz)")
    parser.add_argument("--calibration-tokens", default=None, help="Transformer kalibrasyon token ID'leri (.npy)")
    parser.add_argument("--prefix", default="nodus", help="Üretilen C sembol öneki")
    parser.add_argument("--no-verify", action="store_true", help="Bit-accurate simülasyonu atla")
    parser.add_argument("--json", action="store_true", help="Raporu JSON olarak yazdır")

    args = parser.parse_args(argv)

    calib = None
    if args.calibration:
        loaded = np.load(args.calibration)
        if isinstance(loaded, np.lib.npyio.NpzFile):
            calib = {k: loaded[k] for k in loaded.files}
        else:
            calib = loaded
    calib_tokens = np.load(args.calibration_tokens) if args.calibration_tokens else None
    cfg = CompileConfig(
        max_vocab=args.max_vocab,
        max_sram_bytes=args.sram,
        max_seq_len=args.max_seq_len,
        weight_slab_bytes=args.weight_slab,
        hadamard_block_size=args.hadamard_block,
        per_row_scales=(args.scale_mode == "per-row"),
        group_size=args.group_size,
        salient_ratio=args.salient_ratio,
        sparse_ffn_layout=not args.no_sparse_down,
        verify_bit_accurate=not args.no_verify,
        symbol_prefix=args.prefix,
    )
    report = compile_model(
        args.model,
        args.out_dir,
        config=cfg,
        calibration_inputs=calib,
        calibration_tokens=calib_tokens,
    )

    if args.json:
        print(json.dumps(report.__dict__, indent=2))
    else:
        print(f"Nodus Compiler tamamlandı ({report.model_arch})")
        print(f"  Katman sayısı       : {report.n_layers}")
        print(f"  Sözlük budama       : {report.original_vocab_size} -> {report.pruned_vocab_size}")
        print(f"  FP32 -> .nodus      : {report.fp32_weight_bytes} B -> {report.nodus_binary_bytes} B ({report.compression_ratio:.2f}x)")
        print(f"  SRAM Arena          : {report.arena_plan['total_bytes']} / {report.arena_plan['max_sram_bytes']} B ({report.arena_plan['utilization_pct']}%)")
        print(f"  RTN Ort. Kosinüs    : {report.mean_baseline_cosine:.5f}")
        print(f"  Nodus Ort. Kosinüs  : {report.mean_rehabilitated_cosine:.5f}")
        if report.mean_sim_cosine is not None:
            print(f"  Bit-Accurate Sim    : {report.mean_sim_cosine:.5f}")
        print(f"  Binary çıktısı      : {report.nodus_bin_path}")
        print(f"  C99 Header çıktısı  : {report.c_header_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
