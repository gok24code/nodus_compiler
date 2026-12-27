#!/usr/bin/env python3
"""
Nodus Compiler — Hepsi-Bir-Arada Test, C99 Doğrulama, Benchmark ve PDF/Markdown Rapor Orkestratörü.

Tek komutta şu 5 adımı art arda yürütür:
  1. Serbest (freestanding) C99 motoru derleme kontrolü (-Wall -Wextra -Werror -pedantic -ffreestanding)
  2. Tüm birim + C99 bit-exact parite testleri (tests/test_*.py)
  3. tests/data/tinyml_hdr_model üzerinde uçtan uca .nodus v3 + .h derleme kontrolü
  4. TinyML C99 + LLM karşılaştırmalı benchmark çalıştırması (tests/data/benchmark_config.json)
  5. 300 DPI PNG grafikler (figures/), A4 PDF (NODUS_BENCHMARK_REPORT.pdf) ve Markdown özet üretimi
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np


TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
DATA_DIR = TESTS_DIR / "data"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def step_1_verify_c99_freestanding() -> None:
    print("\n[1/5] Freestanding C99 motoru derleme kontrolü...", flush=True)
    cc_bin = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not cc_bin:
        raise RuntimeError("C99 derleyicisi (cc/gcc/clang) bulunamadı.")
    with tempfile.TemporaryDirectory() as tmp:
        obj_out = Path(tmp) / "nodus_runtime.o"
        cmd = [
            cc_bin,
            "-std=c99",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pedantic",
            "-ffreestanding",
            f"-I{REPO_ROOT / 'runtime_c'}",
            "-c",
            str(REPO_ROOT / "runtime_c" / "nodus_runtime.c"),
            "-o",
            str(obj_out),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"C99 freestanding derleme hatası:\n{res.stderr}")
    print("  -> OK (0 uyarı, -Werror -ffreestanding geçti)", flush=True)


def step_2_run_unit_tests() -> None:
    print("\n[2/5] Tüm birim testleri ve donanım paritesi koşturuluyor...", flush=True)
    loader = unittest.TestLoader()
    suite = loader.discover(start_dir=str(TESTS_DIR), pattern="test_*.py")
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if not result.wasSuccessful():
        raise RuntimeError(
            f"Birim testleri başarısız oldu: {len(result.failures)} failure, {len(result.errors)} error"
        )
    print(f"  -> OK ({result.testsRun} test geçti)", flush=True)


def step_3_verify_local_fixture_compile() -> None:
    from compiler import CompileConfig, compile_model

    print("\n[3/5] tests/data/tinyml_hdr_model üzerinde v3 CLI derleme testi...", flush=True)
    fixture_dir = DATA_DIR / "tinyml_hdr_model"
    calib_npz = DATA_DIR / "tinyml_hdr_model" / "calib_acts.npz"
    if not fixture_dir.is_dir():
        raise FileNotFoundError(f"Eksik test verisi: {fixture_dir}")

    calib_data = dict(np.load(calib_npz))
    with tempfile.TemporaryDirectory() as tmp:
        report = compile_model(
            fixture_dir,
            Path(tmp) / "compiled_hdr",
            config=CompileConfig(
                max_vocab=64,
                max_sram_bytes=65536,
                group_size=32,
                per_row_scales=True,
                verify_bit_accurate=True,
                symbol_prefix="hdr_check",
            ),
            calibration_inputs=calib_data,
        )
        assert report.mean_sim_cosine is not None and report.mean_sim_cosine > 0.98, (
            f"Beklenmedik düşük simülasyon kosinüsü: {report.mean_sim_cosine}"
        )
        print(
            f"  -> OK ({report.n_layers} katman, {report.compression_ratio:.2f}x sıkıştırma, "
            f"Bit-Accurate Sim Cos={report.mean_sim_cosine:.5f})",
            flush=True,
        )


def step_4_run_benchmarks(
    out_json: Path,
    cfg_data: dict,
    quick: bool,
    models_override: list[str] | None,
) -> Path:
    from nodus_eval.run_benchmarks import main as bench_main

    print("\n[4/5] Karşılaştırmalı benchmark çalıştırılıyor...", flush=True)
    argv = ["--out", str(out_json)]
    if quick:
        argv.append("--skip-llm")
    else:
        models = models_override if models_override is not None else cfg_data.get("models", [])
        argv.extend(["--models", *models])
        argv.extend(["--calib-seqs", str(cfg_data.get("calib_seqs", 16))])
        argv.extend(["--calib-len", str(cfg_data.get("calib_len", 128))])
        argv.extend(["--eval-seqs", str(cfg_data.get("eval_seqs", 12))])
        argv.extend(["--eval-len", str(cfg_data.get("eval_len", 128))])
        argv.extend(["--group-size", str(cfg_data.get("group_size", 64))])

    rc = bench_main(argv)
    if rc != 0:
        raise RuntimeError(f"Benchmark başarısız döndü: exit={rc}")
    return out_json


def step_5_generate_documents(json_path: Path, out_dir: Path) -> None:
    from nodus_eval.charts import generate_benchmark_charts
    from nodus_eval.report_pdf import build_pdf_report, write_markdown_report

    print("\n[5/5] 300 DPI grafikler, A4 PDF ve Markdown belgesi üretiliyor...", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    figs_dir = out_dir / "figures"
    pdf_path = out_dir / "NODUS_BENCHMARK_REPORT.pdf"
    md_path = out_dir / "NODUS_BENCHMARK_REPORT.md"

    data = json.loads(json_path.read_text(encoding="utf-8"))
    fig_paths = generate_benchmark_charts(data, figs_dir)
    build_pdf_report(data, fig_paths, pdf_path)
    write_markdown_report(data, fig_paths, md_path)

    print(f"  -> Grafikler : {figs_dir} ({len(fig_paths)} PNG)", flush=True)
    print(f"  -> PDF Rapor : {pdf_path} ({pdf_path.stat().st_size} B)", flush=True)
    print(f"  -> MD Özet   : {md_path}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Nodus Compiler Tek-Komut Test, Benchmark ve PDF Belge Oluşturucu"
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Sadece hızlı C99 + birim test + TinyML benchmark koş (HF LLM indirmesini atlar, ~5 sn)",
    )
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="tests/data/benchmark_config.json model listesini geçersiz kıl",
    )
    parser.add_argument(
        "--out-dir",
        default=str(REPO_ROOT),
        help="benchmark_results.json, figures/, NODUS_BENCHMARK_REPORT.pdf ve .md çıktı dizini",
    )
    parser.add_argument(
        "--skip-unittest",
        action="store_true",
        help="Birim test adımını atla (sadece benchmark + rapor üret)",
    )
    args = parser.parse_args(argv)

    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "nodus_mpl_cache"))

    cfg_path = DATA_DIR / "benchmark_config.json"
    cfg_data = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "benchmark_results.json"

    step_1_verify_c99_freestanding()
    if not args.skip_unittest:
        step_2_run_unit_tests()
    step_3_verify_local_fixture_compile()
    step_4_run_benchmarks(out_json, cfg_data, quick=args.quick, models_override=args.models)
    step_5_generate_documents(out_json, out_dir)

    print("\nTAMAMLANDI: Tüm testler ve benchmark raporu aynı anda oluşturuldu.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
