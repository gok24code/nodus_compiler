from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock
import numpy as np

from backend.bit_packer import (
    ALIGNMENT_BYTES,
    FORMAT_VERSION,
    FORMAT_VERSION_PER_ROW,
    FORMAT_VERSION_V3,
    HEADER_STRUCT,
    export_nodus_binary,
    pack_ternary_matrix,
    pack_ternary_row,
)
from backend.c99_codegen import generate_c_model_header
from backend.memory_planner import compute_arena_plan
from compiler import CompileConfig, compile_model, main as cli_main
from frontend.ir import LayerIR, ModelIR, TensorIR
from frontend.loader import (
    load_model_to_ir,
    load_onnx_to_ir,
    load_safetensors_file,
    save_safetensors_file,
)
from nodus_math.core.gptq_ternary import (
    apply_channel_smoothing,
    compute_smooth_scales,
    eval_rehabilitated_layer_np,
    evaluate_cosine_similarity,
    quantize_activation_int8,
    quantize_ternary_absmean,
    quantize_ternary_gptq,
    rehabilitate_and_quantize_layer,
)
from nodus_math.core.hadamard import (
    apply_hadamard_rotation,
    fwht_1d,
    generate_hadamard,
    largest_power_of_two_divisor,
)
from simulator.bit_accurate import (
    NodusSimulator,
    fwht_f32_hw,
    load_nodus_binary,
    matmul_158_reference,
    rmsnorm_f32_hw,
    rope_f32_hw,
    silu_mul_f32_hw,
    softmax_f32_hw,
    unpack_ternary_matrix,
    unpack_ternary_row,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Minimal ONNX Protobuf Builder (gerçek .onnx ikili test dosyası üretimi için)
# ---------------------------------------------------------------------------

def _pb_varint(val: int) -> bytes:
    out = bytearray()
    v = int(val)
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _pb_bytes(field_num: int, payload: bytes) -> bytes:
    return _pb_varint((field_num << 3) | 2) + _pb_varint(len(payload)) + payload


def _pb_int(field_num: int, val: int) -> bytes:
    return _pb_varint((field_num << 3) | 0) + _pb_varint(val)


def _make_onnx_tensor(name: str, arr: np.ndarray) -> bytes:
    arr_f32 = np.ascontiguousarray(arr, dtype="<f4")
    parts = bytearray()
    for d in arr_f32.shape:
        parts.extend(_pb_int(1, d))  # dims
    parts.extend(_pb_int(2, 1))  # data_type = FLOAT (1)
    parts.extend(_pb_bytes(8, name.encode("utf-8")))  # name
    parts.extend(_pb_bytes(9, arr_f32.tobytes()))  # raw_data
    return bytes(parts)


def _make_onnx_node(op_type: str, inputs: list[str], outputs: list[str], trans_b: int | None = None) -> bytes:
    parts = bytearray()
    for inp in inputs:
        parts.extend(_pb_bytes(1, inp.encode("utf-8")))
    for out in outputs:
        parts.extend(_pb_bytes(2, out.encode("utf-8")))
    parts.extend(_pb_bytes(4, op_type.encode("utf-8")))
    if trans_b is not None:
        attr = _pb_bytes(1, b"transB") + _pb_int(3, trans_b)
        parts.extend(_pb_bytes(5, attr))
    return bytes(parts)


def _write_minimal_onnx(path: Path, w0: np.ndarray, w1: np.ndarray) -> None:
    """
    2 katmanlı geçerli bir ONNX ModelProto yazar:
      Gemm(transB=1): w0 şekli (out0, in0)
      MatMul:         w1 şekli (in1, out1) -> loader tarafından (out1, in1) transpoze edilir
    """
    graph = bytearray()
    graph.extend(_pb_bytes(1, _make_onnx_node("Gemm", ["x", "fc0.weight"], ["h0"], trans_b=1)))
    graph.extend(_pb_bytes(1, _make_onnx_node("MatMul", ["h0", "fc1.weight"], ["y"])))
    graph.extend(_pb_bytes(5, _make_onnx_tensor("fc0.weight", w0)))
    graph.extend(_pb_bytes(5, _make_onnx_tensor("fc1.weight", w1)))
    model = _pb_int(1, 9) + _pb_bytes(7, bytes(graph))
    path.write_bytes(model)


class TestPhase1MathCore(unittest.TestCase):
    def test_hadamard_orthonormality_and_validation(self):
        H = generate_hadamard(64)
        self.assertEqual(H.shape, (64, 64))
        self.assertTrue(np.allclose(H @ H.T, np.eye(64), atol=1e-12))
        self.assertTrue(np.allclose(H, H.T, atol=1e-12))

        for bad_n in (0, -8, 3, 6, 48):
            with self.assertRaises(ValueError):
                generate_hadamard(bad_n)

    def test_fwht_matches_dense_and_supports_non_power_of_two(self):
        rng = np.random.default_rng(7)
        W64 = rng.standard_normal((32, 64))
        x64 = rng.standard_normal(64)
        H64 = generate_hadamard(64)

        self.assertTrue(np.allclose(fwht_1d(W64, 64), W64 @ H64, atol=1e-12))
        W_rot, x_rot = apply_hadamard_rotation(W64, x64)
        self.assertTrue(np.allclose(W_rot @ x_rot, W64 @ x64, atol=1e-11))

        # 2'nin kuvveti olmayan LLM boyutu: 96 = 3 * 32
        self.assertEqual(largest_power_of_two_divisor(96, max_block=128), 32)
        W96 = rng.standard_normal((40, 96))
        X96 = rng.standard_normal((20, 96))
        W96_r, X96_r = apply_hadamard_rotation(W96, X96, block_size=32)
        self.assertTrue(np.allclose(X96_r @ W96_r.T, X96 @ W96.T, atol=1e-11))

    def test_smoothquant_channel_equivalence(self):
        rng = np.random.default_rng(11)
        W = rng.standard_normal((32, 64)) * 0.05
        X = rng.standard_normal((128, 64))
        X[:, 5] *= 80.0
        scales = compute_smooth_scales(W, X, alpha=0.5)
        W_s, X_s = apply_channel_smoothing(W, X, scales)
        self.assertTrue(np.allclose(X_s @ W_s.T, X @ W.T, atol=1e-10))

    def test_rehabilitation_recovers_accuracy_under_extreme_outliers(self):
        rng = np.random.default_rng(42)
        W = rng.standard_normal((128, 128)) * 0.05
        X = rng.standard_normal((256, 128))
        # Eğitilmemiş LLM katmanlarındaki aykırı kanalları (outliers) simüle et
        X[:, 3] *= 75.0
        X[:, 19] *= 55.0
        W[:, 3] *= 18.0

        res = rehabilitate_and_quantize_layer(W, X_calib=X)
        # Düz RTN çökerken Nodus rehabilitasyonu > 0.95 kosinüs benzerliğini korur
        self.assertLess(res.baseline_metrics.cosine_similarity, 0.85)
        self.assertGreater(res.rehabilitated_metrics.cosine_similarity, 0.95)
        self.assertGreater(
            res.rehabilitated_metrics.snr_db,
            res.baseline_metrics.snr_db + 10.0,
        )
        self.assertEqual(set(np.unique(res.W_q)).issubset({-1, 0, 1}), True)

    def test_zero_matrix_edge_case(self):
        W_zero = np.zeros((16, 16), dtype=np.float32)
        W_q, gamma = quantize_ternary_absmean(W_zero)
        self.assertTrue(np.all(W_q == 0))
        self.assertGreater(gamma, 0.0)
        res = quantize_ternary_gptq(W_zero)
        self.assertTrue(np.all(res.W_q == 0))
        self.assertEqual(res.metrics.cosine_similarity, 1.0)

    def test_per_row_outperforms_per_tensor_on_heterogeneous_rows(self):
        rng = np.random.default_rng(77)
        W = rng.standard_normal((128, 128)) * 0.05
        # Çıkış kanalları arasında gerçek LLM'lerdeki gibi geniş norm farkları oluştur
        row_scales = np.geomspace(0.05, 5.0, 128)[:, None]
        W = W * row_scales
        X = rng.standard_normal((256, 128))

        res_tensor = rehabilitate_and_quantize_layer(W, X_calib=X, per_row=False)
        res_row = rehabilitate_and_quantize_layer(W, X_calib=X, per_row=True)

        self.assertIsInstance(res_tensor.gamma, float)
        self.assertIsInstance(res_row.gamma, np.ndarray)
        self.assertEqual(res_row.gamma.shape, (128,))

        # Per-tensor küçük normlu çıkış satırlarını tamamen sıfırlarken per-row hepsini korur
        zero_rows_tensor = int(np.sum(np.all(res_tensor.W_q == 0, axis=1)))
        zero_rows_row = int(np.sum(np.all(res_row.W_q == 0, axis=1)))
        self.assertGreater(zero_rows_tensor, 20)
        self.assertEqual(zero_rows_row, 0)

        self.assertGreater(
            res_row.rehabilitated_metrics.snr_db,
            res_tensor.rehabilitated_metrics.snr_db + 1.5,
        )
        self.assertGreater(
            res_row.rehabilitated_metrics.cosine_similarity,
            res_tensor.rehabilitated_metrics.cosine_similarity + 0.04,
        )


class TestPhase2FrontendLoaders(unittest.TestCase):
    def test_safetensors_loader_and_vocab_pruning(self):
        rng = np.random.default_rng(123)
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp) / "hf_tiny"
            model_dir.mkdir()
            config = {
                "model_type": "llama",
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "vocab_size": 500,
                "max_position_embeddings": 128,
            }
            (model_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
            tensors = {
                "model.embed_tokens.weight": rng.standard_normal((500, 32)).astype(np.float32),
                "model.layers.0.mlp.up_proj.weight": rng.standard_normal((64, 32)).astype(np.float32),
                "model.layers.0.mlp.down_proj.weight": rng.standard_normal((32, 64)).astype(np.float32),
                "lm_head.weight": rng.standard_normal((500, 32)).astype(np.float32),
            }
            save_safetensors_file(tensors, model_dir / "model.safetensors")

            ir = load_model_to_ir(model_dir, max_vocab=64)
            self.assertEqual(ir.arch, "llama")
            self.assertEqual(ir.original_vocab_size, 500)
            self.assertEqual(ir.vocab_size, 64)
            self.assertEqual(ir.embed_tokens.data.shape, (64, 32))
            self.assertEqual(ir.lm_head.data.shape, (64, 32))
            self.assertEqual(len(ir.layers), 2)
            self.assertEqual(ir.layers[0].in_features, 32)
            self.assertEqual(ir.layers[0].out_features, 64)

            # Özel keep_token_ids ile sözlük budama
            keep_ids = [0, 1, 2, 42, 99, 250]
            ir_sel = load_model_to_ir(model_dir, max_vocab=16, keep_token_ids=keep_ids)
            self.assertEqual(ir_sel.vocab_size, len(keep_ids))
            self.assertTrue(
                np.allclose(ir_sel.embed_tokens.data[3], tensors["model.embed_tokens.weight"][42])
            )

    def test_onnx_loader(self):
        rng = np.random.default_rng(99)
        w0 = rng.standard_normal((48, 32)).astype(np.float32)
        w1_in_out = rng.standard_normal((48, 16)).astype(np.float32)  # MatMul (in, out)
        with tempfile.TemporaryDirectory() as tmp:
            onnx_path = Path(tmp) / "tiny.onnx"
            _write_minimal_onnx(onnx_path, w0, w1_in_out)

            ir = load_onnx_to_ir(onnx_path, max_vocab=128)
            self.assertEqual(ir.n_layers, 2)
            self.assertEqual(ir.layers[0].weight.data.shape, (48, 32))
            self.assertTrue(np.allclose(ir.layers[0].weight.data, w0))
            # MatMul ağırlığı (out, in) = (16, 48) olacak şekilde transpoze edilmelidir
            self.assertEqual(ir.layers[1].weight.data.shape, (16, 48))
            self.assertTrue(np.allclose(ir.layers[1].weight.data, w1_in_out.T))

    def test_bf16_safetensors_fallback_when_safetensors_pkg_fails(self):
        # Geçerli bir BF16 safetensors dosyası oluştur
        arr_f32 = np.array([[1.0, -2.5, 0.25, 3.5], [-0.5, 0.0, 4.0, -1.25]], dtype="<f4")
        u32 = arr_f32.view("<u4")
        bf16_u16 = (u32 >> 16).astype("<u2")
        raw_payload = bf16_u16.tobytes()

        header_obj = {
            "w_bf16": {
                "dtype": "BF16",
                "shape": list(arr_f32.shape),
                "data_offsets": [0, len(raw_payload)],
            }
        }
        header_bytes = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")

        fake_st_pkg = types.ModuleType("safetensors")
        fake_st_np = types.ModuleType("safetensors.numpy")

        def _failing_load_file(_path: str):
            raise TypeError("data type 'bfloat16' not understood")

        fake_st_np.load_file = _failing_load_file  # type: ignore[attr-defined]
        fake_st_pkg.numpy = fake_st_np  # type: ignore[attr-defined]

        with tempfile.TemporaryDirectory() as tmp:
            st_path = Path(tmp) / "bf16_model.safetensors"
            with st_path.open("wb") as f:
                f.write(struct.pack("<Q", len(header_bytes)))
                f.write(header_bytes)
                f.write(raw_payload)

            with mock.patch.dict(
                sys.modules,
                {"safetensors": fake_st_pkg, "safetensors.numpy": fake_st_np},
            ):
                loaded = load_safetensors_file(st_path)

            self.assertIn("w_bf16", loaded)
            self.assertEqual(loaded["w_bf16"].dtype, np.float32)
            self.assertTrue(np.allclose(loaded["w_bf16"], arr_f32, atol=1e-6))


class TestPhase3PackerMemoryAndSimulator(unittest.TestCase):
    def test_bit_packing_roundtrip_arbitrary_lengths(self):
        rng = np.random.default_rng(5)
        for length in (1, 2, 3, 4, 5, 13, 37, 64):
            row = rng.choice([-1, 0, 1], size=length).astype(np.int8)
            packed = pack_ternary_row(row)
            self.assertEqual(packed.size, (length + 3) // 4)
            unpacked = unpack_ternary_row(packed, length)
            self.assertTrue(np.array_equal(row, unpacked))

        W_q = rng.choice([-1, 0, 1], size=(17, 13)).astype(np.int8)
        packed_mat = pack_ternary_matrix(W_q)
        self.assertEqual(packed_mat.shape, (17, 4))
        self.assertTrue(np.array_equal(unpack_ternary_matrix(packed_mat, 17, 13), W_q))

    def test_memory_planner_enforces_sram_budget(self):
        dummy_layer = LayerIR(
            layer_id=0,
            op_type="linear",
            weight=TensorIR("w0", np.zeros((32, 32), dtype=np.int8), scale=0.1, dtype="ternary_158"),
            in_features=32,
            out_features=32,
        )
        ir = ModelIR(
            arch="test",
            dim=64,
            hidden_dim=128,
            n_layers=1,
            n_heads=2,
            vocab_size=256,
            seq_len=64,
            layers=[dummy_layer],
        )
        # x(256) + xb(256) + hb(512) + xq(64) + logits(1024) = 2112 bayt
        plan = compute_arena_plan(ir, max_sram_bytes=4096)
        self.assertEqual(plan["total_bytes"], 2112)
        self.assertEqual(plan["logits"] % 4, 0)

        with self.assertRaises(MemoryError):
            compute_arena_plan(ir, max_sram_bytes=1024)

    def test_matmul_158_reference_matches_int32_exact(self):
        rng = np.random.default_rng(17)
        W_q = rng.choice([-1, 0, 1], size=(23, 19)).astype(np.int8)
        x_q = rng.integers(-127, 128, size=19, dtype=np.int8)
        gamma = 0.137
        scale_x = 0.042

        packed = pack_ternary_matrix(W_q)
        y_sim = matmul_158_reference(packed, x_q, gamma=gamma, scale_x=scale_x, in_features=19, out_features=23)
        y_ref = (W_q.astype(np.int32) @ x_q.astype(np.int32)).astype(np.float32) * np.float32(
            np.float32(gamma) * np.float32(scale_x)
        )
        self.assertTrue(np.allclose(y_sim, y_ref, atol=1e-6))

    def test_binary_export_alignment_and_codegen_arena_size(self):
        rng = np.random.default_rng(29)
        W_q0 = rng.choice([-1, 0, 1], size=(16, 32)).astype(np.int8)
        W_q1 = rng.choice([-1, 0, 1], size=(32, 16)).astype(np.int8)
        ir = ModelIR(
            arch="align_test",
            dim=32,
            hidden_dim=64,
            n_layers=2,
            n_heads=2,
            vocab_size=64,
            seq_len=32,
            layers=[
                LayerIR(0, "linear", TensorIR("l0", W_q0, scale=0.25, dtype="ternary_158"), 32, 16, hadamard_block_size=32),
                LayerIR(1, "linear", TensorIR("l1", W_q1, scale=0.125, dtype="ternary_158"), 16, 32, hadamard_block_size=16),
            ],
        )
        with tempfile.TemporaryDirectory() as tmp:
            bin_path = Path(tmp) / "m.nodus"
            hdr_path = Path(tmp) / "m.h"
            pack_info = export_nodus_binary(ir, bin_path)
            self.assertEqual(pack_info["weights_offset"] % ALIGNMENT_BYTES, 0)
            self.assertEqual(pack_info["header_bytes"], HEADER_STRUCT.size)

            loaded = load_nodus_binary(bin_path)
            self.assertEqual(loaded.dim, 32)
            self.assertEqual(loaded.n_layers, 2)
            self.assertEqual(loaded.quant_mode, 2)
            self.assertAlmostEqual(loaded.layers[0].gamma, 0.25, places=6)
            self.assertEqual(loaded.layers[0].hadamard_block_size, 32)

            plan = compute_arena_plan(ir, max_sram_bytes=8192)
            cg = generate_c_model_header(bin_path, plan, hdr_path)
            self.assertEqual(cg["arena_bytes"], plan["total_bytes"])
            self.assertNotEqual(cg["arena_bytes"], cg["flash_bytes"])
            hdr_text = hdr_path.read_text(encoding="utf-8")
            self.assertIn(f"#define NODUS_ARENA_SIZE    {plan['total_bytes']}u", hdr_text)
            self.assertIn(f"#define NODUS_FLASH_SIZE    {bin_path.stat().st_size}u", hdr_text)

    def test_v2_per_row_binary_export_and_simulator_roundtrip(self):
        rng = np.random.default_rng(101)
        W_q0 = rng.choice([-1, 0, 1], size=(16, 32)).astype(np.int8)
        W_q1 = rng.choice([-1, 0, 1], size=(32, 16)).astype(np.int8)
        g0 = np.linspace(0.05, 0.5, 16, dtype=np.float32)
        g1 = np.linspace(0.1, 0.8, 32, dtype=np.float32)
        ir = ModelIR(
            arch="v2_test",
            dim=32,
            hidden_dim=64,
            n_layers=2,
            n_heads=2,
            vocab_size=64,
            seq_len=32,
            layers=[
                LayerIR(0, "linear", TensorIR("l0", W_q0, scale=g0, dtype="ternary_158"), 32, 16, hadamard_block_size=32),
                LayerIR(1, "linear", TensorIR("l1", W_q1, scale=g1, dtype="ternary_158"), 16, 32, hadamard_block_size=16),
            ],
        )
        with tempfile.TemporaryDirectory() as tmp:
            bin_path = Path(tmp) / "m_v2.nodus"
            pack_info = export_nodus_binary(ir, bin_path)
            self.assertEqual(pack_info["format_version"], FORMAT_VERSION_PER_ROW)
            self.assertEqual(pack_info["scale_mode"], "per_row")
            self.assertEqual(pack_info["weights_offset"] % ALIGNMENT_BYTES, 0)

            loaded = load_nodus_binary(bin_path)
            self.assertEqual(loaded.version, FORMAT_VERSION_PER_ROW)
            self.assertTrue(np.allclose(loaded.layers[0].gamma, g0, atol=1e-7))
            self.assertTrue(np.allclose(loaded.layers[1].gamma, g1, atol=1e-7))

            x_q = rng.integers(-127, 128, size=32, dtype=np.int8)
            scale_x = 0.03
            y_sim = matmul_158_reference(
                loaded.layers[0].packed_weights,
                x_q,
                gamma=loaded.layers[0].gamma,
                scale_x=scale_x,
                in_features=32,
                out_features=16,
            )
            y_ref = (W_q0.astype(np.int32) @ x_q.astype(np.int32)).astype(np.float32) * (
                g0 * np.float32(scale_x)
            )
            self.assertTrue(np.allclose(y_sim, y_ref, atol=1e-6))


class TestPhase4And5EndToEndPythonAndC99(unittest.TestCase):
    def test_end_to_end_compile_and_bit_exact_c99_execution(self):
        rng = np.random.default_rng(2026)
        dim = 64
        hidden = 128

        # Outlier içeren 2 katmanlı FP32 ağ oluştur
        W0 = rng.standard_normal((hidden, dim)).astype(np.float32) * 0.05
        W1 = rng.standard_normal((dim, hidden)).astype(np.float32) * 0.05
        W0[:, 4] *= 14.0
        W1[:, 11] *= 12.0

        X_calib = rng.standard_normal((256, dim)).astype(np.float32)
        X_calib[:, 4] *= 50.0

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            model_dir = tmp_path / "model_in"
            out_dir = tmp_path / "compiled"
            model_dir.mkdir()

            cfg_json = {
                "arch": "nodus_tiny_mlp",
                "dim": dim,
                "hidden_dim": hidden,
                "n_layers": 2,
                "n_heads": 4,
                "vocab_size": 1024,
                "max_position_embeddings": 128,
            }
            (model_dir / "config.json").write_text(json.dumps(cfg_json), encoding="utf-8")
            save_safetensors_file(
                {
                    "embed_tokens": rng.standard_normal((1024, dim)).astype(np.float32),
                    "lm_head": rng.standard_normal((1024, dim)).astype(np.float32),
                    "layers.0.weight": W0,
                    "layers.1.weight": W1,
                },
                model_dir / "model.safetensors",
            )

            report = compile_model(
                model_dir,
                out_dir,
                config=CompileConfig(
                    max_vocab=128,
                    max_sram_bytes=65536,
                    verify_bit_accurate=True,
                ),
                calibration_inputs=X_calib,
            )

            self.assertEqual(report.original_vocab_size, 1024)
            self.assertEqual(report.pruned_vocab_size, 128)
            self.assertGreater(report.mean_rehabilitated_cosine, 0.95)
            self.assertGreater(report.mean_sim_cosine, 0.95)
            self.assertGreater(report.compression_ratio, 10.0)

            # Test vektörü üzerinde Python Bit-Accurate Simülatörü çalıştır
            x_test = X_calib[0].astype(np.float32)
            sim = NodusSimulator.from_file(report.nodus_bin_path)
            y0_py = sim.forward_layer(0, x_test)
            y1_py = sim.forward_layer(1, y0_py)

            # FP32 referansına göre uçtan uca kalite kontrolü
            y0_fp32 = x_test @ W0.T
            y1_fp32 = y0_fp32 @ W1.T
            self.assertGreater(evaluate_cosine_similarity(y0_fp32, y0_py), 0.95)
            self.assertGreater(evaluate_cosine_similarity(y1_fp32, y1_py), 0.95)

            # Üretilen nodus_model.h + runtime_c/nodus_runtime.c'yi GERÇEK C99 derleyicisiyle derle ve çalıştır!
            x_c_init = ", ".join(f"{float(v):.9g}f" for v in x_test)
            driver_c = tmp_path / "driver.c"
            driver_c.write_text(
                f"""
#include <stdio.h>
#include <stdint.h>
#include "nodus_runtime.h"
#include "nodus_model.h"

static uint8_t static_arena_buf[NODUS_ARENA_SIZE];

int main(void) {{
    NodusModel model;
    NodusArena arena;
    float scratch_f32[{hidden}];
    int8_t scratch_i8[{hidden}];
    const float x_in[{dim}] = {{ {x_c_init} }};
    int i;

    if (nodus_init(&model, nodus_weights_flash) != NODUS_OK) {{
        return 10;
    }}
    if (nodus_arena_init(&arena, static_arena_buf, sizeof(static_arena_buf), model.header) != NODUS_OK) {{
        return 11;
    }}
    if (nodus_layer_forward(&model, 0u, arena.hb, x_in, scratch_f32, scratch_i8) != NODUS_OK) {{
        return 12;
    }}
    if (nodus_layer_forward(&model, 1u, arena.x, arena.hb, scratch_f32, scratch_i8) != NODUS_OK) {{
        return 13;
    }}
    for (i = 0; i < {dim}; ++i) {{
        printf("%.9g\\n", arena.x[i]);
    }}
    return 0;
}}
""",
                encoding="utf-8",
            )

            cc_bin = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
            self.assertIsNotNone(cc_bin, msg="C99 derleyicisi (cc/gcc/clang) bulunamadı.")
            exe_path = tmp_path / ("nodus_c99_test.exe" if sys.platform == "win32" else "nodus_c99_test")
            compile_cmd = [
                cc_bin,
                "-std=c99",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-pedantic",
                f"-I{REPO_ROOT / 'runtime_c'}",
                f"-I{out_dir}",
                str(REPO_ROOT / "runtime_c" / "nodus_runtime.c"),
                str(driver_c),
                "-o",
                str(exe_path),
            ]
            res_cc = subprocess.run(compile_cmd, capture_output=True, text=True)
            self.assertEqual(res_cc.returncode, 0, msg=f"C99 derleme hatası:\n{res_cc.stderr}")

            res_run = subprocess.run([str(exe_path)], capture_output=True, text=True)
            self.assertEqual(res_run.returncode, 0, msg=f"C99 çalıştırma hatası: {res_run.returncode}")

            y1_c = np.array([float(line) for line in res_run.stdout.strip().splitlines()], dtype=np.float32)
            self.assertEqual(y1_c.shape, y1_py.shape)
            # Python Bit-Accurate Simülatörü ile saf C99 motoru birebir eşleşmeli!
            self.assertTrue(
                np.allclose(y1_c, y1_py, atol=1e-5, rtol=1e-5),
                msg=f"Maksimum fark: {float(np.max(np.abs(y1_c - y1_py)))}",
            )

            # Geriye dönük uyumluluk: v1 (per-tensor) da C99 runtime ile bit-exact çalışmalı
            out_dir_v1 = tmp_path / "compiled_v1"
            report_v1 = compile_model(
                model_dir,
                out_dir_v1,
                config=CompileConfig(
                    max_vocab=128,
                    max_sram_bytes=65536,
                    per_row_scales=False,
                    verify_bit_accurate=True,
                ),
                calibration_inputs=X_calib,
            )
            loaded_v1 = load_nodus_binary(report_v1.nodus_bin_path)
            self.assertEqual(loaded_v1.version, FORMAT_VERSION)
            sim_v1 = NodusSimulator(loaded_v1)
            y1_py_v1 = sim_v1.forward_layer(1, sim_v1.forward_layer(0, x_test))

            exe_path_v1 = tmp_path / ("nodus_c99_v1.exe" if sys.platform == "win32" else "nodus_c99_v1")
            res_cc_v1 = subprocess.run(
                [
                    cc_bin,
                    "-std=c99",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-pedantic",
                    f"-I{REPO_ROOT / 'runtime_c'}",
                    f"-I{out_dir_v1}",
                    str(REPO_ROOT / "runtime_c" / "nodus_runtime.c"),
                    str(driver_c),
                    "-o",
                    str(exe_path_v1),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_cc_v1.returncode, 0, msg=f"C99 v1 derleme hatası:\n{res_cc_v1.stderr}")
            res_run_v1 = subprocess.run([str(exe_path_v1)], capture_output=True, text=True)
            self.assertEqual(res_run_v1.returncode, 0)
            y1_c_v1 = np.array([float(line) for line in res_run_v1.stdout.strip().splitlines()], dtype=np.float32)
            self.assertTrue(
                np.allclose(y1_c_v1, y1_py_v1, atol=1e-5, rtol=1e-5),
                msg=f"v1 maksimum fark: {float(np.max(np.abs(y1_c_v1 - y1_py_v1)))}",
            )

    def test_cli_entrypoint(self):
        rng = np.random.default_rng(321)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            onnx_path = tmp_path / "cli.onnx"
            _write_minimal_onnx(
                onnx_path,
                rng.standard_normal((32, 32)).astype(np.float32) * 0.1,
                rng.standard_normal((32, 16)).astype(np.float32) * 0.1,
            )
            out_dir = tmp_path / "cli_out"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(
                    [
                        "--model",
                        str(onnx_path),
                        "--out-dir",
                        str(out_dir),
                        "--sram",
                        "32768",
                        "--json",
                    ]
                )
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["model_arch"], "onnx_model")
            self.assertEqual(payload["n_layers"], 2)
            self.assertTrue((out_dir / "nodus_model.nodus").is_file())
            self.assertTrue((out_dir / "nodus_model.h").is_file())

    def test_v3_group_wise_and_salient_residual_improves_heterogeneous_blocks(self):
        rng = np.random.default_rng(77)
        # Sütun blokları arasında 20x ölçek farkı (per-row başarısızlığını teşhis et)
        W = rng.standard_normal((32, 128)) * 0.25
        W[:, :64] *= 15.0
        X = rng.standard_normal((128, 128))

        rehab_row = rehabilitate_and_quantize_layer(W, X_calib=X, per_row=True, group_size=None)
        rehab_grp = rehabilitate_and_quantize_layer(W, X_calib=X, per_row=True, group_size=32)
        rehab_sal = rehabilitate_and_quantize_layer(W, X_calib=X, per_row=True, group_size=32, salient_ratio=0.125)

        self.assertEqual(rehab_grp.group_size, 32)
        self.assertEqual(np.asarray(rehab_grp.gamma).shape, (32, 4))
        self.assertGreater(
            rehab_grp.rehabilitated_metrics.cosine_similarity,
            rehab_row.rehabilitated_metrics.cosine_similarity,
        )
        self.assertGreater(
            rehab_sal.rehabilitated_metrics.snr_db,
            rehab_grp.rehabilitated_metrics.snr_db,
        )

        # eval_rehabilitated_layer_np ile çıktı doğrulaması
        y_ref = X @ W.T
        y_sal = eval_rehabilitated_layer_np(rehab_sal, X)
        sal_cos = evaluate_cosine_similarity(y_ref, y_sal)
        self.assertAlmostEqual(sal_cos, rehab_sal.rehabilitated_metrics.cosine_similarity, places=6)
        self.assertGreater(sal_cos, rehab_grp.rehabilitated_metrics.cosine_similarity)

    def test_v3_grouped_and_bias_c99_bit_exact(self):
        rng = np.random.default_rng(999)
        dim = 64
        hidden = 128
        W0 = rng.standard_normal((hidden, dim)).astype(np.float32) * 0.1
        b0 = rng.standard_normal(hidden).astype(np.float32) * 0.5
        W1 = rng.standard_normal((dim, hidden)).astype(np.float32) * 0.1
        b1 = rng.standard_normal(dim).astype(np.float32) * 0.25
        X_calib = rng.standard_normal((64, dim)).astype(np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            model_dir = tmp_path / "model_v3"
            out_dir = tmp_path / "compiled_v3"
            model_dir.mkdir(parents=True, exist_ok=True)
            (model_dir / "config.json").write_text(
                json.dumps(
                    {
                        "arch": "nodus_v3_mlp",
                        "dim": dim,
                        "hidden_dim": hidden,
                        "n_layers": 2,
                        "n_heads": 4,
                        "vocab_size": 128,
                        "max_position_embeddings": 64,
                    }
                ),
                encoding="utf-8",
            )
            save_safetensors_file(
                {
                    "layers.0.weight": W0,
                    "layers.0.bias": b0,
                    "layers.1.weight": W1,
                    "layers.1.bias": b1,
                },
                model_dir / "model.safetensors",
            )

            report = compile_model(
                model_dir,
                out_dir,
                config=CompileConfig(
                    max_vocab=128,
                    max_sram_bytes=131072,
                    group_size=32,
                    verify_bit_accurate=True,
                ),
                calibration_inputs=X_calib,
            )
            loaded = load_nodus_binary(report.nodus_bin_path)
            self.assertEqual(loaded.version, FORMAT_VERSION_V3)
            self.assertEqual(loaded.group_size, 32)
            self.assertIsNotNone(loaded.layers[0].bias)
            self.assertIsNotNone(loaded.layers[1].bias)
            self.assertGreater(report.mean_sim_cosine, 0.94)

            x_test = X_calib[0].astype(np.float32)
            sim = NodusSimulator(loaded)
            y1_py = sim.forward_layer(1, sim.forward_layer(0, x_test))

            x_c_init = ", ".join(f"{float(v):.9g}f" for v in x_test)
            driver_c = tmp_path / "driver_v3.c"
            driver_c.write_text(
                f"""
#include <stdio.h>
#include <stdint.h>
#include "nodus_runtime.h"
#include "nodus_model.h"

static uint8_t static_arena_buf[NODUS_ARENA_SIZE];

int main(void) {{
    NodusModel model;
    NodusArena arena;
    float scratch_f32[{hidden}];
    int8_t scratch_i8[{hidden}];
    const float x_in[{dim}] = {{ {x_c_init} }};
    int i;

    if (nodus_init(&model, nodus_weights_flash) != NODUS_OK) return 10;
    if (nodus_arena_init(&arena, static_arena_buf, sizeof(static_arena_buf), model.header) != NODUS_OK) return 11;
    if (nodus_layer_forward(&model, 0u, arena.hb, x_in, scratch_f32, scratch_i8) != NODUS_OK) return 12;
    if (nodus_layer_forward(&model, 1u, arena.x, arena.hb, scratch_f32, scratch_i8) != NODUS_OK) return 13;
    for (i = 0; i < {dim}; ++i) {{
        printf("%.9g\\n", arena.x[i]);
    }}
    return 0;
}}
""",
                encoding="utf-8",
            )
            cc_bin = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
            self.assertIsNotNone(cc_bin)
            exe_path = tmp_path / "nodus_c99_v3"
            res_cc = subprocess.run(
                [
                    cc_bin,
                    "-std=c99",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-pedantic",
                    f"-I{REPO_ROOT / 'runtime_c'}",
                    f"-I{out_dir}",
                    str(REPO_ROOT / "runtime_c" / "nodus_runtime.c"),
                    str(driver_c),
                    "-o",
                    str(exe_path),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_cc.returncode, 0, msg=res_cc.stderr)
            res_run = subprocess.run([str(exe_path)], capture_output=True, text=True)
            self.assertEqual(res_run.returncode, 0)
            y1_c = np.array([float(line) for line in res_run.stdout.strip().splitlines()], dtype=np.float32)
            self.assertTrue(
                np.allclose(y1_c, y1_py, atol=1e-5, rtol=1e-5),
                msg=f"v3 C99/Python max diff: {float(np.max(np.abs(y1_c - y1_py)))}",
            )

    def test_c99_transformer_primitives_freestanding_parity(self):
        rng = np.random.default_rng(2026)
        x = rng.standard_normal(16).astype(np.float32)
        rms_w = (rng.standard_normal(16) * 0.3 + 1.0).astype(np.float32)
        gate = rng.standard_normal(16).astype(np.float32)
        up = rng.standard_normal(16).astype(np.float32)

        # GQA: 4 query heads, 2 kv heads, head_dim = 4, 2 timesteps (pos=0, pos=3)
        k0 = rng.standard_normal((2, 4)).astype(np.float32)
        v0 = rng.standard_normal((2, 4)).astype(np.float32)
        q1 = rng.standard_normal((4, 4)).astype(np.float32)
        k1 = rng.standard_normal((2, 4)).astype(np.float32)
        v1 = rng.standard_normal((2, 4)).astype(np.float32)

        # NumPy referans hesapları
        y_rms_ref = rmsnorm_f32_hw(x, rms_w, 1e-6)
        y_silu_ref = silu_mul_f32_hw(gate, up)
        q1_rope_ref = rope_f32_hw(q1, 4, 4, pos=3, theta_base=1000000.0)
        k0_rope_ref = rope_f32_hw(k0, 2, 4, pos=0, theta_base=1000000.0)
        k1_rope_ref = rope_f32_hw(k1, 2, 4, pos=3, theta_base=1000000.0)
        # pos=1 step attention over cached [k0_rope, k1_rope] at slot 0 and 1
        att_ref = np.zeros((4, 4), dtype=np.float32)
        scale = np.float32(1.0 / np.sqrt(4.0))
        for h in range(4):
            kv_h = h // 2
            s0 = np.float32(np.sum(q1_rope_ref[h] * k0_rope_ref[kv_h])) * scale
            s1 = np.float32(np.sum(q1_rope_ref[h] * k1_rope_ref[kv_h])) * scale
            probs = softmax_f32_hw(np.array([s0, s1], dtype=np.float32))
            att_ref[h] = probs[0] * v0[kv_h] + probs[1] * v1[kv_h]

        def c_arr(name: str, arr: np.ndarray) -> str:
            vals = ", ".join(f"{float(v):.9g}f" for v in arr.reshape(-1))
            return f"const float {name}[{arr.size}] = {{ {vals} }};"

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            drv = tmp_path / "test_tfm_c99.c"
            drv.write_text(
                f"""
#include <stdio.h>
#include "nodus_runtime.h"

int main(void) {{
    {c_arr("x_in", x)}
    {c_arr("rms_w", rms_w)}
    {c_arr("gate_v", gate)}
    {c_arr("up_v", up)}
    {c_arr("q1_in", q1)}
    {c_arr("k0_in", k0)}
    {c_arr("v0_in", v0)}
    {c_arr("k1_in", k1)}
    {c_arr("v1_in", v1)}

    float y_rms[16];
    float y_silu[16];
    float q_buf[16] = {{0.0f}};
    float k_buf[8];
    float k_cache[4 * 2 * 4];
    float v_cache[4 * 2 * 4];
    float att_out[16];
    float scores[8];
    int i;

    nodus_rmsnorm_f32(y_rms, x_in, rms_w, 16, 1e-6f);
    nodus_silu_mul_f32(y_silu, gate_v, up_v, 16);

    for (i = 0; i < 8; ++i) k_buf[i] = k0_in[i];
    nodus_rope_f32(k_buf, 2, 4, 0, 1000000.0f);
    nodus_rope_f32(q_buf, 4, 4, 0, 1000000.0f);
    if (nodus_attention_gqa_f32(att_out, q_buf, k_cache, v_cache, 4, 2, 4, 0, 4, k_buf, v0_in, scores) != NODUS_OK) return 1;

    for (i = 0; i < 16; ++i) q_buf[i] = q1_in[i];
    for (i = 0; i < 8; ++i) k_buf[i] = k1_in[i];
    nodus_rope_f32(q_buf, 4, 4, 3, 1000000.0f);
    nodus_rope_f32(k_buf, 2, 4, 3, 1000000.0f);
    if (nodus_attention_gqa_f32(att_out, q_buf, k_cache, v_cache, 4, 2, 4, 1, 4, k_buf, v1_in, scores) != NODUS_OK) return 2;

    for (i = 0; i < 16; ++i) printf("%.9g\\n", y_rms[i]);
    for (i = 0; i < 16; ++i) printf("%.9g\\n", y_silu[i]);
    for (i = 0; i < 16; ++i) printf("%.9g\\n", att_out[i]);
    return 0;
}}
""",
                encoding="utf-8",
            )
            cc_bin = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
            exe_path = tmp_path / "test_tfm_c99"
            res_cc = subprocess.run(
                [
                    cc_bin,
                    "-std=c99",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-pedantic",
                    f"-I{REPO_ROOT / 'runtime_c'}",
                    str(REPO_ROOT / "runtime_c" / "nodus_runtime.c"),
                    str(drv),
                    "-o",
                    str(exe_path),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_cc.returncode, 0, msg=res_cc.stderr)
            res_run = subprocess.run([str(exe_path)], capture_output=True, text=True)
            self.assertEqual(res_run.returncode, 0)
            vals = np.array([float(line) for line in res_run.stdout.strip().splitlines()], dtype=np.float32)
            self.assertEqual(vals.size, 48)
            self.assertTrue(np.allclose(vals[:16], y_rms_ref, atol=1e-5))
            self.assertTrue(np.allclose(vals[16:32], y_silu_ref, atol=1e-4))
            self.assertTrue(np.allclose(vals[32:48], att_ref.reshape(-1), atol=1e-4))


if __name__ == "__main__":
    unittest.main(verbosity=2)
