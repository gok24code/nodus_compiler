from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from backend.memory_planner import compute_paged_sram_plan
from compiler import CompileConfig, compile_model
from frontend.loader import load_model_to_ir, save_safetensors_file
from nodus_math.core.gptq_ternary import evaluate_cosine_similarity
from nodus_math.core.transformer_calib import forward_transformer_fp32
from simulator.bit_accurate import NodusPagedTransformerSimulator


REPO_ROOT = Path(__file__).resolve().parent.parent


def _create_mini_qwen_safetensors(
    out_dir: Path,
    dim: int = 64,
    hidden_dim: int = 128,
    n_blocks: int = 2,
    n_heads: int = 4,
    n_kv_heads: int = 2,
    vocab_size: int = 256,
    tie_word_embeddings: bool = False,
    seed: int = 123,
) -> Path:
    rng = np.random.default_rng(seed)
    head_dim = dim // n_heads
    kv_dim = n_kv_heads * head_dim

    tensors: dict[str, np.ndarray] = {}
    tensors["model.embed_tokens.weight"] = (rng.standard_normal((vocab_size, dim)) * 0.25).astype(np.float32)
    if not tie_word_embeddings:
        tensors["lm_head.weight"] = (rng.standard_normal((vocab_size, dim)) * 0.25).astype(np.float32)
    tensors["model.norm.weight"] = (1.0 + rng.standard_normal(dim) * 0.05).astype(np.float32)

    for b in range(n_blocks):
        p = f"model.layers.{b}"
        tensors[f"{p}.input_layernorm.weight"] = (1.0 + rng.standard_normal(dim) * 0.05).astype(np.float32)
        tensors[f"{p}.post_attention_layernorm.weight"] = (1.0 + rng.standard_normal(dim) * 0.05).astype(np.float32)

        tensors[f"{p}.self_attn.q_proj.weight"] = (rng.standard_normal((dim, dim)) * 0.08).astype(np.float32)
        tensors[f"{p}.self_attn.q_proj.bias"] = (rng.standard_normal(dim) * 0.02).astype(np.float32)
        tensors[f"{p}.self_attn.k_proj.weight"] = (rng.standard_normal((kv_dim, dim)) * 0.08).astype(np.float32)
        tensors[f"{p}.self_attn.k_proj.bias"] = (rng.standard_normal(kv_dim) * 0.02).astype(np.float32)
        tensors[f"{p}.self_attn.v_proj.weight"] = (rng.standard_normal((kv_dim, dim)) * 0.08).astype(np.float32)
        tensors[f"{p}.self_attn.v_proj.bias"] = (rng.standard_normal(kv_dim) * 0.02).astype(np.float32)
        tensors[f"{p}.self_attn.o_proj.weight"] = (rng.standard_normal((dim, dim)) * 0.05).astype(np.float32)

        # SwiGLU gate/up/down; bazı nöronları belirgin yap ki sparse FFN testinde doğal seyrelme olsun
        gate_w = (rng.standard_normal((hidden_dim, dim)) * 0.08).astype(np.float32)
        gate_w[: hidden_dim // 4] *= 2.0
        tensors[f"{p}.mlp.gate_proj.weight"] = gate_w
        tensors[f"{p}.mlp.up_proj.weight"] = (rng.standard_normal((hidden_dim, dim)) * 0.08).astype(np.float32)
        tensors[f"{p}.mlp.down_proj.weight"] = (rng.standard_normal((dim, hidden_dim)) * 0.05).astype(np.float32)

    out_dir.mkdir(parents=True, exist_ok=True)
    save_safetensors_file(tensors, out_dir / "model.safetensors")
    cfg = {
        "model_type": "qwen2",
        "hidden_size": dim,
        "intermediate_size": hidden_dim,
        "num_hidden_layers": n_blocks,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv_heads,
        "vocab_size": vocab_size,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": tie_word_embeddings,
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return out_dir


class TestV5PagedMCURuntime(unittest.TestCase):
    def test_v5_end_to_end_compile_c99_parity_and_sparse_io_reduction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            model_dir = _create_mini_qwen_safetensors(
                tmp_path / "mini_qwen",
                dim=64,
                hidden_dim=128,
                n_blocks=2,
                n_heads=4,
                n_kv_heads=2,
                vocab_size=256,
                tie_word_embeddings=False,
            )

            # FP32 referans çıkışını hesapla
            ir_fp32 = load_model_to_ir(model_dir, max_vocab=0)
            self.assertTrue(ir_fp32.is_transformer)
            self.assertEqual(len(ir_fp32.blocks), 2)
            self.assertEqual(ir_fp32.n_kv_heads, 2)
            seq_tokens = [5, 19, 42, 7]
            fp32_logits = forward_transformer_fp32(ir_fp32, seq_tokens)

            # Gerçek token dizileriyle kalibre ederek v5'e derle
            calib_tokens = np.arange(64, dtype=np.int64).reshape(4, 16)
            cfg = CompileConfig(
                max_vocab=0,
                max_sram_bytes=131072,  # 128 KB (ESP32 SRAM'inin yarısından az)
                max_seq_len=32,
                weight_slab_bytes=4096,
                group_size=32,
                sparse_ffn_layout=True,
                verify_bit_accurate=True,
            )
            report = compile_model(
                model_dir,
                tmp_path / "out",
                config=cfg,
                calibration_tokens=calib_tokens,
            )
            self.assertEqual(report.arena_plan["mode"], "paged_streaming_v5")
            self.assertTrue(report.arena_plan["fits_esp32_320kb"])
            self.assertGreater(report.mean_rehabilitated_cosine, 0.90)

            # Python v5 paged simülatörü (yoğun ve seyrek)
            sim_dense = NodusPagedTransformerSimulator.from_file(report.nodus_bin_path, max_seq_len=32)
            py_dense_logits = []
            py_dense_argmax = []
            for pos, tok in enumerate(seq_tokens):
                lg, am, _ = sim_dense.forward_token(tok, pos, ffn_active_ratio=1.0)
                py_dense_logits.append(lg)
                py_dense_argmax.append(am)
            py_dense_logits_arr = np.stack(py_dense_logits, axis=0)

            # FP32 ile makul kosinüs benzerliği
            fp32_cos = evaluate_cosine_similarity(fp32_logits, py_dense_logits_arr)
            self.assertGreater(fp32_cos, 0.75)

            # Gerçek C99 sürücüsünü derle ve çalıştır
            driver_c = tmp_path / "driver.c"
            driver_c.write_text(
                f"""
#include <stdio.h>
#include <stdint.h>
#include "nodus_runtime.h"
#include "{Path(report.c_header_path).name}"

static uint8_t sram_arena[NODUS_PAGED_SRAM_SIZE];
static float logits_buf[256];

static void run_mode(const char* tag, float ratio) {{
    NodusStorage st;
    NodusMemStorageCtx mctx;
    NodusPagedRuntime rt;
    NodusExecConfig cfg;
    NodusExecStats stats;
    uint32_t toks[4] = {{5u, 19u, 42u, 7u}};
    uint32_t pos;
    int rc;

    nodus_storage_init_mem(&st, &mctx, nodus_weights_flash, NODUS_FLASH_SIZE);
    rc = nodus_paged_init(&rt, &st, sram_arena, sizeof(sram_arena),
                          NODUS_MAX_SEQ_LEN, NODUS_WEIGHT_SLAB_SIZE);
    if (rc != NODUS_OK) {{
        fprintf(stderr, "init failed: %d\\n", rc);
        return;
    }}
    nodus_exec_config_default(&cfg);
    cfg.ffn_active_ratio = ratio;
    cfg.ffn_min_active = 16u;

    for (pos = 0u; pos < 4u; ++pos) {{
        uint32_t best = 0u;
        rc = nodus_paged_forward_token(&rt, toks[pos], pos, &cfg, logits_buf, &best, &stats);
        if (rc != NODUS_OK) {{
            fprintf(stderr, "forward failed: %d\\n", rc);
            return;
        }}
        printf("%s pos=%u sram=%zu argmax=%u bytes=%llu baseline=%llu skipped=%llu total=%llu logits=%.6f,%.6f,%.6f,%.6f\\n",
               tag, pos, stats.sram_used_bytes, best,
               (unsigned long long)stats.storage_bytes_read,
               (unsigned long long)stats.dense_bytes_baseline,
               (unsigned long long)stats.ffn_neurons_skipped,
               (unsigned long long)stats.ffn_neurons_total,
               logits_buf[0], logits_buf[1], logits_buf[best], logits_buf[255]);
    }}
}}

int main(void) {{
    run_mode("DENSE", 1.0f);
    run_mode("SPARSE", 0.35f);
    return 0;
}}
""",
                encoding="utf-8",
            )

            exe_path = tmp_path / "test_v5_driver"
            cmd = [
                "cc",
                "-std=c99",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-I",
                str(REPO_ROOT / "runtime_c"),
                "-I",
                str(tmp_path / "out"),
                str(REPO_ROOT / "runtime_c" / "nodus_runtime.c"),
                str(driver_c),
                "-o",
                str(exe_path),
            ]
            subprocess.run(cmd, check=True)
            out_txt = subprocess.check_output([str(exe_path)], text=True).strip().splitlines()
            self.assertEqual(len(out_txt), 8)

            dense_bytes = 0
            sparse_bytes = 0
            for idx in range(4):
                parts = dict(tok.split("=") for tok in out_txt[idx].split()[1:])
                self.assertEqual(int(parts["sram"]), report.arena_plan["total_bytes"])
                self.assertEqual(int(parts["argmax"]), py_dense_argmax[idx])
                c_vals = [float(v) for v in parts["logits"].split(",")]
                best_i = py_dense_argmax[idx]
                py_vals = [
                    float(py_dense_logits_arr[idx, 0]),
                    float(py_dense_logits_arr[idx, 1]),
                    float(py_dense_logits_arr[idx, best_i]),
                    float(py_dense_logits_arr[idx, 255]),
                ]
                max_diff = max(abs(a - b) for a, b in zip(c_vals, py_vals))
                self.assertLess(max_diff, 5e-4, f"C99 vs Python parity mismatch at pos={idx}: {max_diff}")
                dense_bytes += int(parts["bytes"])

            for idx in range(4, 8):
                parts = dict(tok.split("=") for tok in out_txt[idx].split()[1:])
                skipped = int(parts["skipped"])
                total = int(parts["total"])
                self.assertGreater(skipped / float(total), 0.60)
                sparse_bytes += int(parts["bytes"])

            # Sparse FFN modunda depolamadan okunan bayt sayısı belirgin şekilde düşmeli
            self.assertLess(sparse_bytes, dense_bytes)
            io_saved_pct = (1.0 - sparse_bytes / float(dense_bytes)) * 100.0
            self.assertGreater(io_saved_pct, 10.0)

    def test_esp32_320kb_budget_with_large_vocab_zero_logits_sram(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            model_dir = _create_mini_qwen_safetensors(
                tmp_path / "esp32_llm",
                dim=128,
                hidden_dim=256,
                n_blocks=4,
                n_heads=4,
                n_kv_heads=2,
                vocab_size=2048,
                tie_word_embeddings=True,
            )
            ir = load_model_to_ir(model_dir, max_vocab=0)
            # Büyük sözlük simülasyonu (32K vocab) bile SRAM'i büyütmez (chunked LM-head)
            ir.vocab_size = 32000
            plan = compute_paged_sram_plan(ir, max_sram_bytes=327680, max_seq_len=64, weight_slab_bytes=4096)
            self.assertTrue(plan["fits_esp32_320kb"])
            self.assertLess(plan["total_bytes"], 65536)  # < 64 KB SRAM!


if __name__ == "__main__":
    unittest.main()
