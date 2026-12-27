from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

import numpy as np

from compiler import CompileConfig, compile_model
from simulator.bit_accurate import NodusSimulator
from studio.app import create_server
from studio.c99_bridge import NodusC99Engine
from tests.test_v5_paged_mcu import _create_mini_qwen_safetensors


REPO_ROOT = Path(__file__).resolve().parent.parent


class TestHostBridgeAndStudio(unittest.TestCase):
    def test_host_c99_bridge_and_studio_http_api_end_to_end(self) -> None:
        engine = NodusC99Engine()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            models_dir = tmp_path / "compiled"

            # 1. TinyML MLP modelini v3'e derle
            mlp_src = REPO_ROOT / "tests" / "data" / "tinyml_hdr_model"
            mlp_rep = compile_model(
                mlp_src,
                models_dir / "hdr_mlp",
                config=CompileConfig(
                    max_sram_bytes=65536,
                    group_size=32,
                    symbol_prefix="hdr_mlp",
                ),
            )

            # 2. Mini Qwen2 Transformer modelini v5'e derle
            llm_src = _create_mini_qwen_safetensors(
                tmp_path / "mini_qwen",
                dim=64,
                hidden_dim=128,
                n_blocks=2,
                n_heads=4,
                n_kv_heads=2,
                vocab_size=256,
            )
            llm_rep = compile_model(
                llm_src,
                models_dir / "mini_llm",
                config=CompileConfig(
                    max_vocab=0,
                    max_sram_bytes=131072,
                    max_seq_len=32,
                    group_size=32,
                    symbol_prefix="mini_llm",
                ),
                calibration_tokens=np.arange(64, dtype=np.int64).reshape(4, 16),
            )

            # 3. Tarama & inceleme doğrulaması
            found = engine.scan_models([models_dir])
            self.assertEqual(len(found), 2)
            kinds = {m["name"]: m["kind"] for m in found}
            self.assertEqual(kinds["mini_llm_model.nodus"], "llm_v5")
            self.assertEqual(kinds["hdr_mlp_model.nodus"], "mlp")

            # 4. MLP C99 host vs Python bit-accurate simülatör eşleşmesi
            rng = np.random.default_rng(7)
            x_in = rng.standard_normal(64).astype(np.float32)
            mlp_c99 = engine.run_mlp(mlp_rep.nodus_bin_path, x_in.tolist())
            py_sim = NodusSimulator.from_file(mlp_rep.nodus_bin_path)
            py_out = py_sim.forward_sequential(x_in)
            max_diff = float(np.max(np.abs(np.array(mlp_c99["output"], dtype=np.float32) - py_out)))
            self.assertLess(max_diff, 1e-4)

            # 5. LLM C99 FILE* streaming + sparse I/O tasarrufu doğrulaması
            dense_res = engine.run_llm(
                llm_rep.nodus_bin_path,
                token_ids=[5, 19, 42],
                max_new_tokens=4,
                ffn_active_ratio=1.0,
            )
            sparse_res = engine.run_llm(
                llm_rep.nodus_bin_path,
                token_ids=[5, 19, 42],
                max_new_tokens=4,
                ffn_active_ratio=0.35,
            )
            self.assertEqual(len(sparse_res["generated_token_ids"]), 4)
            self.assertGreater(sparse_res["telemetry"]["ffn_skip_pct"], 60.0)
            self.assertLess(
                sparse_res["telemetry"]["storage_bytes_read"],
                dense_res["telemetry"]["storage_bytes_read"],
            )
            self.assertTrue(sparse_res["telemetry"]["fits_esp32_320kb"])

            # 6. Nodus Studio HTTP API uçtan uca testi
            server, _ = create_server([models_dir], host="127.0.0.1", port=0, engine=engine)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                base = f"http://127.0.0.1:{port}"
                with urllib.request.urlopen(f"{base}/") as resp:
                    html = resp.read().decode("utf-8")
                    self.assertIn("Nodus Studio", html)

                with urllib.request.urlopen(f"{base}/api/models") as resp:
                    models_json = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(len(models_json["models"]), 2)

                req_llm = urllib.request.Request(
                    f"{base}/api/run/llm",
                    data=json.dumps(
                        {
                            "path": str(llm_rep.nodus_bin_path),
                            "prompt": "5 19 42",
                            "max_new_tokens": 3,
                            "ffn_active_ratio": 0.35,
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req_llm) as resp:
                    llm_api = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(len(llm_api["generated_token_ids"]), 3)
                    self.assertGreater(llm_api["telemetry"]["ffn_skip_pct"], 60.0)

                req_mlp = urllib.request.Request(
                    f"{base}/api/run/mlp",
                    data=json.dumps({"path": str(mlp_rep.nodus_bin_path)}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req_mlp) as resp:
                    mlp_api = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(len(mlp_api["output"]), 16)
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
