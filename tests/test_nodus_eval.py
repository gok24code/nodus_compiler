from __future__ import annotations

import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from nodus_eval.baselines import QuantEvalConfig, fwht_torch, quantize_linear_module
from nodus_eval.benchmarks import (
    compute_model_memory_stats,
    evaluate_lm_streaming,
    run_tinyml_end_to_end_benchmark,
)
from nodus_eval.pytorch_hybrid import calibrate_and_quantize_model
from nodus_math.core.gptq_ternary import eval_rehabilitated_layer_np, rehabilitate_and_quantize_layer
from nodus_math.core.hadamard import fwht_1d


REPO_ROOT = Path(__file__).resolve().parent.parent


class _MiniRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = torch.mean(x * x, dim=-1, keepdim=True)
        return x * torch.rsqrt(var + self.eps) * self.weight


class _MiniQwenBlock(nn.Module):
    def __init__(self, dim: int = 64, inter_dim: int = 128):
        super().__init__()
        self.norm1 = _MiniRMSNorm(dim)
        # Qwen-tarzı Q/K/V bias'ları
        self.q_proj = nn.Linear(dim, dim, bias=True)
        self.k_proj = nn.Linear(dim, dim, bias=True)
        self.v_proj = nn.Linear(dim, dim, bias=True)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = _MiniRMSNorm(dim)
        self.gate_proj = nn.Linear(dim, inter_dim, bias=False)
        self.up_proj = nn.Linear(dim, inter_dim, bias=False)
        self.down_proj = nn.Linear(inter_dim, dim, bias=False)

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> tuple[torch.Tensor]:
        h = self.norm1(hidden_states)
        q = self.q_proj(h)
        k = self.k_proj(h)
        v = self.v_proj(h)
        # Basit nedensel dikkat
        scale = 1.0 / (q.shape[-1] ** 0.5)
        att = torch.matmul(q, k.transpose(-1, -2)) * scale
        t = q.shape[1]
        mask = torch.triu(torch.ones(t, t, dtype=torch.bool), diagonal=1)
        att = att.masked_fill(mask, float("-inf"))
        probs = F.softmax(att, dim=-1)
        hidden_states = hidden_states + self.o_proj(torch.matmul(probs, v))
        h2 = self.norm2(hidden_states)
        hidden_states = hidden_states + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return (hidden_states,)


class _MiniTransformerModel(nn.Module):
    def __init__(self, vocab: int = 128, dim: int = 64, inter_dim: int = 128, n_layers: int = 2):
        super().__init__()
        self.embed = nn.Embedding(vocab, dim)
        self.layers = nn.ModuleList([_MiniQwenBlock(dim, inter_dim) for _ in range(n_layers)])
        self.norm = _MiniRMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
        h = self.embed(input_ids)
        for blk in self.layers:
            h = blk(h, use_cache=use_cache)[0]
        logits = self.lm_head(self.norm(h))
        return type("Out", (), {"logits": logits})()


class TestNodusEvalSuite(unittest.TestCase):
    def test_fwht_torch_matches_numpy_reference(self):
        rng = np.random.default_rng(11)
        x_np = rng.standard_normal((8, 128)).astype(np.float32)
        y_np = fwht_1d(x_np, block_size=64)
        y_pt = fwht_torch(torch.from_numpy(x_np), block_size=64).numpy()
        self.assertTrue(np.allclose(y_np, y_pt, atol=1e-4, rtol=1e-4))

    def test_pytorch_gptq_parity_with_numpy_core(self):
        rng = np.random.default_rng(22)
        W_np = rng.standard_normal((32, 64)).astype(np.float32) * 0.2
        W_np[:, :32] *= 8.0
        b_np = rng.standard_normal(32).astype(np.float32) * 0.1
        X_np = rng.standard_normal((128, 64)).astype(np.float32)

        lin = nn.Linear(64, 32, bias=True)
        with torch.no_grad():
            lin.weight.copy_(torch.from_numpy(W_np))
            lin.bias.copy_(torch.from_numpy(b_np))

        X_t = torch.from_numpy(X_np)
        H_t = (2.0 / float(X_t.shape[0])) * (X_t.double().T @ X_t.double())

        rehab_np = rehabilitate_and_quantize_layer(W_np, X_calib=X_np, per_row=True, group_size=32)
        y_np = eval_rehabilitated_layer_np(rehab_np, X_np, bias=b_np)

        q_pt = quantize_linear_module(
            lin,
            QuantEvalConfig(method="nodus_v3", group_size=32, per_row=True),
            H_raw=H_t,
            X_sample=X_t,
        )
        with torch.no_grad():
            y_pt = q_pt(X_t).numpy()

        y_ref = X_np @ W_np.T + b_np
        cos_ref_np = float(np.sum(y_ref * y_np) / (np.linalg.norm(y_ref) * np.linalg.norm(y_np)))
        cos_ref_pt = float(np.sum(y_ref * y_pt) / (np.linalg.norm(y_ref) * np.linalg.norm(y_pt)))
        cos = float(np.sum(y_np * y_pt) / (np.linalg.norm(y_np) * np.linalg.norm(y_pt)))
        self.assertLess(abs(cos_ref_np - cos_ref_pt), 0.002)
        self.assertGreater(cos, 0.99)

    def test_mini_qwen_transformer_block_calibration_and_streaming_eval(self):
        torch.manual_seed(123)
        model_fp32 = _MiniTransformerModel(vocab=128, dim=64, inter_dim=128, n_layers=2)
        # Qwen-benzeri büyük qkv bias ve ağırlık varyansları
        with torch.no_grad():
            for blk in model_fp32.layers:
                blk.q_proj.bias.mul_(2.5)
                blk.k_proj.bias.mul_(2.5)
                blk.down_proj.weight[:, :64].mul_(4.0)

        calib_batches = [torch.randint(0, 128, (2, 24)) for _ in range(4)]
        eval_batches = [torch.randint(0, 128, (2, 24)) for _ in range(3)]

        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "fp32_cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            fp32_metrics = evaluate_lm_streaming(model_fp32, eval_batches, ref_cache_dir=cache_dir, save_as_ref=True)

            # Eski bozuk pipeline (sentetik + bias düşürme) vs Yeni Nodus v3 (gerçek aktivasyon + g=32 + bias)
            m_legacy = copy.deepcopy(model_fp32)
            calibrate_and_quantize_model(
                m_legacy,
                calib_batches,
                QuantEvalConfig(method="nodus_legacy_v2", group_size=None, per_row=True, drop_bias_legacy=True),
                use_real_calib=False,
            )
            leg_metrics = evaluate_lm_streaming(m_legacy, eval_batches, ref_cache_dir=cache_dir, save_as_ref=False)

            m_v3 = copy.deepcopy(model_fp32)
            calibrate_and_quantize_model(
                m_v3,
                calib_batches,
                QuantEvalConfig(method="nodus_v3", group_size=32, per_row=True),
                use_real_calib=True,
            )
            v3_metrics = evaluate_lm_streaming(m_v3, eval_batches, ref_cache_dir=cache_dir, save_as_ref=False)
            mem_v3 = compute_model_memory_stats(m_v3)

            self.assertLess(v3_metrics["kl_divergence"], leg_metrics["kl_divergence"])
            self.assertGreater(v3_metrics["logit_cosine"], leg_metrics["logit_cosine"])
            self.assertLess(mem_v3["eff_bits_per_linear_weight"], 4.5)
            self.assertGreater(fp32_metrics["n_eval_tokens"], 0)

    def test_tinyml_end_to_end_c99_benchmark_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = run_tinyml_end_to_end_benchmark(
                runtime_c_dir=REPO_ROOT / "runtime_c",
                work_dir=Path(tmp),
            )
            c99 = res["c99_deployment"]
            self.assertGreater(c99["c99_accuracy_pct"], 85.0)
            self.assertLess(c99["c99_vs_python_max_diff"], 1e-4)
            self.assertGreater(c99["compression_ratio"], 7.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
