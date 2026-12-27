from __future__ import annotations

import numpy as np

from frontend.ir import LayerIR, ModelIR


def _rmsnorm_np(x: np.ndarray, weight: np.ndarray | None, eps: float) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    inv_rms = 1.0 / np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + float(eps))
    out = x64 * inv_rms
    if weight is not None:
        out = out * np.asarray(weight, dtype=np.float64)
    return out


def _linear_np(x: np.ndarray, layer: LayerIR) -> np.ndarray:
    w = np.asarray(layer.weight.data, dtype=np.float64)
    y = x @ w.T
    if layer.bias is not None:
        y = y + np.asarray(layer.bias.data, dtype=np.float64)
    return y


def _rope_np(vec: np.ndarray, theta_base: float) -> np.ndarray:
    # vec: (B, S, n_heads, head_dim)
    _, seq_len, _, head_dim = vec.shape
    half = head_dim // 2
    d = np.arange(half, dtype=np.float64)
    inv_freq = 1.0 / (float(theta_base) ** (2.0 * d / float(head_dim)))
    pos = np.arange(seq_len, dtype=np.float64)[:, None]
    angles = pos * inv_freq[None, :]  # (S, half)
    cos = np.cos(angles)[None, :, None, :]
    sin = np.sin(angles)[None, :, None, :]
    x0 = vec[..., :half]
    x1 = vec[..., half:]
    out = np.empty_like(vec)
    out[..., :half] = x0 * cos - x1 * sin
    out[..., half:] = x1 * cos + x0 * sin
    return out


def _softmax_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def _silu_np(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -80.0, 80.0)
    return x_clip / (1.0 + np.exp(-x_clip))


def collect_transformer_calibration_activations(
    model_ir: ModelIR,
    token_sequences: np.ndarray,
    max_rows_per_layer: int = 512,
) -> dict[str, np.ndarray]:
    """
    ModelIR üzerindeki gerçek Transformer ileri yayılımını (RMSNorm + RoPE +
    Causal GQA + SwiGLU) FP64/FP32 referans ağırlıklarla çalıştırarak her
    Linear katmanı (q/k/v/o/gate/up/down) için gerçek giriş aktivasyonlarını
    toplar. PyTorch bağımlılığı gerektirmez.
    """
    if not model_ir.is_transformer:
        return {}
    if model_ir.embed_tokens is None:
        raise ValueError("Transformer kalibrasyonu için model_ir.embed_tokens gereklidir.")

    tokens = np.asarray(token_sequences, dtype=np.int64)
    if tokens.ndim == 1:
        tokens = tokens[None, :]
    if tokens.ndim != 2 or tokens.size == 0:
        raise ValueError(f"token_sequences 1D veya 2D olmalıdır, alınan: {tokens.shape}")

    vocab_size = int(model_ir.embed_tokens.data.shape[0])
    tokens = np.clip(tokens, 0, max(0, vocab_size - 1))

    embed = np.asarray(model_ir.embed_tokens.data, dtype=np.float64)
    x = embed[tokens]  # (B, S, dim)
    bsz, seq_len, dim = x.shape

    n_heads = max(1, int(model_ir.n_heads))
    head_dim = int(model_ir.head_dim) if model_ir.head_dim > 0 else (dim // n_heads)
    n_kv_heads = int(model_ir.n_kv_heads) if model_ir.n_kv_heads > 0 else n_heads
    kv_mul = max(1, n_heads // n_kv_heads)
    eps = float(model_ir.rms_norm_eps)
    theta = float(model_ir.rope_theta)

    causal_mask = np.triu(np.full((seq_len, seq_len), -1e9, dtype=np.float64), k=1)
    calib: dict[str, np.ndarray] = {}

    def _cap(arr_3d: np.ndarray) -> np.ndarray:
        flat = arr_3d.reshape(-1, arr_3d.shape[-1])
        if flat.shape[0] > max_rows_per_layer:
            idx = np.linspace(0, flat.shape[0] - 1, max_rows_per_layer, dtype=np.int64)
            return flat[idx].copy()
        return flat.copy()

    for blk in model_ir.blocks:
        q_layer = model_ir.layers[blk.q_proj]
        k_layer = model_ir.layers[blk.k_proj]
        v_layer = model_ir.layers[blk.v_proj]
        o_layer = model_ir.layers[blk.o_proj]
        gate_layer = model_ir.layers[blk.gate_proj]
        up_layer = model_ir.layers[blk.up_proj]
        down_layer = model_ir.layers[blk.down_proj]

        in_norm_w = blk.input_layernorm.data if blk.input_layernorm is not None else None
        h = _rmsnorm_np(x, in_norm_w, eps)
        h_cap = _cap(h)
        calib[q_layer.weight.name] = h_cap
        calib[k_layer.weight.name] = h_cap
        calib[v_layer.weight.name] = h_cap

        q = _linear_np(h, q_layer).reshape(bsz, seq_len, n_heads, head_dim)
        k = _linear_np(h, k_layer).reshape(bsz, seq_len, n_kv_heads, head_dim)
        v = _linear_np(h, v_layer).reshape(bsz, seq_len, n_kv_heads, head_dim)

        q = _rope_np(q, theta)
        k = _rope_np(k, theta)

        if kv_mul > 1:
            k_rep = np.repeat(k, kv_mul, axis=2)
            v_rep = np.repeat(v, kv_mul, axis=2)
        else:
            k_rep = k
            v_rep = v

        # (B, H, S, D)
        qt = np.transpose(q, (0, 2, 1, 3))
        kt = np.transpose(k_rep, (0, 2, 1, 3))
        vt = np.transpose(v_rep, (0, 2, 1, 3))

        scores = (qt @ np.transpose(kt, (0, 1, 3, 2))) / np.sqrt(float(head_dim))
        scores = scores + causal_mask[None, None, :, :]
        probs = _softmax_np(scores, axis=-1)
        attn_out = np.transpose(probs @ vt, (0, 2, 1, 3)).reshape(bsz, seq_len, n_heads * head_dim)

        calib[o_layer.weight.name] = _cap(attn_out)
        x = x + _linear_np(attn_out, o_layer)

        post_norm_w = blk.post_attention_layernorm.data if blk.post_attention_layernorm is not None else None
        h2 = _rmsnorm_np(x, post_norm_w, eps)
        h2_cap = _cap(h2)
        calib[gate_layer.weight.name] = h2_cap
        calib[up_layer.weight.name] = h2_cap

        gate = _linear_np(h2, gate_layer)
        up = _linear_np(h2, up_layer)
        ffn_mid = _silu_np(gate) * up

        calib[down_layer.weight.name] = _cap(ffn_mid)
        x = x + _linear_np(ffn_mid, down_layer)

    return calib


def forward_transformer_fp32(model_ir: ModelIR, token_ids: list[int] | np.ndarray) -> np.ndarray:
    """
    ModelIR'deki FP32/FP64 referans ağırlıklarla tam Transformer ileri yayılımı
    çalıştırır ve tüm pozisyonlar için logit matrisini (S, vocab_size) döndürür.
    """
    if not model_ir.is_transformer or model_ir.embed_tokens is None:
        raise ValueError("FP32 Transformer ileri yayılımı için blocks ve embed_tokens gereklidir.")

    toks = np.asarray(token_ids, dtype=np.int64).reshape(-1)
    embed = np.asarray(model_ir.embed_tokens.data, dtype=np.float64)
    x = embed[toks][None, :, :]  # (1, S, dim)
    bsz, seq_len, dim = x.shape

    n_heads = max(1, int(model_ir.n_heads))
    head_dim = int(model_ir.head_dim) if model_ir.head_dim > 0 else (dim // n_heads)
    n_kv_heads = int(model_ir.n_kv_heads) if model_ir.n_kv_heads > 0 else n_heads
    kv_mul = max(1, n_heads // n_kv_heads)
    eps = float(model_ir.rms_norm_eps)
    theta = float(model_ir.rope_theta)
    causal_mask = np.triu(np.full((seq_len, seq_len), -1e9, dtype=np.float64), k=1)

    for blk in model_ir.blocks:
        q_layer = model_ir.layers[blk.q_proj]
        k_layer = model_ir.layers[blk.k_proj]
        v_layer = model_ir.layers[blk.v_proj]
        o_layer = model_ir.layers[blk.o_proj]
        gate_layer = model_ir.layers[blk.gate_proj]
        up_layer = model_ir.layers[blk.up_proj]
        down_layer = model_ir.layers[blk.down_proj]

        in_norm_w = blk.input_layernorm.data if blk.input_layernorm is not None else None
        h = _rmsnorm_np(x, in_norm_w, eps)
        q = _rope_np(_linear_np(h, q_layer).reshape(bsz, seq_len, n_heads, head_dim), theta)
        k = _rope_np(_linear_np(h, k_layer).reshape(bsz, seq_len, n_kv_heads, head_dim), theta)
        v = _linear_np(h, v_layer).reshape(bsz, seq_len, n_kv_heads, head_dim)

        k_rep = np.repeat(k, kv_mul, axis=2) if kv_mul > 1 else k
        v_rep = np.repeat(v, kv_mul, axis=2) if kv_mul > 1 else v

        qt = np.transpose(q, (0, 2, 1, 3))
        kt = np.transpose(k_rep, (0, 2, 1, 3))
        vt = np.transpose(v_rep, (0, 2, 1, 3))

        scores = (qt @ np.transpose(kt, (0, 1, 3, 2))) / np.sqrt(float(head_dim)) + causal_mask[None, None, :, :]
        probs = _softmax_np(scores, axis=-1)
        attn_out = np.transpose(probs @ vt, (0, 2, 1, 3)).reshape(bsz, seq_len, n_heads * head_dim)
        x = x + _linear_np(attn_out, o_layer)

        post_norm_w = blk.post_attention_layernorm.data if blk.post_attention_layernorm is not None else None
        h2 = _rmsnorm_np(x, post_norm_w, eps)
        ffn_mid = _silu_np(_linear_np(h2, gate_layer)) * _linear_np(h2, up_layer)
        x = x + _linear_np(ffn_mid, down_layer)

    fn_w = model_ir.final_norm.data if model_ir.final_norm is not None else None
    x_norm = _rmsnorm_np(x[0], fn_w, eps)  # (S, dim)
    if model_ir.lm_head is not None:
        lm_w = np.asarray(model_ir.lm_head.data, dtype=np.float64)
    else:
        lm_w = embed
    return (x_norm @ lm_w.T).astype(np.float32)
