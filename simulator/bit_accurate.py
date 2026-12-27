from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import numpy as np

from backend.bit_packer import (
    BLOCK_DESC_STRUCT,
    FORMAT_VERSION,
    FORMAT_VERSION_PER_ROW,
    FORMAT_VERSION_V3,
    FORMAT_VERSION_V4,
    FORMAT_VERSION_V5,
    LAYER_FLAG_COL_MAJOR,
    LAYER_FLAG_HAS_BIAS,
    RESIDUAL_DESC_STRUCT,
    HEADER_STRUCT,
    LAYER_DESC_STRUCT,
    MAGIC_NUMBER,
    RESERVED_V3_STRUCT,
    SUPPORTED_FORMAT_VERSIONS,
    TRANSFORMER_HEADER_STRUCT,
)


@dataclass
class NodusLayerBinary:
    layer_id: int
    in_features: int
    out_features: int
    gamma: float | np.ndarray
    hadamard_block_size: int
    packed_weights: np.ndarray  # (out_features, row_bytes) veya col-major (in_features, col_bytes) uint8
    bias: np.ndarray | None = None
    group_size: int = 0
    salient_indices: np.ndarray | None = None
    residual_weights: np.ndarray | None = None
    residual_scales: np.ndarray | None = None
    smooth_scales: np.ndarray | None = None
    is_col_major: bool = False


@dataclass
class NodusBlockBinary:
    q_proj: int
    k_proj: int
    v_proj: int
    o_proj: int
    gate_proj: int
    up_proj: int
    down_proj: int
    attn_norm: np.ndarray | None = None
    ffn_norm: np.ndarray | None = None
    down_is_col_major: bool = False


@dataclass
class NodusTransformerBinary:
    n_blocks: int
    n_kv_heads: int
    head_dim: int
    vocab_size: int
    dim: int
    hidden_dim: int
    rms_norm_eps: float
    rope_theta: float
    flags: int
    blocks: list[NodusBlockBinary]
    final_norm: np.ndarray | None = None
    embed_i8: np.ndarray | None = None
    embed_scales: np.ndarray | None = None
    lm_head_i8: np.ndarray | None = None
    lm_head_scales: np.ndarray | None = None


@dataclass
class NodusBinaryModel:
    version: int
    quant_mode: int
    dim: int
    hidden_dim: int
    n_layers: int
    n_heads: int
    vocab_size: int
    seq_len: int
    hadamard_block_size: int
    layers: list[NodusLayerBinary]
    group_size: int = 0
    transformer: NodusTransformerBinary | None = None


def unpack_byte(byte_val: int) -> tuple[int, int, int, int]:
    """
    Tek bir uint8 baytından 4 adet {-1, 0, +1} ağırlığını geri çözer.
    Kodlama: 0b00 -> 0, 0b01 -> +1, 0b10 -> -1
    """
    b = int(byte_val) & 0xFF
    parts: list[int] = []
    for shift in (0, 2, 4, 6):
        code = (b >> shift) & 0x03
        if code == 0:
            parts.append(0)
        elif code == 1:
            parts.append(1)
        elif code == 2:
            parts.append(-1)
        else:
            raise ValueError(f"Geçersiz 2-bit paketlenmiş kod: 0b11 (bayt=0x{b:02X})")
    return (parts[0], parts[1], parts[2], parts[3])


def unpack_ternary_row(packed_row: np.ndarray, in_features: int) -> np.ndarray:
    """1D paketli uint8 satırını in_features uzunluğunda int8 {-1, 0, +1} vektörüne açar."""
    arr = np.asarray(packed_row, dtype=np.uint8).reshape(-1)
    out = np.zeros(arr.size * 4, dtype=np.int8)
    for idx, byte_val in enumerate(arr):
        w0, w1, w2, w3 = unpack_byte(int(byte_val))
        base = idx * 4
        out[base] = w0
        out[base + 1] = w1
        out[base + 2] = w2
        out[base + 3] = w3
    return out[:in_features]


def unpack_ternary_matrix(
    packed_weights: np.ndarray,
    out_features: int,
    in_features: int,
) -> np.ndarray:
    """
    Satır-bazlı 2-bit paketli ağırlıkları (out_features, in_features) int8 matrisine geri açar.
    """
    row_bytes = (in_features + 3) // 4
    packed_2d = np.asarray(packed_weights, dtype=np.uint8).reshape(out_features, row_bytes)
    lut = np.array([0, 1, -1, 0], dtype=np.int8)

    w0 = lut[packed_2d & 0x03]
    w1 = lut[(packed_2d >> 2) & 0x03]
    w2 = lut[(packed_2d >> 4) & 0x03]
    w3 = lut[(packed_2d >> 6) & 0x03]

    unpacked = np.stack((w0, w1, w2, w3), axis=-1).reshape(out_features, row_bytes * 4)
    return np.ascontiguousarray(unpacked[:, :in_features])


def _inv_sqrt_pow2_f32(block_size: int) -> np.float32:
    scale = np.float32(1.0)
    b = int(block_size)
    while b >= 4:
        scale = np.float32(scale * np.float32(0.5))
        b >>= 2
    if b == 2:
        scale = np.float32(scale * np.float32(0.70710678118654752440))
    return scale


def fwht_f32_hw(x: np.ndarray, block_size: int) -> np.ndarray:
    """
    runtime_c/nodus_runtime.c::nodus_fwht_f32 ile birebir aynı float32 kelebek sırasıyla FWHT uygular.
    """
    arr = np.asarray(x, dtype=np.float32).reshape(-1).copy()
    n = arr.size
    if block_size <= 1:
        return arr
    if (block_size & (block_size - 1)) != 0 or (n % block_size) != 0:
        raise ValueError(f"Geçersiz FWHT parametreleri: n={n}, block_size={block_size}")

    norm = _inv_sqrt_pow2_f32(block_size)
    for block_start in range(0, n, block_size):
        h = 1
        while h < block_size:
            step = h << 1
            for i in range(0, block_size, step):
                for j in range(i, i + h):
                    idx0 = block_start + j
                    idx1 = block_start + j + h
                    a = arr[idx0]
                    b = arr[idx1]
                    arr[idx0] = np.float32(a + b)
                    arr[idx1] = np.float32(a - b)
            h <<= 1
        for i in range(block_size):
            arr[block_start + i] = np.float32(arr[block_start + i] * norm)
    return arr


def quantize_activation_int8_hw(x: np.ndarray) -> tuple[np.ndarray, float]:
    """
    runtime_c/nodus_runtime.c::nodus_quantize_activation_int8 ile birebir aynı float32/INT8
    ölçekleme ve yuvarlama mantığını çalıştırır.
    """
    arr = np.asarray(x, dtype=np.float32).reshape(-1)
    max_val = np.float32(0.0)
    for v in arr:
        av = np.float32(-v) if v < np.float32(0.0) else v
        if av > max_val:
            max_val = av

    scale_x = np.float32(np.float32(max_val + np.float32(1e-8)) / np.float32(127.0))
    inv_scale = np.float32(np.float32(1.0) / scale_x)

    x_q = np.empty(arr.size, dtype=np.int8)
    for i, v in enumerate(arr):
        scaled = np.float32(v * inv_scale)
        q = int(np.float32(scaled + np.float32(0.5))) if scaled >= np.float32(0.0) else int(np.float32(scaled - np.float32(0.5)))
        if q > 127:
            q = 127
        elif q < -127:
            q = -127
        x_q[i] = np.int8(q)

    return x_q, float(scale_x)


def matmul_158_reference(
    packed_weights: np.ndarray,
    x_q: np.ndarray,
    gamma: float | np.ndarray,
    scale_x: float,
    in_features: int | None = None,
    out_features: int | None = None,
) -> np.ndarray:
    """
    C99 donanım motoru (nodus_matmul_158 / nodus_matmul_158_per_row) ile birebir aynı
    çarpma-içermeyen tam sayı toplama/çıkarma mantığını işletir.

    packed_weights: (out_features, row_bytes) 2D uint8 dizisi veya 1D uint8 dizisi
                    (1D verilmişse in_features ve out_features zorunludur).
    x_q: (in_features,) int8 dizisi.
    gamma: skaler float (per-tensor, v1) veya (out_features,) float32 dizisi (per-row, v2).
    """
    x_arr = np.asarray(x_q, dtype=np.int8).reshape(-1)
    if in_features is None:
        in_features = int(x_arr.size)
    row_bytes = (in_features + 3) // 4

    w_arr = np.asarray(packed_weights, dtype=np.uint8)
    if w_arr.ndim == 2:
        if out_features is None:
            out_features = int(w_arr.shape[0])
        if w_arr.shape[1] != row_bytes:
            raise ValueError(
                f"packed_weights sütun sayısı ({w_arr.shape[1]}) != beklenen row_bytes ({row_bytes})"
            )
        w_2d = w_arr
    else:
        if out_features is None:
            if w_arr.size % row_bytes != 0:
                raise ValueError("1D packed_weights için out_features belirtilmelidir.")
            out_features = w_arr.size // row_bytes
        w_2d = w_arr[: out_features * row_bytes].reshape(out_features, row_bytes)

    gamma_arr = np.asarray(gamma, dtype=np.float32)
    is_per_row = gamma_arr.ndim > 0
    if is_per_row:
        row_gammas = gamma_arr.reshape(-1)
        if row_gammas.size != out_features:
            raise ValueError(
                f"per-row gamma uzunluğu ({row_gammas.size}) != out_features ({out_features})"
            )
        sx_f32 = np.float32(scale_x)
        scalar_combined = np.float32(0.0)
    else:
        row_gammas = None
        sx_f32 = np.float32(scale_x)
        scalar_combined = np.float32(np.float32(gamma_arr) * sx_f32)

    out = np.zeros(out_features, dtype=np.float32)

    for i in range(out_features):
        acc = 0
        row = w_2d[i]
        for b in range(row_bytes):
            byte_val = int(row[b])
            base_j = b * 4
            for k in range(4):
                j = base_j + k
                if j >= in_features:
                    break
                code = (byte_val >> (2 * k)) & 0x03
                if code == 1:
                    acc += int(x_arr[j])
                elif code == 2:
                    acc -= int(x_arr[j])
        if is_per_row:
            assert row_gammas is not None
            combined_scale = np.float32(np.float32(row_gammas[i]) * sx_f32)
        else:
            combined_scale = scalar_combined
        out[i] = np.float32(np.float32(acc) * combined_scale)

    return out


def matmul_158_grouped_reference(
    packed_weights: np.ndarray,
    x_q: np.ndarray,
    gamma: float | np.ndarray,
    scale_x: float,
    group_size: int,
    in_features: int | None = None,
    out_features: int | None = None,
) -> np.ndarray:
    """
    C99 donanım motorundaki nodus_matmul_158_grouped ile IEEE-754 float32 sırasıyla
    bit-düzeyinde eşdeğer grup-ölçekli 1.58-bit matmul referansı.
    """
    x_arr = np.asarray(x_q, dtype=np.int8).reshape(-1)
    if in_features is None:
        in_features = int(x_arr.size)
    gamma_arr = np.asarray(gamma, dtype=np.float32)

    if group_size <= 0 or group_size >= in_features or gamma_arr.ndim < 2:
        return matmul_158_reference(
            packed_weights=packed_weights,
            x_q=x_arr,
            gamma=gamma_arr.reshape(-1) if gamma_arr.ndim == 2 and gamma_arr.shape[1] == 1 else gamma_arr,
            scale_x=scale_x,
            in_features=in_features,
            out_features=out_features,
        )

    row_bytes = (in_features + 3) // 4
    w_arr = np.asarray(packed_weights, dtype=np.uint8)
    if w_arr.ndim == 2:
        if out_features is None:
            out_features = int(w_arr.shape[0])
        w_2d = w_arr
    else:
        if out_features is None:
            out_features = w_arr.size // row_bytes
        w_2d = w_arr[: out_features * row_bytes].reshape(out_features, row_bytes)

    n_groups = (in_features + group_size - 1) // group_size
    if gamma_arr.shape != (out_features, n_groups):
        raise ValueError(
            f"group gamma şekli {gamma_arr.shape} != beklenen ({out_features}, {n_groups})"
        )

    W_int8 = unpack_ternary_matrix(w_2d, out_features, in_features).astype(np.int32)
    x_i32 = x_arr.astype(np.int32)
    sx_f32 = np.float32(scale_x)
    out = np.zeros(out_features, dtype=np.float32)

    # C99 nodus_matmul_158_grouped ile aynı float32 grup toplama sırası
    group_accs = np.zeros((out_features, n_groups), dtype=np.int32)
    for g in range(n_groups):
        c0 = g * group_size
        c1 = min(c0 + group_size, in_features)
        group_accs[:, g] = W_int8[:, c0:c1] @ x_i32[c0:c1]

    for i in range(out_features):
        s_val = np.float32(0.0)
        for g in range(n_groups):
            prod = np.float32(np.float32(int(group_accs[i, g])) * gamma_arr[i, g])
            s_val = np.float32(s_val + prod)
        out[i] = np.float32(s_val * sx_f32)

    return out


def rmsnorm_f32_hw(x: np.ndarray, weight: np.ndarray | None = None, eps: float = 1e-6) -> np.ndarray:
    """C99 nodus_rmsnorm_f32 eşdeğeri."""
    x_f = np.asarray(x, dtype=np.float32)
    ss = np.mean(x_f * x_f, axis=-1, keepdims=True, dtype=np.float32)
    inv_rms = (np.float32(1.0) / np.sqrt(ss + np.float32(eps))).astype(np.float32)
    y = (x_f * inv_rms).astype(np.float32)
    if weight is not None:
        y = (y * np.asarray(weight, dtype=np.float32)).astype(np.float32)
    return y


def silu_mul_f32_hw(gate: np.ndarray, up: np.ndarray) -> np.ndarray:
    """C99 nodus_silu_mul_f32 eşdeğeri (SwiGLU)."""
    g = np.asarray(gate, dtype=np.float32)
    u = np.asarray(up, dtype=np.float32)
    sig = (np.float32(1.0) / (np.float32(1.0) + np.exp(-g))).astype(np.float32)
    return ((g * sig) * u).astype(np.float32)


def rope_f32_hw(vec: np.ndarray, n_heads: int, head_dim: int, pos: int, theta_base: float = 10000.0) -> np.ndarray:
    """C99 nodus_rope_f32 eşdeğeri (half-split rotary embeddings)."""
    out = np.asarray(vec, dtype=np.float32).copy().reshape(n_heads, head_dim)
    half = head_dim // 2
    d_idx = np.arange(half, dtype=np.float32)
    inv_freq = (float(theta_base) ** (-(2.0 * d_idx) / float(head_dim))).astype(np.float32)
    angles = (np.float32(pos) * inv_freq).astype(np.float32)
    cos_a = np.cos(angles).astype(np.float32)
    sin_a = np.sin(angles).astype(np.float32)
    x0 = out[:, :half].copy()
    x1 = out[:, half:].copy()
    out[:, :half] = (x0 * cos_a - x1 * sin_a).astype(np.float32)
    out[:, half:] = (x1 * cos_a + x0 * sin_a).astype(np.float32)
    return out


def softmax_f32_hw(x: np.ndarray) -> np.ndarray:
    """C99 nodus_softmax_f32 eşdeğeri."""
    xf = np.asarray(x, dtype=np.float32)
    ex = np.exp(xf - np.max(xf, axis=-1, keepdims=True)).astype(np.float32)
    return (ex / np.sum(ex, axis=-1, keepdims=True, dtype=np.float32)).astype(np.float32)


def load_nodus_binary(path: str | os.PathLike[str]) -> NodusBinaryModel:
    """
    Diskteki .nodus ikili dosyasını okuyup doğrular ve NodusBinaryModel döndürür.
    """
    raw = Path(path).read_bytes()
    if len(raw) < HEADER_STRUCT.size:
        raise ValueError(f"Geçersiz .nodus dosyası (64 bayttan küçük): {path}")

    (
        magic,
        version,
        quant_mode,
        dim,
        hidden_dim,
        n_layers,
        n_heads,
        vocab_size,
        seq_len,
        hadamard_block_size,
        layer_desc_offset,
        weights_offset,
        _reserved,
    ) = HEADER_STRUCT.unpack_from(raw, 0)

    if magic != MAGIC_NUMBER:
        raise ValueError(f"Geçersiz magic_number: 0x{magic:08X} (beklenen 0x{MAGIC_NUMBER:08X})")
    if version not in SUPPORTED_FORMAT_VERSIONS:
        raise ValueError(
            f"Desteklenmeyen sürüm: {version} (beklenen {SUPPORTED_FORMAT_VERSIONS})"
        )

    raw_descs: list[tuple[int, int, int, int]] = []
    for idx in range(n_layers):
        raw_descs.append(
            LAYER_DESC_STRUCT.unpack_from(
                raw, layer_desc_offset + idx * LAYER_DESC_STRUCT.size
            )
        )

    group_size_v3 = 0
    bias_offset = 0
    residual_offset = 0
    smooth_offset = 0
    tf_meta_offset = 0
    if version in (FORMAT_VERSION_V3, FORMAT_VERSION_V4, FORMAT_VERSION_V5):
        group_size_v3, bias_offset, residual_offset, smooth_offset, tf_meta_offset = RESERVED_V3_STRUCT.unpack_from(_reserved, 0)
        total_scales = 0
        for in_f, out_f, _, _ in raw_descs:
            n_grp = ((int(in_f) + group_size_v3 - 1) // group_size_v3) if group_size_v3 > 0 else 1
            total_scales += int(out_f) * n_grp
        expected_scale_bytes = total_scales * 4
        if HEADER_STRUCT.size + expected_scale_bytes > layer_desc_offset:
            raise ValueError("v3 ölçek tablosu layer_desc_offset sınırını aşıyor.")
        all_scales = np.frombuffer(
            raw, dtype="<f4", count=total_scales, offset=HEADER_STRUCT.size
        )
    elif version == FORMAT_VERSION_PER_ROW:
        total_scales = sum(int(d[1]) for d in raw_descs)
        expected_scale_bytes = total_scales * 4
        if HEADER_STRUCT.size + expected_scale_bytes > layer_desc_offset:
            raise ValueError("v2 per-row ölçek tablosu layer_desc_offset sınırını aşıyor.")
        all_scales = np.frombuffer(
            raw, dtype="<f4", count=total_scales, offset=HEADER_STRUCT.size
        )
    else:
        all_scales = np.frombuffer(
            raw, dtype="<f4", count=n_layers, offset=HEADER_STRUCT.size
        )

    layers: list[NodusLayerBinary] = []
    scale_cursor = 0
    bias_cursor = int(bias_offset)
    for idx, (in_f, out_f, w_off, h_blk) in enumerate(raw_descs):
        is_col_major = version >= FORMAT_VERSION_V5 and ((int(h_blk) & LAYER_FLAG_COL_MAJOR) != 0)
        if is_col_major:
            col_bytes = (out_f + 3) // 4
            n_bytes = in_f * col_bytes
            start = weights_offset + w_off
            end = start + n_bytes
            if end > len(raw):
                raise ValueError(f"Katman {idx} ağırlık bloğu dosya sonunu aşıyor.")
            packed = np.frombuffer(raw[start:end], dtype=np.uint8).reshape(in_f, col_bytes).copy()
        else:
            row_bytes = (in_f + 3) // 4
            n_bytes = out_f * row_bytes
            start = weights_offset + w_off
            end = start + n_bytes
            if end > len(raw):
                raise ValueError(f"Katman {idx} ağırlık bloğu dosya sonunu aşıyor.")
            packed = np.frombuffer(raw[start:end], dtype=np.uint8).reshape(out_f, row_bytes).copy()

        layer_bias: np.ndarray | None = None
        if version in (FORMAT_VERSION_V3, FORMAT_VERSION_V4, FORMAT_VERSION_V5):
            h_clean = int(h_blk & 0xFFFF)
            has_bias = (int(h_blk) & LAYER_FLAG_HAS_BIAS) != 0
            n_grp = ((int(in_f) + group_size_v3 - 1) // group_size_v3) if group_size_v3 > 0 else 1
            count = int(out_f) * n_grp
            layer_slice = all_scales[scale_cursor : scale_cursor + count].astype(np.float32).copy()
            scale_cursor += count
            if n_grp > 1:
                layer_gamma: float | np.ndarray = layer_slice.reshape(int(out_f), n_grp)
            else:
                layer_gamma = layer_slice
            if has_bias and bias_offset != 0:
                b_bytes = int(out_f) * 4
                if bias_cursor + b_bytes > weights_offset:
                    raise ValueError(f"Katman {idx} bias tablosu weights_offset sınırını aşıyor.")
                layer_bias = np.frombuffer(raw, dtype="<f4", count=int(out_f), offset=bias_cursor).copy()
                bias_cursor += b_bytes
            layer_group_size = int(group_size_v3)
        elif version == FORMAT_VERSION_PER_ROW:
            h_clean = int(h_blk)
            layer_gamma = all_scales[scale_cursor : scale_cursor + out_f].astype(np.float32).copy()
            scale_cursor += out_f
            layer_group_size = 0
        else:
            h_clean = int(h_blk)
            layer_gamma = float(all_scales[idx])
            layer_group_size = 0

        smooth_scales = None
        if version in (FORMAT_VERSION_V4, FORMAT_VERSION_V5) and smooth_offset:
            if smooth_offset % 4 or smooth_offset + n_layers * 4 > weights_offset:
                raise ValueError("Invalid SmoothQuant table.")
            off = int.from_bytes(raw[smooth_offset + idx * 4:smooth_offset + idx * 4 + 4], "little")
            if off:
                if off % 4 or off < smooth_offset + n_layers * 4 or off + in_f * 4 > weights_offset:
                    raise ValueError("Invalid SmoothQuant scales.")
                smooth_scales = np.frombuffer(raw, dtype="<f4", count=in_f, offset=off).copy()
                if not np.all(np.isfinite(smooth_scales)) or np.any(smooth_scales <= 0):
                    raise ValueError("Invalid SmoothQuant scale values.")
        indices = residual_weights = residual_scales = None
        if version in (FORMAT_VERSION_V4, FORMAT_VERSION_V5):
            if residual_offset < layer_desc_offset + n_layers * LAYER_DESC_STRUCT.size or residual_offset + n_layers * RESIDUAL_DESC_STRUCT.size > weights_offset:
                raise ValueError("Invalid residual table offset.")
            k, idx_off, scale_off, weight_off = RESIDUAL_DESC_STRUCT.unpack_from(raw, residual_offset + idx * RESIDUAL_DESC_STRUCT.size)
            if k:
                row_bytes2 = (k + 3) // 4
                if k > in_f or idx_off % 4 or scale_off % 4 or idx_off < residual_offset + n_layers * RESIDUAL_DESC_STRUCT.size or idx_off + k * 4 > scale_off or scale_off + out_f * 4 > weight_off or weight_off + out_f * row_bytes2 > weights_offset:
                    raise ValueError("Invalid residual data range.")
                indices = np.frombuffer(raw, dtype="<u4", count=k, offset=idx_off).copy()
                if np.any(indices >= in_f) or np.any(indices[1:] <= indices[:-1]):
                    raise ValueError("Invalid residual indices.")
                residual_scales = np.frombuffer(raw, dtype="<f4", count=out_f, offset=scale_off).copy()
                residual_weights = np.frombuffer(raw, dtype=np.uint8, count=out_f * row_bytes2, offset=weight_off).reshape(out_f, row_bytes2).copy()

        layers.append(
            NodusLayerBinary(
                layer_id=idx,
                in_features=int(in_f),
                out_features=int(out_f),
                gamma=layer_gamma,
                hadamard_block_size=h_clean,
                packed_weights=packed,
                bias=layer_bias,
                group_size=layer_group_size,
                salient_indices=indices,
                residual_weights=residual_weights,
                residual_scales=residual_scales,
                smooth_scales=smooth_scales,
                is_col_major=is_col_major,
            )
        )

    tf_binary: NodusTransformerBinary | None = None
    if version == FORMAT_VERSION_V5 and tf_meta_offset != 0:
        (
            n_blocks,
            n_kv_heads,
            head_dim,
            tf_vocab,
            tf_dim,
            tf_hidden,
            rms_eps,
            rope_theta,
            tf_flags,
            blocks_off,
            final_norm_off,
            emb_sc_off,
            emb_dt_off,
            lm_sc_off,
            lm_dt_off,
            _res0,
        ) = TRANSFORMER_HEADER_STRUCT.unpack_from(raw, tf_meta_offset)

        blocks_bin: list[NodusBlockBinary] = []
        for b_idx in range(n_blocks):
            q_i, k_i, v_i, o_i, g_i, u_i, d_i, an_off, fn_off, d_cm = BLOCK_DESC_STRUCT.unpack_from(
                raw, blocks_off + b_idx * BLOCK_DESC_STRUCT.size
            )
            attn_norm = np.frombuffer(raw, dtype="<f4", count=tf_dim, offset=an_off).copy() if an_off else None
            ffn_norm = np.frombuffer(raw, dtype="<f4", count=tf_dim, offset=fn_off).copy() if fn_off else None
            blocks_bin.append(
                NodusBlockBinary(
                    q_proj=int(q_i),
                    k_proj=int(k_i),
                    v_proj=int(v_i),
                    o_proj=int(o_i),
                    gate_proj=int(g_i),
                    up_proj=int(u_i),
                    down_proj=int(d_i),
                    attn_norm=attn_norm,
                    ffn_norm=ffn_norm,
                    down_is_col_major=bool(d_cm),
                )
            )

        final_norm = np.frombuffer(raw, dtype="<f4", count=tf_dim, offset=final_norm_off).copy() if final_norm_off else None
        embed_scales = np.frombuffer(raw, dtype="<f4", count=tf_vocab, offset=emb_sc_off).copy() if emb_sc_off else None
        embed_i8 = (
            np.frombuffer(raw, dtype=np.int8, count=tf_vocab * tf_dim, offset=emb_dt_off)
            .reshape(tf_vocab, tf_dim)
            .copy()
            if emb_dt_off
            else None
        )
        lm_scales = np.frombuffer(raw, dtype="<f4", count=tf_vocab, offset=lm_sc_off).copy() if lm_sc_off else None
        lm_i8 = (
            np.frombuffer(raw, dtype=np.int8, count=tf_vocab * tf_dim, offset=lm_dt_off)
            .reshape(tf_vocab, tf_dim)
            .copy()
            if lm_dt_off
            else None
        )
        tf_binary = NodusTransformerBinary(
            n_blocks=int(n_blocks),
            n_kv_heads=int(n_kv_heads),
            head_dim=int(head_dim),
            vocab_size=int(tf_vocab),
            dim=int(tf_dim),
            hidden_dim=int(tf_hidden),
            rms_norm_eps=float(rms_eps),
            rope_theta=float(rope_theta),
            flags=int(tf_flags),
            blocks=blocks_bin,
            final_norm=final_norm,
            embed_i8=embed_i8,
            embed_scales=embed_scales,
            lm_head_i8=lm_i8,
            lm_head_scales=lm_scales,
        )

    return NodusBinaryModel(
        version=int(version),
        quant_mode=int(quant_mode),
        dim=int(dim),
        hidden_dim=int(hidden_dim),
        n_layers=int(n_layers),
        n_heads=int(n_heads),
        vocab_size=int(vocab_size),
        seq_len=int(seq_len),
        hadamard_block_size=int(hadamard_block_size),
        layers=layers,
        group_size=int(group_size_v3),
        transformer=tf_binary,
    )


class NodusSimulator:
    """
    .nodus ikili dosyasını C99 donanım motoruyla bit-düzeyinde eşdeğer biçimde çalıştıran simülatör.
    """

    def __init__(self, binary_model: NodusBinaryModel):
        self.model = binary_model

    @classmethod
    def from_file(cls, path: str | os.PathLike[str]) -> "NodusSimulator":
        return cls(load_nodus_binary(path))

    def forward_layer(self, layer_idx: int, x: np.ndarray) -> np.ndarray:
        layer = self.model.layers[layer_idx]
        x_f32 = np.asarray(x, dtype=np.float32).reshape(-1)
        if x_f32.size != layer.in_features:
            raise ValueError(
                f"Katman {layer_idx} giriş boyutu uyuşmuyor: alınan {x_f32.size}, beklenen {layer.in_features}"
            )
        if layer.smooth_scales is not None:
            x_f32 = (x_f32 / layer.smooth_scales).astype(np.float32)
        if layer.hadamard_block_size > 1:
            x_f32 = fwht_f32_hw(x_f32, layer.hadamard_block_size)
        x_q, scale_x = quantize_activation_int8_hw(x_f32)
        if layer.is_col_major:
            W_col = unpack_ternary_matrix(layer.packed_weights, layer.in_features, layer.out_features)
            W_row = W_col.T.astype(np.float32)
            x_deq = (x_q.astype(np.float32) * np.float32(scale_x)).astype(np.float32)
            gamma_arr = np.asarray(layer.gamma, dtype=np.float32)
            if layer.group_size > 0 and gamma_arr.ndim == 2:
                out = np.zeros(layer.out_features, dtype=np.float32)
                for g in range(gamma_arr.shape[1]):
                    c0 = g * layer.group_size
                    c1 = min(c0 + layer.group_size, layer.in_features)
                    out += (W_row[:, c0:c1] @ x_deq[c0:c1]) * gamma_arr[:, g]
            else:
                out = ((W_row @ x_deq) * gamma_arr.reshape(-1)).astype(np.float32)
        elif layer.group_size > 0 and isinstance(layer.gamma, np.ndarray) and layer.gamma.ndim == 2:
            out = matmul_158_grouped_reference(
                packed_weights=layer.packed_weights,
                x_q=x_q,
                gamma=layer.gamma,
                scale_x=scale_x,
                group_size=layer.group_size,
                in_features=layer.in_features,
                out_features=layer.out_features,
            )
        else:
            out = matmul_158_reference(
                packed_weights=layer.packed_weights,
                x_q=x_q,
                gamma=layer.gamma,
                scale_x=scale_x,
                in_features=layer.in_features,
                out_features=layer.out_features,
            )
        if layer.salient_indices is not None:
            x2, scale2 = quantize_activation_int8_hw(x_f32[layer.salient_indices])
            residual = matmul_158_reference(layer.residual_weights, x2, layer.residual_scales, scale2,
                                             in_features=layer.salient_indices.size, out_features=layer.out_features)
            out = (out + residual).astype(np.float32)
        if layer.bias is not None:
            out = (out + layer.bias).astype(np.float32)
        return out

    def forward_sequential(self, x: np.ndarray) -> np.ndarray:
        """Tüm doğrusal katmanları sırayla işletir (test ve doğrulama için)."""
        act = np.asarray(x, dtype=np.float32).reshape(-1)
        for idx in range(len(self.model.layers)):
            act = self.forward_layer(idx, act)
        return act


class NodusPagedTransformerSimulator:
    """
    v5 3-katmanlı (CPU <-> SRAM <-> Depolama) demand-paged + sparse FFN
    Transformer motorunun C99 ile eşdeğer Python referans simülatörü.
    """

    def __init__(self, binary_model: NodusBinaryModel, max_seq_len: int | None = None):
        if binary_model.transformer is None:
            raise ValueError("NodusPagedTransformerSimulator yalnızca v5 Transformer .nodus dosyalarını destekler.")
        self.model = binary_model
        self.tf = binary_model.transformer
        self.layer_sim = NodusSimulator(binary_model)
        self.max_seq_len = int(max_seq_len or binary_model.seq_len)
        self.kv_dim = self.tf.n_kv_heads * self.tf.head_dim
        self.k_cache_i8 = np.zeros((self.tf.n_blocks, self.max_seq_len, self.tf.n_kv_heads, self.tf.head_dim), dtype=np.int8)
        self.v_cache_i8 = np.zeros_like(self.k_cache_i8)
        self.k_cache_scales = np.zeros((self.tf.n_blocks, self.max_seq_len, self.tf.n_kv_heads), dtype=np.float32)
        self.v_cache_scales = np.zeros_like(self.k_cache_scales)

    @classmethod
    def from_file(cls, path: str | os.PathLike[str], max_seq_len: int | None = None) -> "NodusPagedTransformerSimulator":
        return cls(load_nodus_binary(path), max_seq_len=max_seq_len)

    def reset_cache(self) -> None:
        self.k_cache_i8.fill(0)
        self.v_cache_i8.fill(0)
        self.k_cache_scales.fill(0.0)
        self.v_cache_scales.fill(0.0)

    def _select_active(self, vals: np.ndarray, active_ratio: float, min_active: int, gate_thresh: float) -> np.ndarray:
        n = int(vals.size)
        if active_ratio >= 1.0 and gate_thresh <= 0.0:
            return np.arange(n, dtype=np.int32)
        target_k = int(round(n * active_ratio))
        target_k = max(min(min_active, n), min(target_k, n))
        abs_v = np.abs(vals).astype(np.float32)
        if gate_thresh > 0.0:
            above = np.flatnonzero(abs_v >= gate_thresh)
            if above.size >= min_active and above.size < target_k:
                return above.astype(np.int32)
        order = np.argsort(-abs_v, kind="stable")[:target_k]
        return np.sort(order).astype(np.int32)

    def forward_token(
        self,
        token_id: int,
        pos: int,
        ffn_active_ratio: float = 1.0,
        ffn_min_active: int = 16,
        ffn_gate_threshold: float = 0.0,
    ) -> tuple[np.ndarray, int, dict[str, int | float]]:
        tf = self.tf
        n_heads = max(1, self.model.n_heads)
        kv_mul = n_heads // tf.n_kv_heads
        inv_sqrt_d = np.float32(1.0 / np.sqrt(float(tf.head_dim)))

        if tf.embed_i8 is not None and tf.embed_scales is not None:
            x = (tf.embed_i8[token_id].astype(np.float32) * tf.embed_scales[token_id]).astype(np.float32)
        else:
            x = np.zeros(tf.dim, dtype=np.float32)

        ffn_total = 0
        ffn_exec = 0
        for b_idx, blk in enumerate(tf.blocks):
            xb = rmsnorm_f32_hw(x, blk.attn_norm, tf.rms_norm_eps)
            q = self.layer_sim.forward_layer(blk.q_proj, xb)
            k = self.layer_sim.forward_layer(blk.k_proj, xb)
            v = self.layer_sim.forward_layer(blk.v_proj, xb)

            q = rope_f32_hw(q, n_heads, tf.head_dim, pos, tf.rope_theta)
            k = rope_f32_hw(k, tf.n_kv_heads, tf.head_dim, pos, tf.rope_theta)
            v_heads = v.reshape(tf.n_kv_heads, tf.head_dim)

            for kv_h in range(tf.n_kv_heads):
                kq, ks = quantize_activation_int8_hw(k[kv_h])
                vq, vs = quantize_activation_int8_hw(v_heads[kv_h])
                self.k_cache_i8[b_idx, pos, kv_h] = kq
                self.v_cache_i8[b_idx, pos, kv_h] = vq
                self.k_cache_scales[b_idx, pos, kv_h] = ks
                self.v_cache_scales[b_idx, pos, kv_h] = vs

            attn_out = np.zeros((n_heads, tf.head_dim), dtype=np.float32)
            for h in range(n_heads):
                kh_idx = h // kv_mul
                kh_i8 = self.k_cache_i8[b_idx, : pos + 1, kh_idx].astype(np.float32)
                ks = self.k_cache_scales[b_idx, : pos + 1, kh_idx]
                scores = (kh_i8 @ q[h]) * (ks * inv_sqrt_d)
                probs = softmax_f32_hw(scores)
                vh_i8 = self.v_cache_i8[b_idx, : pos + 1, kh_idx].astype(np.float32)
                vs = self.v_cache_scales[b_idx, : pos + 1, kh_idx]
                attn_out[h] = ((probs * vs)[:, None] * vh_i8).sum(axis=0, dtype=np.float32)

            x = (x + self.layer_sim.forward_layer(blk.o_proj, attn_out.reshape(-1))).astype(np.float32)

            xb2 = rmsnorm_f32_hw(x, blk.ffn_norm, tf.rms_norm_eps)
            gate = self.layer_sim.forward_layer(blk.gate_proj, xb2)
            silu_gate = (gate / (np.float32(1.0) + np.exp(-gate))).astype(np.float32)
            active = self._select_active(silu_gate, ffn_active_ratio, ffn_min_active, ffn_gate_threshold)
            ffn_total += tf.hidden_dim
            ffn_exec += int(active.size)

            up_full = self.layer_sim.forward_layer(blk.up_proj, xb2)
            hb = np.zeros(tf.hidden_dim, dtype=np.float32)
            hb[active] = (silu_gate[active] * up_full[active]).astype(np.float32)

            down_layer = self.model.layers[blk.down_proj]
            if down_layer.is_col_major:
                W_col = unpack_ternary_matrix(down_layer.packed_weights, down_layer.in_features, down_layer.out_features)
                W_sel = W_col[active].astype(np.float32)  # (K, dim)
                gamma_arr = np.asarray(down_layer.gamma, dtype=np.float32)
                if down_layer.group_size > 0 and gamma_arr.ndim == 2:
                    ffn_out = np.zeros(tf.dim, dtype=np.float32)
                    g_sz = down_layer.group_size
                    for g in np.unique(active // g_sz):
                        mask = (active // g_sz) == g
                        sub_acc = hb[active[mask]] @ W_sel[mask]
                        ffn_out += sub_acc * gamma_arr[:, int(g)]
                else:
                    ffn_out = ((hb[active] @ W_sel) * gamma_arr.reshape(-1)).astype(np.float32)
                if down_layer.bias is not None:
                    ffn_out = (ffn_out + down_layer.bias).astype(np.float32)
            else:
                ffn_out = self.layer_sim.forward_layer(blk.down_proj, hb)
            x = (x + ffn_out).astype(np.float32)

        x_final = rmsnorm_f32_hw(x, tf.final_norm, tf.rms_norm_eps)
        if tf.lm_head_i8 is not None and tf.lm_head_scales is not None:
            logits = ((tf.lm_head_i8.astype(np.float32) @ x_final) * tf.lm_head_scales).astype(np.float32)
        else:
            logits = np.zeros(tf.vocab_size, dtype=np.float32)

        argmax_tok = int(np.argmax(logits)) if logits.size > 0 else 0
        stats = {
            "ffn_neurons_total": ffn_total,
            "ffn_neurons_executed": ffn_exec,
            "ffn_neurons_skipped": ffn_total - ffn_exec,
            "ffn_skip_pct": round(((ffn_total - ffn_exec) / float(max(1, ffn_total))) * 100.0, 2),
        }
        return logits, argmax_tok, stats
