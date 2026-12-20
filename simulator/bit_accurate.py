from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import numpy as np

from backend.bit_packer import (
    FORMAT_VERSION,
    FORMAT_VERSION_PER_ROW,
    HEADER_STRUCT,
    LAYER_DESC_STRUCT,
    MAGIC_NUMBER,
    SUPPORTED_FORMAT_VERSIONS,
)


@dataclass
class NodusLayerBinary:
    layer_id: int
    in_features: int
    out_features: int
    gamma: float | np.ndarray
    hadamard_block_size: int
    packed_weights: np.ndarray  # (out_features, row_bytes) uint8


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

    if version == FORMAT_VERSION_PER_ROW:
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
    for idx, (in_f, out_f, w_off, h_blk) in enumerate(raw_descs):
        row_bytes = (in_f + 3) // 4
        n_bytes = out_f * row_bytes
        start = weights_offset + w_off
        end = start + n_bytes
        if end > len(raw):
            raise ValueError(f"Katman {idx} ağırlık bloğu dosya sonunu aşıyor.")
        packed = np.frombuffer(raw[start:end], dtype=np.uint8).reshape(out_f, row_bytes).copy()
        if version == FORMAT_VERSION_PER_ROW:
            layer_gamma: float | np.ndarray = all_scales[scale_cursor : scale_cursor + out_f].astype(np.float32).copy()
            scale_cursor += out_f
        else:
            layer_gamma = float(all_scales[idx])
        layers.append(
            NodusLayerBinary(
                layer_id=idx,
                in_features=int(in_f),
                out_features=int(out_f),
                gamma=layer_gamma,
                hadamard_block_size=int(h_blk),
                packed_weights=packed,
            )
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
        if layer.hadamard_block_size > 1:
            x_f32 = fwht_f32_hw(x_f32, layer.hadamard_block_size)
        x_q, scale_x = quantize_activation_int8_hw(x_f32)
        return matmul_158_reference(
            packed_weights=layer.packed_weights,
            x_q=x_q,
            gamma=layer.gamma,
            scale_x=scale_x,
            in_features=layer.in_features,
            out_features=layer.out_features,
        )

    def forward_sequential(self, x: np.ndarray) -> np.ndarray:
        """Tüm doğrusal katmanları sırayla işletir (test ve doğrulama için)."""
        act = np.asarray(x, dtype=np.float32).reshape(-1)
        for idx in range(len(self.model.layers)):
            act = self.forward_layer(idx, act)
        return act
