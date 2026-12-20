from __future__ import annotations

import os
import struct
from pathlib import Path
import numpy as np

from frontend.ir import ModelIR

MAGIC_NUMBER = 0x4E4F4455  # "NODU"
FORMAT_VERSION = 1
FORMAT_VERSION_PER_ROW = 2
SUPPORTED_FORMAT_VERSIONS = (FORMAT_VERSION, FORMAT_VERSION_PER_ROW)

# 64-baytlık sabit başlık (runtime_c/nodus_runtime.h::NodusHeader ile birebir eşleşir)
HEADER_STRUCT = struct.Struct("<IHHIIIIIIIII20s")
LAYER_DESC_STRUCT = struct.Struct("<IIII")
ALIGNMENT_BYTES = 32

assert HEADER_STRUCT.size == 64
assert LAYER_DESC_STRUCT.size == 16


def _align_up(value: int, alignment: int) -> int:
    rem = value % alignment
    return value if rem == 0 else value + (alignment - rem)


def pack_ternary_row(row: np.ndarray) -> np.ndarray:
    """
    1D {-1, 0, +1} int8 dizisinin her 4 elemanını tek bir uint8 bayta sıkıştırır.
    Kodlama: 0 -> 0b00, +1 -> 0b01, -1 -> 0b10
    """
    arr = np.asarray(row, dtype=np.int8).reshape(-1)
    if arr.size == 0:
        return np.zeros(0, dtype=np.uint8)

    if not np.all((arr == -1) | (arr == 0) | (arr == 1)):
        raise ValueError("pack_ternary_row yalnızca {-1, 0, +1} değerlerini kabul eder.")

    rem = arr.size % 4
    if rem != 0:
        arr = np.pad(arr, (0, 4 - rem), mode="constant", constant_values=0)

    # Vektörize 2-bit eşleme: 0 -> 0, +1 -> 1, -1 -> 2
    mapped = np.zeros(arr.size, dtype=np.uint8)
    mapped[arr == 1] = 1
    mapped[arr == -1] = 2

    grouped = mapped.reshape(-1, 4)
    packed = (
        grouped[:, 0]
        | (grouped[:, 1] << 2)
        | (grouped[:, 2] << 4)
        | (grouped[:, 3] << 6)
    ).astype(np.uint8)
    return packed


def pack_ternary_matrix(W_q: np.ndarray) -> np.ndarray:
    """
    2D (out_features, in_features) ternary matrisini satır-bazlı 2-bit paketler.
    Her satır (in_features + 3) // 4 bayt kaplar (C99 nodus_matmul_158 ile birebir).
    Dönüş şekli: (out_features, row_bytes) uint8.
    """
    arr = np.asarray(W_q, dtype=np.int8)
    if arr.ndim != 2:
        raise ValueError(f"pack_ternary_matrix 2D matris bekler, alınan: {arr.shape}")

    out_features, in_features = arr.shape
    if not np.all((arr == -1) | (arr == 0) | (arr == 1)):
        raise ValueError("pack_ternary_matrix yalnızca {-1, 0, +1} değerlerini kabul eder.")

    rem = in_features % 4
    if rem != 0:
        arr = np.pad(arr, ((0, 0), (0, 4 - rem)), mode="constant", constant_values=0)

    mapped = np.zeros(arr.shape, dtype=np.uint8)
    mapped[arr == 1] = 1
    mapped[arr == -1] = 2

    row_bytes = arr.shape[1] // 4
    grouped = mapped.reshape(out_features, row_bytes, 4)
    packed = (
        grouped[:, :, 0]
        | (grouped[:, :, 1] << 2)
        | (grouped[:, :, 2] << 4)
        | (grouped[:, :, 3] << 6)
    ).astype(np.uint8)
    return np.ascontiguousarray(packed)


def export_nodus_binary(model_ir: ModelIR, out_path: str | os.PathLike[str]) -> dict[str, int | str]:
    """
    64-baytlık NodusHeader, float32 ölçek tablosu, 16-baytlık katman tanımlayıcıları ve
    32-bayt hizalı 2-bit paketli ağırlıkları .nodus ikili dosyasına yazar.

    Biçim sürümleri:
      - v1 (FORMAT_VERSION): Katman başına tek skaler float32 ölçek (per-tensor).
      - v2 (FORMAT_VERSION_PER_ROW): Katman başına out_features adet float32 ölçek (per-row).
    """
    n_layers = len(model_ir.layers)
    if n_layers == 0:
        raise ValueError("Dışa aktarılacak en az 1 katman bulunmalıdır.")

    use_per_row = any(np.asarray(layer.weight.scale).ndim > 0 for layer in model_ir.layers)
    format_version = FORMAT_VERSION_PER_ROW if use_per_row else FORMAT_VERSION

    scale_table_offset = HEADER_STRUCT.size
    if use_per_row:
        per_layer_scales: list[np.ndarray] = []
        for layer in model_ir.layers:
            W_q = np.asarray(layer.weight.data, dtype=np.int8)
            if W_q.ndim != 2:
                raise ValueError(f"Katman '{layer.weight.name}' 2D olmalıdır, alınan: {W_q.shape}")
            out_features = int(W_q.shape[0])
            raw_scale = np.asarray(layer.weight.scale, dtype="<f4")
            if raw_scale.ndim == 0:
                per_layer_scales.append(np.full(out_features, float(raw_scale), dtype="<f4"))
            else:
                flat_scale = raw_scale.reshape(-1)
                if flat_scale.size != out_features:
                    raise ValueError(
                        f"Katman '{layer.weight.name}' per-row ölçek uzunluğu ({flat_scale.size}) "
                        f"!= out_features ({out_features})."
                    )
                per_layer_scales.append(np.ascontiguousarray(flat_scale, dtype="<f4"))
        scale_table = np.concatenate(per_layer_scales).astype("<f4", copy=False)
    else:
        scale_table = np.array([float(layer.weight.scale) for layer in model_ir.layers], dtype="<f4")

    layer_desc_offset = scale_table_offset + scale_table.nbytes
    weights_offset = _align_up(layer_desc_offset + n_layers * LAYER_DESC_STRUCT.size, ALIGNMENT_BYTES)

    # Her katmanı satır-bazlı paketle ve 32-bayt sınırına hizala
    packed_blocks: list[bytes] = []
    layer_descs_bytes = bytearray()
    current_weight_offset = 0
    max_hadamard_block = 0

    for layer in model_ir.layers:
        W_q = np.asarray(layer.weight.data, dtype=np.int8)
        if W_q.ndim != 2:
            raise ValueError(f"Katman '{layer.weight.name}' 2D olmalıdır, alınan: {W_q.shape}")
        out_features, in_features = int(W_q.shape[0]), int(W_q.shape[1])
        packed_mat = pack_ternary_matrix(W_q)
        raw_bytes = packed_mat.tobytes()
        pad_len = (_align_up(len(raw_bytes), ALIGNMENT_BYTES) - len(raw_bytes))

        h_block = int(layer.hadamard_block_size)
        if h_block > max_hadamard_block:
            max_hadamard_block = h_block

        layer_descs_bytes.extend(
            LAYER_DESC_STRUCT.pack(
                in_features,
                out_features,
                current_weight_offset,
                h_block,
            )
        )
        packed_blocks.append(raw_bytes + (b"\x00" * pad_len))
        current_weight_offset += len(raw_bytes) + pad_len

    quant_mode = 2 if max_hadamard_block > 0 else int(model_ir.quant_mode or 1)
    header_bytes = HEADER_STRUCT.pack(
        MAGIC_NUMBER,
        format_version,
        quant_mode,
        int(model_ir.dim),
        int(model_ir.hidden_dim),
        n_layers,
        int(model_ir.n_heads),
        int(model_ir.vocab_size),
        int(model_ir.seq_len),
        max_hadamard_block,
        layer_desc_offset,
        weights_offset,
        b"\x00" * 20,
    )

    pre_weights_pad = weights_offset - (layer_desc_offset + len(layer_descs_bytes))

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("wb") as f:
        f.write(header_bytes)
        f.write(scale_table.tobytes())
        f.write(layer_descs_bytes)
        if pre_weights_pad > 0:
            f.write(b"\x00" * pre_weights_pad)
        for block in packed_blocks:
            f.write(block)

    total_size = weights_offset + current_weight_offset
    return {
        "total_bytes": total_size,
        "header_bytes": HEADER_STRUCT.size,
        "scale_table_bytes": scale_table.nbytes,
        "layer_desc_bytes": len(layer_descs_bytes),
        "weights_offset": weights_offset,
        "weights_bytes": current_weight_offset,
        "n_layers": n_layers,
        "format_version": format_version,
        "scale_mode": "per_row" if use_per_row else "per_tensor",
    }
