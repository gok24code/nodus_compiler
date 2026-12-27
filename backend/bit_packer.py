from __future__ import annotations

import os
import struct
from pathlib import Path
import numpy as np

from frontend.ir import ModelIR

MAGIC_NUMBER = 0x4E4F4455  # "NODU"
FORMAT_VERSION = 1
FORMAT_VERSION_PER_ROW = 2
FORMAT_VERSION_V3 = 3
FORMAT_VERSION_V4 = 4
SUPPORTED_FORMAT_VERSIONS = (FORMAT_VERSION, FORMAT_VERSION_PER_ROW, FORMAT_VERSION_V3, FORMAT_VERSION_V4)

# 64-baytlık sabit başlık (runtime_c/nodus_runtime.h::NodusHeader ile birebir eşleşir)
HEADER_STRUCT = struct.Struct("<IHHIIIIIIIII20s")
LAYER_DESC_STRUCT = struct.Struct("<IIII")
RESERVED_V3_STRUCT = struct.Struct("<5I")
RESIDUAL_DESC_STRUCT = struct.Struct("<4I")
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

    use_v4 = any(layer.salient_indices is not None or layer.smooth_scales is not None for layer in model_ir.layers)
    use_v3 = use_v4 or any(
        getattr(layer, "group_size", 0) > 0
        or np.asarray(layer.weight.scale).ndim == 2
        or layer.bias is not None
        for layer in model_ir.layers
    )
    use_per_row = (not use_v3) and any(np.asarray(layer.weight.scale).ndim > 0 for layer in model_ir.layers)
    format_version = FORMAT_VERSION_V4 if use_v4 else (FORMAT_VERSION_V3 if use_v3 else (FORMAT_VERSION_PER_ROW if use_per_row else FORMAT_VERSION))

    group_size_v3 = 0
    if use_v3:
        g_candidates = [int(getattr(layer, "group_size", 0)) for layer in model_ir.layers if int(getattr(layer, "group_size", 0)) > 0]
        if g_candidates:
            if len(set(g_candidates)) != 1:
                raise ValueError(f"v3 ikili biçimde tüm gruplu katmanlar aynı group_size kullanmalıdır: {set(g_candidates)}")
            group_size_v3 = g_candidates[0]
        else:
            # 2D ölçek verilip group_size verilmemişse sütun sayısından çıkar
            for layer in model_ir.layers:
                sc = np.asarray(layer.weight.scale)
                if sc.ndim == 2 and sc.shape[1] > 1:
                    group_size_v3 = (int(layer.in_features) + sc.shape[1] - 1) // sc.shape[1]
                    break

    scale_table_offset = HEADER_STRUCT.size
    if use_v3:
        per_layer_scales_v3: list[np.ndarray] = []
        for layer in model_ir.layers:
            W_q = np.asarray(layer.weight.data, dtype=np.int8)
            if W_q.ndim != 2:
                raise ValueError(f"Katman '{layer.weight.name}' 2D olmalıdır, alınan: {W_q.shape}")
            out_features, in_features = int(W_q.shape[0]), int(W_q.shape[1])
            n_groups = ((in_features + group_size_v3 - 1) // group_size_v3) if group_size_v3 > 0 else 1
            raw_scale = np.asarray(layer.weight.scale, dtype="<f4")
            if raw_scale.ndim == 0:
                mat_s = np.full((out_features, n_groups), float(raw_scale), dtype="<f4")
            elif raw_scale.ndim == 1:
                if raw_scale.size != out_features:
                    raise ValueError(f"Katman '{layer.weight.name}' ölçek uzunluğu ({raw_scale.size}) != {out_features}")
                mat_s = np.repeat(raw_scale[:, None], n_groups, axis=1).astype("<f4", copy=False)
            elif raw_scale.ndim == 2:
                if raw_scale.shape != (out_features, n_groups):
                    raise ValueError(
                        f"Katman '{layer.weight.name}' grup ölçek şekli {raw_scale.shape} != beklenen ({out_features}, {n_groups})"
                    )
                mat_s = np.ascontiguousarray(raw_scale, dtype="<f4")
            else:
                raise ValueError(f"Desteklenmeyen ölçek boyutu: {raw_scale.ndim}")
            per_layer_scales_v3.append(mat_s.reshape(-1))
        scale_table = np.concatenate(per_layer_scales_v3).astype("<f4", copy=False)
    elif use_per_row:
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
    after_desc_offset = layer_desc_offset + n_layers * LAYER_DESC_STRUCT.size

    bias_chunks: list[np.ndarray] = []
    if use_v3:
        for layer in model_ir.layers:
            if layer.bias is not None:
                b_arr = np.asarray(layer.bias.data, dtype="<f4").reshape(-1)
                if b_arr.size != int(layer.out_features):
                    raise ValueError(
                        f"Katman '{layer.weight.name}' bias uzunluğu ({b_arr.size}) != out_features ({layer.out_features})"
                    )
                bias_chunks.append(np.ascontiguousarray(b_arr, dtype="<f4"))

    bias_table = np.concatenate(bias_chunks).astype("<f4", copy=False) if bias_chunks else np.zeros(0, dtype="<f4")
    bias_offset = _align_up(after_desc_offset, 4) if bias_chunks else 0
    data_end = (bias_offset + bias_table.nbytes) if bias_chunks else after_desc_offset
    residual_offset = _align_up(data_end, 4) if use_v4 else 0
    residual_data = bytearray()
    smooth_offset = 0
    if use_v4:
        # Per-layer records contain count and absolute offsets to indices, scales and packed weights.
        residual_data.extend(bytes(n_layers * RESIDUAL_DESC_STRUCT.size))
        for idx, layer in enumerate(model_ir.layers):
            parts = (layer.salient_indices, layer.residual_weights, layer.residual_scales)
            if all(part is None for part in parts):
                continue
            if any(part is None for part in parts):
                raise ValueError("Residual indices, weights and scales must be provided together.")
            indices = np.asarray(layer.salient_indices)
            weights = np.asarray(layer.residual_weights)
            scales = np.asarray(layer.residual_scales, dtype="<f4")
            k = indices.size
            if (indices.ndim != 1 or indices.dtype.kind not in "iu" or k == 0
                    or np.any(indices < 0) or np.any(indices >= layer.in_features)
                    or np.any(indices[1:] <= indices[:-1])):
                raise ValueError("Residual indices must be sorted, unique and within the input dimension.")
            if weights.shape != (layer.out_features, k) or scales.shape != (layer.out_features,):
                raise ValueError("Invalid residual weight or scale shape.")
            if not np.all(np.isfinite(scales)):
                raise ValueError("Residual scales must be finite.")
            index_off = residual_offset + len(residual_data)
            residual_data.extend(indices.astype("<u4").tobytes())
            scale_off = residual_offset + len(residual_data)
            residual_data.extend(scales.tobytes())
            weight_off = residual_offset + len(residual_data)
            residual_data.extend(pack_ternary_matrix(weights).tobytes())
            residual_data.extend(bytes((-len(residual_data)) % 4))
            RESIDUAL_DESC_STRUCT.pack_into(residual_data, idx * RESIDUAL_DESC_STRUCT.size,
                                           k, index_off, scale_off, weight_off)
    if use_v4 and any(layer.smooth_scales is not None for layer in model_ir.layers):
        smooth_offset = residual_offset + len(residual_data)
        table_start = len(residual_data)
        residual_data.extend(bytes(4 * n_layers))
        for idx, layer in enumerate(model_ir.layers):
            if layer.smooth_scales is None:
                continue
            scales = np.asarray(layer.smooth_scales, dtype="<f4")
            if scales.shape != (layer.in_features,) or not np.all(np.isfinite(scales)) or np.any(scales <= 0):
                raise ValueError("Invalid SmoothQuant scales.")
            struct.pack_into("<I", residual_data, table_start + idx * 4, residual_offset + len(residual_data))
            residual_data.extend(scales.tobytes())
    weights_offset = _align_up(residual_offset + len(residual_data) if use_v4 else data_end, ALIGNMENT_BYTES)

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
        desc_h_field = (h_block & 0xFFFF) | ((1 << 16) if (use_v3 and layer.bias is not None) else 0)

        layer_descs_bytes.extend(
            LAYER_DESC_STRUCT.pack(
                in_features,
                out_features,
                current_weight_offset,
                desc_h_field,
            )
        )
        packed_blocks.append(raw_bytes + (b"\x00" * pad_len))
        current_weight_offset += len(raw_bytes) + pad_len

    quant_mode = 4 if use_v4 else (3 if use_v3 else (2 if max_hadamard_block > 0 else int(model_ir.quant_mode or 1)))
    reserved_bytes = (
        RESERVED_V3_STRUCT.pack(group_size_v3, bias_offset, residual_offset, smooth_offset, 0)
        if use_v3
        else (b"\x00" * 20)
    )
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
        reserved_bytes,
    )

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("wb") as f:
        f.write(header_bytes)
        f.write(scale_table.tobytes())
        f.write(layer_descs_bytes)
        if bias_chunks:
            pad_to_bias = bias_offset - after_desc_offset
            if pad_to_bias > 0:
                f.write(b"\x00" * pad_to_bias)
            f.write(bias_table.tobytes())
            pre_weights_pad = weights_offset - (bias_offset + bias_table.nbytes)
        else:
            pre_weights_pad = weights_offset - after_desc_offset
        if use_v4:
            f.write(bytes(residual_offset - f.tell()))
            f.write(residual_data)
            pre_weights_pad = weights_offset - f.tell()
        if pre_weights_pad > 0:
            f.write(b"\x00" * pre_weights_pad)
        for block in packed_blocks:
            f.write(block)

    total_size = weights_offset + current_weight_offset
    return {
        "total_bytes": total_size,
        "header_bytes": HEADER_STRUCT.size,
        "scale_table_bytes": scale_table.nbytes,
        "bias_table_bytes": bias_table.nbytes,
        "residual_bytes": len(residual_data),
        "layer_desc_bytes": len(layer_descs_bytes),
        "weights_offset": weights_offset,
        "weights_bytes": current_weight_offset,
        "n_layers": n_layers,
        "format_version": format_version,
        "group_size": group_size_v3,
        "scale_mode": "per_group" if group_size_v3 > 0 else ("per_row" if (use_v3 or use_per_row) else "per_tensor"),
    }
