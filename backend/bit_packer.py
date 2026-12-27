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
FORMAT_VERSION_V5 = 5
SUPPORTED_FORMAT_VERSIONS = (
    FORMAT_VERSION,
    FORMAT_VERSION_PER_ROW,
    FORMAT_VERSION_V3,
    FORMAT_VERSION_V4,
    FORMAT_VERSION_V5,
)

# 64-baytlık sabit başlık (runtime_c/nodus_runtime.h::NodusHeader ile birebir eşleşir)
HEADER_STRUCT = struct.Struct("<IHHIIIIIIIII20s")
LAYER_DESC_STRUCT = struct.Struct("<IIII")
RESERVED_V3_STRUCT = struct.Struct("<5I")
RESIDUAL_DESC_STRUCT = struct.Struct("<4I")
# v5 Transformer streaming meta yapıları (runtime_c/nodus_runtime.h ile birebir)
TRANSFORMER_HEADER_STRUCT = struct.Struct("<IIIIIIffIIIIIIII")
BLOCK_DESC_STRUCT = struct.Struct("<10I")
ALIGNMENT_BYTES = 32

TF_FLAG_TIED_EMBED = 1 << 0
TF_FLAG_EMBED_INT8 = 1 << 1
TF_FLAG_LM_HEAD_INT8 = 1 << 2
TF_FLAG_SPARSE_DOWN_COLMAJOR = 1 << 3

LAYER_FLAG_HAS_BIAS = 1 << 16
LAYER_FLAG_COL_MAJOR = 1 << 17

assert HEADER_STRUCT.size == 64
assert LAYER_DESC_STRUCT.size == 16
assert TRANSFORMER_HEADER_STRUCT.size == 64
assert BLOCK_DESC_STRUCT.size == 40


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


def quantize_rows_int8(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    2D FP32 matrisini (rows, cols) satır-bazlı simetrik INT8 ([-127, 127])
    ve float32 ölçek vektörüne sıkıştırır (embed_tokens / lm_head için).
    """
    arr = np.asarray(mat, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"quantize_rows_int8 2D matris bekler, alınan: {arr.shape}")
    max_abs = np.max(np.abs(arr), axis=1)
    scales = np.where(max_abs > 0.0, max_abs / 127.0, 0.0).astype("<f4")
    inv_scales = np.where(scales > 0.0, 1.0 / scales, 0.0).astype(np.float32)
    q = np.rint(arr * inv_scales[:, None])
    q = np.clip(q, -127.0, 127.0).astype(np.int8)
    return np.ascontiguousarray(q), np.ascontiguousarray(scales)


def export_nodus_binary(
    model_ir: ModelIR,
    out_path: str | os.PathLike[str],
    sparse_down_col_major: bool = True,
) -> dict[str, int | str]:
    """
    64-baytlık NodusHeader, float32 ölçek tablosu, 16-baytlık katman tanımlayıcıları ve
    32-bayt hizalı 2-bit paketli ağırlıkları .nodus ikili dosyasına yazar.

    Biçim sürümleri:
      - v1: Katman başına tek skaler float32 ölçek (per-tensor).
      - v2: Katman başına out_features adet float32 ölçek (per-row).
      - v3: Grup-bazlı ölçek + opsiyonel bias.
      - v4: v3 + opsiyonel sparse salient residual düzlemi + SmoothQuant.
      - v5: v4 + tam Transformer akış meta bölümü (bloklar, RMSNorm, INT8 embed/lm_head,
            sütun-sıralı sparse down_proj).
    """
    n_layers = len(model_ir.layers)
    if n_layers == 0:
        raise ValueError("Dışa aktarılacak en az 1 katman bulunmalıdır.")

    use_v5 = bool(model_ir.is_transformer)
    use_v4 = use_v5 or any(layer.salient_indices is not None or layer.smooth_scales is not None for layer in model_ir.layers)
    use_v3 = use_v4 or any(
        getattr(layer, "group_size", 0) > 0
        or np.asarray(layer.weight.scale).ndim == 2
        or layer.bias is not None
        for layer in model_ir.layers
    )
    use_per_row = (not use_v3) and any(np.asarray(layer.weight.scale).ndim > 0 for layer in model_ir.layers)
    format_version = (
        FORMAT_VERSION_V5
        if use_v5
        else (
            FORMAT_VERSION_V4
            if use_v4
            else (FORMAT_VERSION_V3 if use_v3 else (FORMAT_VERSION_PER_ROW if use_per_row else FORMAT_VERSION))
        )
    )

    down_proj_ids: set[int] = set()
    if use_v5 and sparse_down_col_major:
        for blk in model_ir.blocks:
            down_layer = model_ir.layers[blk.down_proj]
            if int(down_layer.hadamard_block_size) <= 1 and down_layer.salient_indices is None:
                down_proj_ids.add(int(blk.down_proj))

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

    for idx, layer in enumerate(model_ir.layers):
        W_q = np.asarray(layer.weight.data, dtype=np.int8)
        if W_q.ndim != 2:
            raise ValueError(f"Katman '{layer.weight.name}' 2D olmalıdır, alınan: {W_q.shape}")
        out_features, in_features = int(W_q.shape[0]), int(W_q.shape[1])
        is_col_major = idx in down_proj_ids
        packed_mat = pack_ternary_matrix(W_q.T) if is_col_major else pack_ternary_matrix(W_q)
        raw_bytes = packed_mat.tobytes()
        pad_len = (_align_up(len(raw_bytes), ALIGNMENT_BYTES) - len(raw_bytes))

        h_block = int(layer.hadamard_block_size)
        if h_block > max_hadamard_block:
            max_hadamard_block = h_block
        desc_h_field = (
            (h_block & 0xFFFF)
            | (LAYER_FLAG_HAS_BIAS if (use_v3 and layer.bias is not None) else 0)
            | (LAYER_FLAG_COL_MAJOR if is_col_major else 0)
        )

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

    # v5 Transformer akış bölümü (ağırlık bloğunun hemen ardından 32-bayt hizalı)
    tf_meta_offset = 0
    tf_blob = bytearray()
    if use_v5:
        tf_meta_offset = _align_up(weights_offset + current_weight_offset, ALIGNMENT_BYTES)
        tf_blob.extend(bytes(TRANSFORMER_HEADER_STRUCT.size))

        n_blocks = len(model_ir.blocks)
        blocks_rel = len(tf_blob)
        blocks_offset = tf_meta_offset + blocks_rel
        tf_blob.extend(bytes(n_blocks * BLOCK_DESC_STRUCT.size))

        # Blok RMSNorm ağırlıkları (float32[dim])
        block_norm_offsets: list[tuple[int, int]] = []
        for blk in model_ir.blocks:
            attn_off = 0
            if blk.input_layernorm is not None:
                tf_blob.extend(bytes((-len(tf_blob)) % 4))
                attn_off = tf_meta_offset + len(tf_blob)
                tf_blob.extend(np.ascontiguousarray(blk.input_layernorm.data, dtype="<f4").tobytes())
            ffn_off = 0
            if blk.post_attention_layernorm is not None:
                tf_blob.extend(bytes((-len(tf_blob)) % 4))
                ffn_off = tf_meta_offset + len(tf_blob)
                tf_blob.extend(np.ascontiguousarray(blk.post_attention_layernorm.data, dtype="<f4").tobytes())
            block_norm_offsets.append((attn_off, ffn_off))

        for b_idx, blk in enumerate(model_ir.blocks):
            attn_off, ffn_off = block_norm_offsets[b_idx]
            BLOCK_DESC_STRUCT.pack_into(
                tf_blob,
                blocks_rel + b_idx * BLOCK_DESC_STRUCT.size,
                int(blk.q_proj),
                int(blk.k_proj),
                int(blk.v_proj),
                int(blk.o_proj),
                int(blk.gate_proj),
                int(blk.up_proj),
                int(blk.down_proj),
                int(attn_off),
                int(ffn_off),
                1 if int(blk.down_proj) in down_proj_ids else 0,
            )

        final_norm_offset = 0
        if model_ir.final_norm is not None:
            tf_blob.extend(bytes((-len(tf_blob)) % 4))
            final_norm_offset = tf_meta_offset + len(tf_blob)
            tf_blob.extend(np.ascontiguousarray(model_ir.final_norm.data, dtype="<f4").tobytes())

        tf_flags = 0
        if down_proj_ids:
            tf_flags |= TF_FLAG_SPARSE_DOWN_COLMAJOR

        embed_scales_offset = 0
        embed_data_offset = 0
        if model_ir.embed_tokens is not None:
            emb_q, emb_s = quantize_rows_int8(model_ir.embed_tokens.data)
            tf_blob.extend(bytes((-len(tf_blob)) % 4))
            embed_scales_offset = tf_meta_offset + len(tf_blob)
            tf_blob.extend(emb_s.tobytes())
            tf_blob.extend(bytes((-len(tf_blob)) % ALIGNMENT_BYTES))
            embed_data_offset = tf_meta_offset + len(tf_blob)
            tf_blob.extend(emb_q.tobytes())
            tf_flags |= TF_FLAG_EMBED_INT8

        lm_scales_offset = 0
        lm_data_offset = 0
        tied = bool(model_ir.tie_word_embeddings) or (model_ir.lm_head is None and model_ir.embed_tokens is not None)
        if tied and embed_data_offset != 0:
            tf_flags |= TF_FLAG_TIED_EMBED | TF_FLAG_LM_HEAD_INT8
            lm_scales_offset = embed_scales_offset
            lm_data_offset = embed_data_offset
        elif model_ir.lm_head is not None:
            lm_q, lm_s = quantize_rows_int8(model_ir.lm_head.data)
            tf_blob.extend(bytes((-len(tf_blob)) % 4))
            lm_scales_offset = tf_meta_offset + len(tf_blob)
            tf_blob.extend(lm_s.tobytes())
            tf_blob.extend(bytes((-len(tf_blob)) % ALIGNMENT_BYTES))
            lm_data_offset = tf_meta_offset + len(tf_blob)
            tf_blob.extend(lm_q.tobytes())
            tf_flags |= TF_FLAG_LM_HEAD_INT8

        n_heads_eff = max(1, int(model_ir.n_heads))
        head_dim_eff = int(model_ir.head_dim) if model_ir.head_dim > 0 else (int(model_ir.dim) // n_heads_eff)
        n_kv_eff = int(model_ir.n_kv_heads) if model_ir.n_kv_heads > 0 else n_heads_eff

        TRANSFORMER_HEADER_STRUCT.pack_into(
            tf_blob,
            0,
            n_blocks,
            n_kv_eff,
            head_dim_eff,
            int(model_ir.vocab_size),
            int(model_ir.dim),
            int(model_ir.hidden_dim),
            float(model_ir.rms_norm_eps),
            float(model_ir.rope_theta),
            int(tf_flags),
            int(blocks_offset),
            int(final_norm_offset),
            int(embed_scales_offset),
            int(embed_data_offset),
            int(lm_scales_offset),
            int(lm_data_offset),
            0,
        )

    quant_mode = 5 if use_v5 else (4 if use_v4 else (3 if use_v3 else (2 if max_hadamard_block > 0 else int(model_ir.quant_mode or 1))))
    reserved_bytes = (
        RESERVED_V3_STRUCT.pack(group_size_v3, bias_offset, residual_offset, smooth_offset, tf_meta_offset)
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
        if use_v5:
            pad_to_tf = tf_meta_offset - f.tell()
            if pad_to_tf > 0:
                f.write(b"\x00" * pad_to_tf)
            f.write(tf_blob)

    total_size = (tf_meta_offset + len(tf_blob)) if use_v5 else (weights_offset + current_weight_offset)
    return {
        "total_bytes": total_size,
        "header_bytes": HEADER_STRUCT.size,
        "scale_table_bytes": scale_table.nbytes,
        "bias_table_bytes": bias_table.nbytes,
        "residual_bytes": len(residual_data),
        "layer_desc_bytes": len(layer_descs_bytes),
        "weights_offset": weights_offset,
        "weights_bytes": current_weight_offset,
        "transformer_meta_offset": tf_meta_offset,
        "transformer_meta_bytes": len(tf_blob),
        "n_layers": n_layers,
        "format_version": format_version,
        "group_size": group_size_v3,
        "scale_mode": "per_group" if group_size_v3 > 0 else ("per_row" if (use_v3 or use_per_row) else "per_tensor"),
    }
