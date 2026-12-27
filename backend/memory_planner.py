from __future__ import annotations

from frontend.ir import ModelIR


def _align4(n: int) -> int:
    return (n + 3) & ~3


def compute_arena_plan(model_ir: ModelIR, max_sram_bytes: int) -> dict:
    """
    malloc kullanmadan tüm aktivasyon tamponlarının tek bir statik tensor_arena dizisi
    içindeki 4-bayt hizalı başlangıç offset adreslerini hesaplar ve SRAM sınırını denetler.
    runtime_c/nodus_runtime.c::nodus_arena_init ile birebir aynı bellek düzenini üretir.
    """
    if max_sram_bytes <= 0:
        raise ValueError(f"max_sram_bytes pozitif olmalıdır, alınan: {max_sram_bytes}")

    max_act_dim = max(int(model_ir.dim), int(model_ir.hidden_dim))
    if model_ir.layers:
        max_act_dim = max(max_act_dim, max(max(l.in_features, l.out_features) for l in model_ir.layers))

    x_bytes = int(model_ir.dim) * 4           # float32 [dim]
    xb_bytes = int(model_ir.dim) * 4          # float32 [dim]
    hb_bytes = int(model_ir.hidden_dim) * 4   # float32 [hidden_dim]
    xq_bytes = _align4(int(model_ir.dim) * 1) # int8    [dim], 4-bayt hizalı
    logits_bytes = int(model_ir.vocab_size) * 4  # float32 [vocab_size]
    scratch_bytes = (max_act_dim * 4) + _align4(max_act_dim)

    total_bytes = x_bytes + xb_bytes + hb_bytes + xq_bytes + logits_bytes

    if total_bytes > max_sram_bytes:
        raise MemoryError(
            f"Statik tensor_arena SRAM sınırını aşıyor: gereken {total_bytes} bayt "
            f"> izin verilen {max_sram_bytes} bayt "
            f"(x={x_bytes}, xb={xb_bytes}, hb={hb_bytes}, xq={xq_bytes}, logits={logits_bytes})."
        )

    offset_x = 0
    offset_xb = offset_x + x_bytes
    offset_hb = offset_xb + xb_bytes
    offset_xq = offset_hb + hb_bytes
    offset_logits = offset_xq + xq_bytes

    return {
        "x": offset_x,
        "xb": offset_xb,
        "hb": offset_hb,
        "xq": offset_xq,
        "logits": offset_logits,
        "sizes": {
            "x": x_bytes,
            "xb": xb_bytes,
            "hb": hb_bytes,
            "xq": xq_bytes,
            "logits": logits_bytes,
        },
        "total_bytes": total_bytes,
        "scratch_bytes": scratch_bytes,
        "max_sram_bytes": int(max_sram_bytes),
        "utilization_pct": round((total_bytes / float(max_sram_bytes)) * 100.0, 2),
    }


def compute_paged_sram_plan(
    model_ir: ModelIR,
    max_sram_bytes: int,
    max_seq_len: int | None = None,
    weight_slab_bytes: int = 4096,
) -> dict:
    """
    ESP32 / MCU 3-katmanlı (CPU <-> SRAM <-> Depolama) talep-bazlı (demand-paged)
    Transformer çalıştırma motorunun statik SRAM planını hesaplar.
    runtime_c/nodus_runtime.c::nodus_paged_sram_bytes ile birebir eşleşir.

    Özellikler:
      - Ağırlıklar SRAM'de tutulmaz; tek bir yeniden kullanılabilir weight_slab üzerinden akıtılır.
      - Logit vektörü [vocab_size] SRAM'de ayrılmaz; lm_head parça parça (chunked) taranır.
      - KV-cache FP32 yerine satır-bazlı INT8 + float32 başlık ölçeğiyle 4x küçültülür.
    """
    if max_sram_bytes <= 0:
        raise ValueError(f"max_sram_bytes pozitif olmalıdır, alınan: {max_sram_bytes}")

    dim = int(model_ir.dim)
    hidden_dim = int(model_ir.hidden_dim)
    n_heads = max(1, int(model_ir.n_heads))
    head_dim = int(model_ir.head_dim) if model_ir.head_dim > 0 else (dim // n_heads)
    n_kv_heads = int(model_ir.n_kv_heads) if model_ir.n_kv_heads > 0 else n_heads
    kv_dim = n_kv_heads * head_dim
    n_blocks = max(1, len(model_ir.blocks))
    seq_cap = int(max_seq_len) if (max_seq_len is not None and max_seq_len > 0) else min(int(model_ir.seq_len), 128)
    max_d = max(dim, hidden_dim)

    min_slab = max(
        ((max_d + 3) // 4) + 64,
        dim * 4,  # RMSNorm / bias / grup ölçek tamponu için en az dim float32
    )
    slab_bytes = _align4(max(int(weight_slab_bytes), min_slab))

    # Aktivasyon + geçici tamponlar (float32 / int8 / uint16)
    x_bytes = dim * 4
    xb_bytes = dim * 4
    xb2_bytes = dim * 4
    q_bytes = (n_heads * head_dim) * 4
    k_bytes = kv_dim * 4
    v_bytes = kv_dim * 4
    hb_bytes = hidden_dim * 4
    active_idx_bytes = _align4(hidden_dim * 2)  # uint16_t aktif nöron indeksleri
    scratch_f32_bytes = max_d * 4
    scratch_i8_bytes = _align4(max_d)
    scores_bytes = seq_cap * 4

    # INT8 Kuantalanmış KV-Cache: K ve V için (n_blocks * seq_cap * kv_dim) int8
    # + (n_blocks * seq_cap * n_kv_heads) float32 ölçek
    kv_data_each = _align4(n_blocks * seq_cap * kv_dim)
    kv_scale_each = n_blocks * seq_cap * n_kv_heads * 4
    kv_total_bytes = 2 * (kv_data_each + kv_scale_each)

    # Katman dizini (NodusLayerIndex = 24B) + blok tanımlayıcıları (NodusBlockDesc = 40B)
    n_layers = max(1, len(model_ir.layers))
    meta_bytes = _align4(n_layers * 24) + _align4(n_blocks * 40)

    act_bytes = (
        x_bytes
        + xb_bytes
        + xb2_bytes
        + q_bytes
        + k_bytes
        + v_bytes
        + hb_bytes
        + active_idx_bytes
        + scratch_f32_bytes
        + scratch_i8_bytes
        + scores_bytes
    )
    total_bytes = meta_bytes + act_bytes + kv_total_bytes + slab_bytes

    if total_bytes > max_sram_bytes:
        raise MemoryError(
            f"Demand-paged Transformer SRAM planı sınırı aşıyor: gereken {total_bytes} bayt "
            f"> izin verilen {max_sram_bytes} bayt "
            f"(meta={meta_bytes}, activations={act_bytes}, int8_kv_cache={kv_total_bytes}, weight_slab={slab_bytes}, max_seq_len={seq_cap})."
        )

    return {
        "mode": "paged_streaming_v5",
        "max_seq_len": seq_cap,
        "weight_slab_bytes": slab_bytes,
        "meta_bytes": meta_bytes,
        "activations_bytes": act_bytes,
        "kv_cache_int8_bytes": kv_total_bytes,
        "total_bytes": total_bytes,
        "max_sram_bytes": int(max_sram_bytes),
        "utilization_pct": round((total_bytes / float(max_sram_bytes)) * 100.0, 2),
        "fits_esp32_320kb": total_bytes <= 327680,
    }
