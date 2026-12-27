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
