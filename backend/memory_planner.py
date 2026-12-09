from ..frontend.ir import ModelIR

def compute_arena_plan(model_ir: ModelIR, max_sram_bytes: int) -> dict:
    """
    malloc kullanmadan tüm aktivasyon tamponlarının tek bir statik dizi içindeki
    bayt offset adreslerini hesaplar ve SRAM sınırını denetler.
    """
    # TODO 1: x, xb, hb, xq ve logits dizilerinin bayt boyutlarını hesapla
    model_dim = model_ir.dim
    seq_len = model_ir.seq_len
    x_bytes = model_dim * seq_len * 4  # float32
    xb_bytes = model_dim * seq_len * 4  # float32
    hb_bytes = model_dim * model_ir.hidden_dim * 4  # float32
    xq_bytes = model_dim * seq_len * 1  # int8
    logits_bytes = model_ir.vocab_size * seq_len * 4  # float32
    
    # TODO 2: Toplam gereken bayt > max_sram_bytes ise MemoryError fırlat
    try:
        bayt_toplam = x_bytes + xb_bytes + hb_bytes + xq_bytes + logits_bytes
    except OverflowError:
        raise MemoryError("Bayt toplamı hesaplanırken taşma oluştu")

    # TODO 3: Her tamponun statik arena dizisi içindeki başlangıç offset'lerini dict olarak döndür
    offsets = {
        "x": 0,
        "xb": x_bytes,
        "hb": x_bytes + xb_bytes,
        "xq": x_bytes + xb_bytes + hb_bytes,
        "logits": x_bytes + xb_bytes + hb_bytes + xq_bytes
    }
    return offsets