from ..frontend.ir import ModelIR

def compute_arena_plan(model_ir: ModelIR, max_sram_bytes: int) -> dict:
    """
    malloc kullanmadan tüm aktivasyon tamponlarının tek bir statik dizi içindeki
    bayt offset adreslerini hesaplar ve SRAM sınırını denetler.
    """
    # TODO 1: x, xb, hb, xq ve logits dizilerinin bayt boyutlarını hesapla
    # TODO 2: Toplam gereken bayt > max_sram_bytes ise MemoryError fırlat
    # TODO 3: Her tamponun statik arena dizisi içindeki başlangıç offset'lerini dict olarak döndür
    pass