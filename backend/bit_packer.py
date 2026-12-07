import struct
import numpy as np
from ..frontend.ir import ModelIR

MAGIC_NUMBER = 0x4E4F4455  # "NODU"
FORMAT_VERSION = 1

def pack_ternary_row(row: np.ndarray) -> np.ndarray:
    """
    1D {-1, 0, +1} int8 dizisinin her 4 elemanını tek bir uint8 bayta sıkıştırır.
    Kodlama: 0 -> 0b00, +1 -> 0b01, -1 -> 0b10
    """
    # TODO 1: row uzunluğu 4'ün katı değilse sonuna 0 ekle (pad)
    # TODO 2: Değerleri eşle: 0 -> 0, +1 -> 1, -1 -> 2
    # TODO 3: 4'erli grupları bit kaydırma ile tek uint8 dizisine birleştir:
    #         w0 | (w1 << 2) | (w2 << 4) | (w3 << 6)
    pass

def export_nodus_binary(model_ir: ModelIR, out_path: str) -> None:
    """
    64-baytlık başlık, ölçek tablosu ve 32-bayt hizalı paketli ağırlıkları .nodus dosyasına yazar.
    """
    # TODO 1: struct.pack("<IHHIIIIII32s", ...) ile 64-baytlık header oluştur
    # TODO 2: Tüm katmanların gamma ölçeklerini float32 dizisi olarak yaz
    # TODO 3: Paketlenmiş ağırlık bloklarını 32-bayt sınırına (alignment) sıfır dolgusuyla hizalayarak yaz
    pass