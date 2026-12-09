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
    row_len = len(row)
    if row_len % 4 != 0:
        pad_len = 4 - (row_len % 4)
        row = np.pad(row, (0, pad_len), 'constant', constant_values=0)
        
    # TODO 2: Değerleri eşle: 0 -> 0, +1 -> 1, -1 -> 2
    row_mapped = np.where(row == 0, 0, np.where(row == 1, 1, 2)).astype(np.uint8)
    
    # TODO 3: 4'erli grupları bit kaydırma ile tek uint8 dizisine birleştir:
    #         w0 | (w1 << 2) | (w2 << 4) | (w3 << 6)
    packed = np.zeros(row_len // 4, dtype=np.uint8)
    for i in range(row_len // 4):
        packed[i] = (row_mapped[i * 4] | (row_mapped[i * 4 + 1] << 2) | (row_mapped[i * 4 + 2] << 4) | (row_mapped[i * 4 + 3] << 6))
    return packed

def export_nodus_binary(model_ir: ModelIR, out_path: str) -> None:
    """
    64-baytlık başlık, ölçek tablosu ve 32-bayt hizalı paketli ağırlıkları .nodus dosyasına yazar.
    """
    # TODO 1: struct.pack("<IHHIIIIII32s", ...) ile 64-baytlık header oluştur
    struct_format = "<IHHIIIIII32s"
    header_bytes = struct.pack(
        struct_format,
        MAGIC_NUMBER,
        FORMAT_VERSION,
        model_ir.dim,
        model_ir.hidden_dim,
        model_ir.n_layers,
        model_ir.n_heads,
        model_ir.vocab_size,
        model_ir.seq_len,
        0,  # reserved
        b'\x00' * 32  # reserved
    )
    # TODO 2: Tüm katmanların gamma ölçeklerini float32 dizisi olarak yaz
    scale_table = np.array([layer.weight.scale for layer in model_ir.layers], dtype=np.float32)
    # TODO 3: Paketlenmiş ağırlık bloklarını 32-bayt sınırına (alignment) sıfır dolgusuyla hizalayarak yaz
    with open(out_path, "wb") as f:
        f.write(header_bytes)
        f.write(scale_table.tobytes())
        for layer in model_ir.layers:
            packed_weights = pack_ternary_row(layer.weight.data.flatten())
            # 32-bayt hizalama
            padding_size = (32 - (len(packed_weights) % 32)) % 32
            f.write(packed_weights.tobytes())
            f.write(b'\x00' * padding_size)