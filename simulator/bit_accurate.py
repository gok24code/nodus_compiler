import numpy as np

def unpack_byte(byte_val: int) -> tuple[int, int, int, int]:
    """
    Tek bir uint8 baytından 4 adet {-1, 0, +1} ağırlığını geri çözer.
    """
    # TODO: (byte_val >> shift) & 0x03 maskesiyle 4 parçayı ayır ve 0->0, 1->+1, 2->-1 döndür
    parts = []
    for shift in range(0, 8, 2):
        part = (byte_val >> shift) & 0x03
        if part == 0:
            parts.append(0)
        elif part == 1:
            parts.append(1)
        elif part == 2:
            parts.append(-1)
        else:
            raise ValueError("Invalid packed value")
    return tuple(parts)

def matmul_158_reference(packed_weights: np.ndarray, x_q: np.ndarray, gamma: float, scale_x: float) -> np.ndarray:
    """
    C99 donanım motoruyla birebir aynı tam sayı toplama/çıkarma mantığını işletir.
    """
    # TODO 1: Çarpma kullanmadan sadece +1 için ekle, -1 için çıkar, 0 için atla mantığıyla int32 toplam bul
    out_features = packed_weights.shape[0] * 4  # Her byte 4 ağırlık içerir
    y_int32 = np.zeros(out_features, dtype=np.int32)
    for i in range(packed_weights.shape[0]):
        byte_val = packed_weights[i]
        w_parts = unpack_byte(byte_val)
        for j, w in enumerate(w_parts):
            if w == 1:
                y_int32[i * 4 + j] += x_q[i * 4 + j]
            elif w == -1:
                y_int32[i * 4 + j] -= x_q[i * 4 + j]
            # w == 0 için hiçbir şey yapma
            
    # TODO 2: Toplamı (gamma * scale_x) ile çarparak FP32 çıktı vektörünü döndür
    return y_int32 * gamma * scale_x