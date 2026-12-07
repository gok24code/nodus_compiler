import numpy as np

def unpack_byte(byte_val: int) -> tuple[int, int, int, int]:
    """
    Tek bir uint8 baytından 4 adet {-1, 0, +1} ağırlığını geri çözer.
    """
    # TODO: (byte_val >> shift) & 0x03 maskesiyle 4 parçayı ayır ve 0->0, 1->+1, 2->-1 döndür
    pass

def matmul_158_reference(packed_weights: np.ndarray, x_q: np.ndarray, gamma: float, scale_x: float) -> np.ndarray:
    """
    C99 donanım motoruyla birebir aynı tam sayı toplama/çıkarma mantığını işletir.
    """
    # TODO 1: Çarpma kullanmadan sadece +1 için ekle, -1 için çıkar, 0 için atla mantığıyla int32 toplam bul
    # TODO 2: Toplamı (gamma * scale_x) ile çarparak FP32 çıktı vektörünü döndür
    pass