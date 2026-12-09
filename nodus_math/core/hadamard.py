import numpy as np

def generate_hadamard(n: int) -> np.ndarray:
    """
    n x n boyutunda ortonormal Hadamard matrisi üretir (H @ H.T == I).
    n değeri 2'nin kuvveti olmalıdır.
    """
    # TODO 1: n değerinin 2'nin kuvveti olduğunu kontrol et (değilse ValueError fırlat)
    try:
        if n < 1 or (n & (n - 1)) != 0:
            raise ValueError("n değeri 2'nin kuvveti olmalıdır.")
    except ValueError as e:
        print(e)
        return np.array([])  # Boş bir dizi döndür
    
    # TODO 2: H = [[1.0]] taban matrisi ile başla, döngüyle Sylvester inşasını kur:
    #         [[H, H], [H, -H]]
    H = np.array([[1.0]]) #taban matrisi
    while H.shape[0] < n: 
        H = np.block([[H, H], [H, -H]])
        
    # TODO 3: Tüm matrisi 1 / sqrt(n) ile çarparak ortonormal hale getir ve döndür
    H *= 1 / np.sqrt(n) #orthonormal hale getirme
    return H

def apply_hadamard_rotation(W: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Aykırı değerleri (outliers) yaymak için W ve x vektörünü ortogonal döndürür.
    W: (out_features, in_features), x: (in_features,)
    """
    # TODO 1: in_features boyutuna göre generate_hadamard çağır
    H = generate_hadamard(x.shape[0])
    # TODO 2: W_rot = W @ H ve x_rot = H.T @ x işlemlerini hesapla
    W_rot = W @ H
    x_rot = H.T @ x
    # TODO 3: (W_rot, x_rot) ikilisini döndür
    return W_rot, x_rot