import numpy as np

def quantize_ternary_absmean(W: np.ndarray) -> tuple[np.ndarray, float]:
    """
    FP32 ağırlık matrisini {-1, 0, +1} (int8) ve AbsMean ölçeğine (gamma) çevirir.
    """
    # TODO 1: gamma = mean(|W|) + 1e-8 hesapla
    # TODO 2: W / gamma oranını [-1, 1] aralığına kırp (clip) ve en yakın tam sayıya yuvarla (round)
    # TODO 3: (W_q.astype(np.int8), float(gamma)) döndür
    pass

def quantize_activation_int8(x: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Giriş aktivasyon vektörünü dinamik AbsMax ile [-127, 127] INT8 aralığına ölçekler.
    """
    # TODO 1: max_val = max(|x|) + 1e-8 bul, scale_x = max_val / 127.0 hesapla
    # TODO 2: x / scale_x değerini yuvarlayıp [-127, 127] aralığına kırp
    # TODO 3: (x_q.astype(np.int8), float(scale_x)) döndür
    pass

def evaluate_cosine_similarity(y_ref: np.ndarray, y_approx: np.ndarray) -> float:
    """
    Orijinal FP32 çıktı ile kuantize çıktı arasındaki Kosinüs Benzerliğini ölçer.
    Hedef: > 0.95
    """
    # TODO: dot(y_ref, y_approx) / (norm(y_ref) * norm(y_approx)) hesapla
    pass