import numpy as np

def quantize_ternary_absmean(W: np.ndarray) -> tuple[np.ndarray, float]:
    """
    FP32 ağırlık matrisini {-1, 0, +1} (int8) ve AbsMean ölçeğine (gamma) çevirir.
    """
    # TODO 1: gamma = mean(|W|) + 1e-8 hesapla
    gamma = np.mean(np.abs(W)) + 1e-8
    # TODO 2: W / gamma oranını [-1, 1] aralığına kırp (clip) ve en yakın tam sayıya yuvarla (round)
    W_q = np.clip(W / gamma, -1, 1)
    W_q = np.round(W_q).astype(np.int8)
    # TODO 3: (W_q.astype(np.int8), float(gamma)) döndür
    return W_q, float(gamma)

def quantize_activation_int8(x: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Giriş aktivasyon vektörünü dinamik AbsMax ile [-127, 127] INT8 aralığına ölçekler.
    """
    # TODO 1: max_val = max(|x|) + 1e-8 bul, scale_x = max_val / 127.0 hesapla
    max_val = np.max(np.abs(x)) + 1e-8
    scale_x = max_val / 127.0 # 1.58496 bits for 8-bit quantization
    # TODO 2: x / scale_x değerini yuvarlayıp [-127, 127] aralığına kırp
    x_q = np.clip(np.round(x / scale_x), -127, 127)
    # TODO 3: (x_q.astype(np.int8), float(scale_x)) döndür
    return x_q.astype(np.int8), float(scale_x)

def evaluate_cosine_similarity(y_ref: np.ndarray, y_approx: np.ndarray) -> float:
    """
    Orijinal FP32 çıktı ile kuantize çıktı arasındaki Kosinüs Benzerliğini ölçer.
    Hedef: > 0.95
    """
    # TODO: dot(y_ref, y_approx) / (norm(y_ref) * norm(y_approx)) hesapla
    dot_product = np.dot(y_ref, y_approx)
    norm_ref = np.linalg.norm(y_ref)
    norm_approx = np.linalg.norm(y_approx)
    cosine_similarity = dot_product / (norm_ref * norm_approx)
    return float(cosine_similarity)
