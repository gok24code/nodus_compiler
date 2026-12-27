from dataclasses import dataclass
import numpy as np

from .hadamard import fwht_1d, is_power_of_two, largest_power_of_two_divisor


@dataclass
class QuantizationMetrics:
    cosine_similarity: float
    mse: float
    snr_db: float
    sparsity: float


@dataclass
class QuantizationResult:
    W_q: np.ndarray
    gamma: float | np.ndarray
    metrics: QuantizationMetrics


@dataclass
class RehabilitationResult:
    W_q: np.ndarray
    gamma: float | np.ndarray
    hadamard_block_size: int
    smooth_scales: np.ndarray | None
    baseline_metrics: QuantizationMetrics
    rehabilitated_metrics: QuantizationMetrics
    group_size: int = 0
    salient_ratio: float = 0.0
    salient_indices: np.ndarray | None = None
    W_q2: np.ndarray | None = None
    gamma2: np.ndarray | None = None


def quantize_ternary_absmean(
    W: np.ndarray,
    per_row: bool = False,
) -> tuple[np.ndarray, float | np.ndarray]:
    """
    FP32/FP64 ağırlık matrisini {-1, 0, +1} (int8) ve AbsMean ölçeğine (gamma) çevirir.
    per_row=True ise her çıkış kanalı (satır) için ayrı ölçek vektörü üretir.
    """
    W_f = np.asarray(W, dtype=np.float64)
    if per_row and W_f.ndim == 2:
        mean_abs = np.mean(np.abs(W_f), axis=1)
        gamma = np.where(mean_abs >= 1e-12, mean_abs + 1e-8, 1.0)
        W_q = np.clip(np.round(W_f / gamma[:, None]), -1.0, 1.0).astype(np.int8)
        W_q[mean_abs < 1e-12] = 0
        return W_q, gamma.astype(np.float64)

    mean_abs = float(np.mean(np.abs(W_f)))
    if mean_abs < 1e-12:
        return np.zeros(W_f.shape, dtype=np.int8), 1.0

    gamma = mean_abs + 1e-8
    W_q = np.clip(np.round(W_f / gamma), -1.0, 1.0).astype(np.int8)
    return W_q, float(gamma)


def quantize_activation_int8(x: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Giriş aktivasyon vektörünü veya yığınını dinamik AbsMax ile [-127, 127] INT8 aralığına ölçekler.
    """
    x_f = np.asarray(x, dtype=np.float64)
    max_val = float(np.max(np.abs(x_f))) + 1e-8
    scale_x = max_val / 127.0
    x_q = np.clip(np.round(x_f / scale_x), -127.0, 127.0).astype(np.int8)
    return x_q, float(scale_x)


def evaluate_cosine_similarity(y_ref: np.ndarray, y_approx: np.ndarray) -> float:
    """
    Orijinal FP32 çıktı ile kuantize çıktı arasındaki Kosinüs Benzerliğini ölçer.
    1D vektör veya 2D (num_samples, out_features) matris kabul eder.
    """
    ref = np.asarray(y_ref, dtype=np.float64)
    approx = np.asarray(y_approx, dtype=np.float64)

    if ref.shape != approx.shape:
        raise ValueError(f"Şekiller eşleşmiyor: {ref.shape} vs {approx.shape}")

    if ref.ndim == 1:
        norm_ref = float(np.linalg.norm(ref))
        norm_approx = float(np.linalg.norm(approx))
        if norm_ref < 1e-12 and norm_approx < 1e-12:
            return 1.0
        if norm_ref < 1e-12 or norm_approx < 1e-12:
            return 0.0
        return float(np.dot(ref, approx) / (norm_ref * norm_approx))

    ref_2d = ref.reshape(-1, ref.shape[-1])
    approx_2d = approx.reshape(-1, approx.shape[-1]) # reference ve approximity vektör uzayının aynı olması gerekiyor.
    dots = np.sum(ref_2d * approx_2d, axis=-1)
    norms_ref = np.linalg.norm(ref_2d, axis=-1)
    norms_approx = np.linalg.norm(approx_2d, axis=-1)
    denom = norms_ref * norms_approx

    sims = np.where(
        denom > 1e-12,
        dots / np.where(denom > 1e-12, denom, 1.0),
        np.where((norms_ref < 1e-12) & (norms_approx < 1e-12), 1.0, 0.0),
    )
    return float(np.mean(sims))


def compute_metrics(y_ref: np.ndarray, y_approx: np.ndarray, W_q: np.ndarray) -> QuantizationMetrics:
    """Kosinüs benzerliği, MSE, SNR (dB) ve ternary sıfır seyreklik oranını hesaplar."""
    ref = np.asarray(y_ref, dtype=np.float64)
    approx = np.asarray(y_approx, dtype=np.float64)
    diff = ref - approx
    mse = float(np.mean(diff * diff))
    signal_power = float(np.mean(ref * ref))
    if mse < 1e-18:
        snr_db = 120.0
    elif signal_power < 1e-18:
        snr_db = 0.0
    else:
        snr_db = float(10.0 * np.log10(signal_power / mse))
    cos_sim = evaluate_cosine_similarity(ref, approx)
    sparsity = float(np.mean(W_q == 0))
    return QuantizationMetrics(
        cosine_similarity=cos_sim,
        mse=mse,
        snr_db=snr_db,
        sparsity=sparsity,
    )


def compute_smooth_scales(
    W: np.ndarray,
    X: np.ndarray,
    alpha: float = 0.5,
    eps: float = 1e-5,
) -> np.ndarray:
    """
    SmoothQuant kanal ölçekleme faktörlerini hesaplar:
        s_j = max(|X_j|)^alpha / max(|W_j|)^(1 - alpha)
    Aktivasyonlardaki aykırı değerleri (outlier) matematiksel eşdeğerlikle ağırlıklara dengeler.
    """
    W_f = np.asarray(W, dtype=np.float64)
    X_f = np.asarray(X, dtype=np.float64)
    if X_f.ndim == 1:
        X_f = X_f[None, :]

    act_scales = np.max(np.abs(X_f), axis=0)
    w_scales = np.max(np.abs(W_f), axis=0)
    scales = np.power(np.maximum(act_scales, eps), alpha) / np.power(
        np.maximum(w_scales, eps), 1.0 - alpha
    )
    return np.clip(scales, 1e-4, 1e4)


def apply_channel_smoothing(
    W: np.ndarray,
    X: np.ndarray,
    scales: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Kanal ölçeklerini uygular: W' = W * diag(s), X' = X * diag(s)^-1.
    Matematiksel eşdeğerlik: X' @ W'.T == X @ W.T.
    """
    W_f = np.asarray(W, dtype=np.float64)
    X_f = np.asarray(X, dtype=np.float64)
    s = np.asarray(scales, dtype=np.float64)
    W_smooth = W_f * s[None, :]
    X_smooth = X_f / s if X_f.ndim == 1 else X_f / s[None, :]
    return W_smooth, X_smooth


def _optimal_ternary_scale(W: np.ndarray, n_iters: int = 5) -> float:
    """
    L2 kaybını ||W - gamma * Q||_F^2 minimize eden optimal per-tensor ternary ölçeği (gamma) bulur.
    """
    mean_abs = float(np.mean(np.abs(W)))
    if mean_abs < 1e-12:
        return 1.0

    gamma = mean_abs
    for _ in range(n_iters):
        q = np.clip(np.round(W / gamma), -1.0, 1.0)
        denom = float(np.sum(q * q))
        if denom < 1e-12:
            break
        gamma_new = float(np.sum(W * q)) / denom
        if gamma_new <= 1e-12:
            break
        if abs(gamma_new - gamma) / max(gamma, 1e-12) < 1e-6:
            gamma = gamma_new
            break
        gamma = gamma_new
    return float(gamma)


def _optimal_ternary_scales_per_row(W: np.ndarray, n_iters: int = 5) -> np.ndarray:
    """
    Her çıkış satırı i için ||W_i - gamma_i * Q_i||_2^2 kaybını minimize eden
    vektörize per-row ternary ölçek vektörünü (out_features,) hesaplar.
    """
    mean_abs = np.mean(np.abs(W), axis=1)
    active = mean_abs >= 1e-12
    gamma = np.where(active, mean_abs, 1.0).astype(np.float64)

    for _ in range(n_iters):
        q = np.clip(np.round(W / gamma[:, None]), -1.0, 1.0)
        denom = np.sum(q * q, axis=1)
        num = np.sum(W * q, axis=1)
        valid = active & (denom >= 1e-12)
        gamma_new = gamma.copy()
        cand = np.divide(num, denom, out=np.zeros_like(num), where=valid)
        update = valid & (cand > 1e-12)
        gamma_new[update] = cand[update]
        if float(np.max(np.abs(gamma_new - gamma) / np.maximum(gamma, 1e-12))) < 1e-6:
            gamma = gamma_new
            break
        gamma = gamma_new

    return gamma


def _quantize_lloydmax_ternary(
    W: np.ndarray,
    per_row: bool = True,
    group_size: int | None = None,
) -> tuple[np.ndarray, float | np.ndarray]:
    """Lloyd-Max sabit-nokta başlangıç ölçeği ile RTN ternary kuantalama."""
    W_f = np.asarray(W, dtype=np.float64)
    out_features, in_features = W_f.shape
    if group_size is not None and int(group_size) > 0:
        g = int(group_size)
        n_groups = (in_features + g - 1) // g
        W_q = np.zeros((out_features, in_features), dtype=np.int8)
        gamma_g = np.ones((out_features, n_groups), dtype=np.float64)
        for k in range(n_groups):
            c0 = k * g
            c1 = min(c0 + g, in_features)
            blk = W_f[:, c0:c1]
            gk = _optimal_ternary_scales_per_row(blk)
            gamma_g[:, k] = gk
            W_q[:, c0:c1] = np.clip(np.round(blk / gk[:, None]), -1.0, 1.0).astype(np.int8)
            dead_rows = np.mean(np.abs(blk), axis=1) < 1e-12
            W_q[dead_rows, c0:c1] = 0
        return W_q, gamma_g

    if per_row:
        gamma = _optimal_ternary_scales_per_row(W_f)
        W_q = np.clip(np.round(W_f / gamma[:, None]), -1.0, 1.0).astype(np.int8)
        W_q[np.mean(np.abs(W_f), axis=1) < 1e-12] = 0
        return W_q, gamma

    gamma_s = _optimal_ternary_scale(W_f)
    W_q = np.clip(np.round(W_f / gamma_s), -1.0, 1.0).astype(np.int8)
    return W_q, float(gamma_s)


def _dequantize_ternary(
    W_q: np.ndarray,
    gamma: float | np.ndarray,
    group_size: int | None = None,
) -> np.ndarray:
    """Ternary ağırlık ve skaler/per-row/per-group ölçeği FP64 matrise açar."""
    q_f = W_q.astype(np.float64)
    g_arr = np.asarray(gamma, dtype=np.float64)
    if g_arr.ndim == 0:
        return q_f * float(g_arr)
    if g_arr.ndim == 1:
        return q_f * g_arr[:, None]
    out_features, in_features = q_f.shape
    g = int(group_size) if group_size and int(group_size) > 0 else ((in_features + g_arr.shape[1] - 1) // g_arr.shape[1])
    out = np.empty((out_features, in_features), dtype=np.float64)
    for k in range(g_arr.shape[1]):
        c0 = k * g
        c1 = min(c0 + g, in_features)
        out[:, c0:c1] = q_f[:, c0:c1] * g_arr[:, k : k + 1]
    return out


def _refine_per_group_scales(
    W_orig: np.ndarray,
    W_q: np.ndarray,
    gamma_g: np.ndarray,
    group_size: int,
    X_2d: np.ndarray | None,
    y_ref: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Grup-bazlı kapalı-form optimal gamma ince ayarı.
    X_2d varsa gruplar arası çapraz korelasyonu çözmek için satır-bazlı ortak küçük
    lineer sistemi (n_groups x n_groups) toplu olarak çözer; negatif grup ölçeklerinde
    ilgili grubun işaretini çevirerek tüm ölçekleri > 0 tutar.
    """
    W_q_out = W_q.copy()
    gamma_out = gamma_g.astype(np.float64).copy()
    out_features, in_features = W_orig.shape
    n_groups = gamma_out.shape[1]

    if X_2d is None:
        q_f = W_q_out.astype(np.float64)
        for k in range(n_groups):
            c0 = k * group_size
            c1 = min(c0 + group_size, in_features)
            num = np.sum(W_orig[:, c0:c1] * q_f[:, c0:c1], axis=1)
            denom = np.sum(q_f[:, c0:c1] ** 2, axis=1)
            valid = denom > 1e-12
            opt = np.divide(num, denom, out=np.zeros_like(num), where=valid)
            pos = valid & (opt > 1e-12)
            neg = valid & (opt < -1e-12)
            gamma_out[pos, k] = opt[pos]
            if np.any(neg):
                W_q_out[neg, c0:c1] = -W_q_out[neg, c0:c1]
                gamma_out[neg, k] = -opt[neg]
        return W_q_out, gamma_out

    ref = y_ref if y_ref is not None else (X_2d @ W_orig.T)  # (N, out_features)
    Z = np.empty((out_features, X_2d.shape[0], n_groups), dtype=np.float64)
    q_f = W_q_out.astype(np.float64)
    for k in range(n_groups):
        c0 = k * group_size
        c1 = min(c0 + group_size, in_features)
        Z[:, :, k] = (X_2d[:, c0:c1] @ q_f[:, c0:c1].T).T  # (out_features, N)

    # (out_features, n_groups, n_groups) ve sağ taraf (out_features, n_groups)
    ZtZ = np.einsum("ong,onh->ogh", Z, Z)
    Zty = np.einsum("ong,no->og", Z, ref)
    eye = np.eye(n_groups, dtype=np.float64)[None, :, :]
    diag_mean = np.maximum(np.mean(np.diagonal(ZtZ, axis1=1, axis2=2), axis=1), 1e-8)
    ZtZ_reg = ZtZ + (1e-6 * diag_mean)[:, None, None] * eye

    try:
        sol = np.linalg.solve(ZtZ_reg, Zty[:, :, None])[:, :, 0]
    except np.linalg.LinAlgError:
        return W_q_out, gamma_out

    for k in range(n_groups):
        c0 = k * group_size
        c1 = min(c0 + group_size, in_features)
        gk = sol[:, k]
        pos = np.abs(gk) > 1e-12
        neg = gk < -1e-12
        if np.any(neg):
            W_q_out[neg, c0:c1] = -W_q_out[neg, c0:c1]
        gamma_out[pos, k] = np.abs(gk[pos])

    return W_q_out, gamma_out


def _refine_per_row_scales(
    W_orig: np.ndarray,
    W_q: np.ndarray,
    gamma: np.ndarray,
    X_2d: np.ndarray | None,
    y_ref: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Satır-bazlı kapalı form optimal gamma ince ayarı:
      X_2d varsa min_{gamma_i} ||X w_i - gamma_i X q_i||_2^2,
      yoksa     min_{gamma_i} ||w_i - gamma_i q_i||_2^2.
    Negatif korelasyonlu satırlarda işaret çevirerek (Q_i -> -Q_i) gamma_i > 0 korur.
    """
    W_q_out = W_q.copy()
    gamma_out = gamma.astype(np.float64).copy()

    if X_2d is not None:
        ref = y_ref if y_ref is not None else (X_2d @ W_orig.T)
        y_unit = X_2d @ W_q_out.astype(np.float64).T
        num = np.sum(ref * y_unit, axis=0)
        denom = np.sum(y_unit * y_unit, axis=0)
    else:
        q_f = W_q_out.astype(np.float64)
        num = np.sum(W_orig * q_f, axis=1)
        denom = np.sum(q_f * q_f, axis=1)

    valid = denom > 1e-12
    gamma_opt = np.divide(num, denom, out=np.zeros_like(num), where=valid)

    pos = valid & (gamma_opt > 1e-12)
    neg = valid & (gamma_opt < -1e-12)
    gamma_out[pos] = gamma_opt[pos]
    if np.any(neg):
        W_q_out[neg] = -W_q_out[neg]
        gamma_out[neg] = -gamma_opt[neg]

    return W_q_out, gamma_out


def _compute_hessian_inv_cholesky(H: np.ndarray, damp_percent: float = 0.01) -> np.ndarray:
    """
    H matrisine uyarlamalı sönümleme (damping) uygulayıp H^-1'in üst üçgen
    Cholesky faktörünü (U, U^T @ U == H^-1) sayısal olarak kararlı biçimde döndürür.
    """
    d = H.shape[0]
    H_work = H.copy()
    diag_mean = float(np.mean(np.diag(H_work)))
    base_damp = max(damp_percent * diag_mean, 1e-6)

    for attempt in range(6):
        damp = base_damp * (10.0 ** attempt)
        H_damped = H_work.copy()
        H_damped[np.arange(d), np.arange(d)] += damp
        try:
            L = np.linalg.cholesky(H_damped)
            L_inv = np.linalg.solve(L, np.eye(d, dtype=np.float64))
            H_inv = L_inv.T @ L_inv
            # Simetriyi sayısal yuvarlama hatalarına karşı zorla
            H_inv = 0.5 * (H_inv + H_inv.T)
            U = np.linalg.cholesky(H_inv).T
            return U
        except np.linalg.LinAlgError:
            continue

    # Aşırı kötü koşullu matris için güvenli diyagonal geri dönüş
    diag_safe = np.maximum(np.diag(H_work) + base_damp, 1e-6)
    return np.diag(1.0 / np.sqrt(diag_safe))


def _eval_int8_matmul(
    W_q: np.ndarray,
    gamma: float | np.ndarray,
    X: np.ndarray,
    group_size: int | None = None,
) -> np.ndarray:
    """
    INT8 aktivasyon kuantalaması ile ternary matris çarpımı simüle eder.
    gamma skaler (per-tensor), (out_features,) (per-row) veya (out_features, n_groups)
    (per-group) olabilir.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    gamma_arr = np.asarray(gamma, dtype=np.float64)

    if X_arr.ndim == 1:
        x_q, scale_x = quantize_activation_int8(X_arr)
        if gamma_arr.ndim == 2:
            out_features, in_features = W_q.shape
            n_groups = gamma_arr.shape[1]
            g = int(group_size) if group_size and int(group_size) > 0 else ((in_features + n_groups - 1) // n_groups)
            acc = np.zeros(out_features, dtype=np.float64)
            xq_i32 = x_q.astype(np.int32)
            for k in range(n_groups):
                c0 = k * g
                c1 = min(c0 + g, in_features)
                acc += (W_q[:, c0:c1].astype(np.int32) @ xq_i32[c0:c1]).astype(np.float64) * gamma_arr[:, k]
            return acc * scale_x
        return (W_q.astype(np.int32) @ x_q.astype(np.int32)).astype(np.float64) * (gamma_arr * scale_x)

    # Her örnek için dinamik INT8 aktivasyon ölçeklemesi (C runtime ile aynı, vektörize BLAS)
    max_vals = np.max(np.abs(X_arr), axis=1, keepdims=True) + 1e-8
    scales_x = max_vals / 127.0
    X_q = np.clip(np.round(X_arr / scales_x), -127.0, 127.0).astype(np.int8)
    if gamma_arr.ndim == 2:
        out_features, in_features = W_q.shape
        n_groups = gamma_arr.shape[1]
        g = int(group_size) if group_size and int(group_size) > 0 else ((in_features + n_groups - 1) // n_groups)
        xq_f = X_q.astype(np.float64)
        wq_f = W_q.astype(np.float64)
        out = np.zeros((X_arr.shape[0], out_features), dtype=np.float64)
        for k in range(n_groups):
            c0 = k * g
            c1 = min(c0 + g, in_features)
            out += (xq_f[:, c0:c1] @ wq_f[:, c0:c1].T) * gamma_arr[:, k][None, :]
        return out * scales_x

    raw_dots = X_q.astype(np.float64) @ W_q.astype(np.float64).T
    if gamma_arr.ndim == 0:
        return raw_dots * (float(gamma_arr) * scales_x)
    return raw_dots * scales_x * gamma_arr[None, :]


def quantize_ternary_gptq(
    W: np.ndarray,
    X_calib: np.ndarray | None = None,
    damp_percent: float = 0.05,
    block_size: int = 128,
    actorder: bool = False,
    refine_scale: bool = True,
    per_row: bool = True,
    group_size: int | None = None,
) -> QuantizationResult:
    """
    Hessian tabanlı GPTQ hata telafisi ile 1.58-bit ternary ({-1, 0, +1}) kuantalama.

    Algoritma:
      1. Kalibrasyon aktivasyonlarından H = (2/N) * X^T X + lambda*I Hessian'ını kurar.
      2. actorder=True ise en yüksek Hessian diyagonalli (en kritik) giriş kanallarını
         önce kuantalar.
      3. group_size > 0 ise grup-bazlı (out_features, n_groups), per_row=True ise satır-bazlı
         (out_features,), aksi halde per-tensor skaler gamma ölçeği kullanır.
      4. Sütun j kuantalanırken oluşan hatayı H^-1 Cholesky faktörü üzerinden kalan
         sütunlara telafi olarak dağıtır (OBQ/GPTQ).
      5. refine_scale=True ise çıktı yeniden kurulum hatasını ||X W^T - X (gamma * W_q)^T||_F^2
         kapalı formda minimize eden optimal gamma değer(ler)ini hesaplar.
    """
    W_orig = np.asarray(W, dtype=np.float64)
    if W_orig.ndim != 2:
        raise ValueError(f"W 2 boyutlu olmalıdır (out_features, in_features), alınan: {W_orig.shape}")

    eff_group = int(group_size) if (group_size is not None and int(group_size) > 0) else None
    out_features, in_features = W_orig.shape
    if eff_group is not None and eff_group >= in_features:
        eff_group = None

    if float(np.max(np.abs(W_orig))) < 1e-12:
        W_q = np.zeros((out_features, in_features), dtype=np.int8)
        zero_metrics = QuantizationMetrics(1.0, 0.0, 120.0, 1.0)
        if eff_group is not None:
            n_groups = (in_features + eff_group - 1) // eff_group
            zero_gamma: float | np.ndarray = np.ones((out_features, n_groups), dtype=np.float64)
        elif per_row:
            zero_gamma = np.ones(out_features, dtype=np.float64)
        else:
            zero_gamma = 1.0
        return QuantizationResult(W_q=W_q, gamma=zero_gamma, metrics=zero_metrics)

    X_2d: np.ndarray | None = None
    if X_calib is not None:
        X_arr = np.asarray(X_calib, dtype=np.float64)
        X_2d = X_arr[None, :] if X_arr.ndim == 1 else X_arr
        if X_2d.shape[1] != in_features:
            raise ValueError(
                f"X_calib sütun sayısı ({X_2d.shape[1]}) ile W in_features ({in_features}) eşleşmiyor."
            )
        H = (2.0 / float(X_2d.shape[0])) * (X_2d.T @ X_2d)
    else:
        H = np.eye(in_features, dtype=np.float64)

    W_work = W_orig.copy()

    # Ölü kanalları (aktivasyonu sıfır) güvenle işaretle
    dead = np.diag(H) <= 1e-12
    H[dead, dead] = 1.0
    W_work[:, dead] = 0.0

    # actorder: en kritik giriş kanallarını önce kuantalama
    if actorder and X_2d is not None:
        perm = np.argsort(-np.diag(H))
        inv_perm = np.argsort(perm)
        W_work = W_work[:, perm]
        H = H[np.ix_(perm, perm)]
    else:
        perm = None
        inv_perm = None

    U = _compute_hessian_inv_cholesky(H, damp_percent=damp_percent)
    if eff_group is not None:
        n_groups = (in_features + eff_group - 1) // eff_group
        gamma_groups = np.ones((out_features, n_groups), dtype=np.float64)
        for k in range(n_groups):
            c0 = k * eff_group
            c1 = min(c0 + eff_group, in_features)
            gamma_groups[:, k] = _optimal_ternary_scales_per_row(W_orig[:, c0:c1])
        col_orig_idx = perm if perm is not None else np.arange(in_features)
        gamma: float | np.ndarray = gamma_groups
    elif per_row:
        col_orig_idx = None
        gamma = _optimal_ternary_scales_per_row(W_work)
    else:
        col_orig_idx = None
        gamma = _optimal_ternary_scale(W_work)
    Q_work = np.zeros_like(W_work, dtype=np.int8)

    eff_block = max(1, min(int(block_size), in_features))
    for i1 in range(0, in_features, eff_block):
        i2 = min(i1 + eff_block, in_features)
        count = i2 - i1

        W_block = W_work[:, i1:i2].copy()
        Q_block = np.zeros((out_features, count), dtype=np.int8)
        Err_block = np.zeros((out_features, count), dtype=np.float64)
        U_block = U[i1:i2, i1:i2]

        for j in range(count):
            w_col = W_block[:, j]
            d_jj = U_block[j, j]
            if eff_group is not None:
                assert col_orig_idx is not None and isinstance(gamma, np.ndarray)
                g_col = int(col_orig_idx[i1 + j]) // eff_group
                g_scale = gamma[:, g_col]
            else:
                g_scale = gamma

            q_col = np.clip(np.round(w_col / g_scale), -1.0, 1.0)
            Q_block[:, j] = q_col.astype(np.int8)

            err_col = (w_col - q_col * g_scale) / d_jj
            Err_block[:, j] = err_col

            if j + 1 < count:
                W_block[:, j + 1 :] -= np.outer(err_col, U_block[j, j + 1 :])

        Q_work[:, i1:i2] = Q_block
        if i2 < in_features:
            W_work[:, i2:] -= Err_block @ U[i1:i2, i2:]

    if inv_perm is not None:
        W_q = Q_work[:, inv_perm]
    else:
        W_q = Q_work

    y_ref: np.ndarray | None = (X_2d @ W_orig.T) if X_2d is not None else None

    # Çıktı yeniden kurulumuna göre kapalı-form optimal gamma ince ayarı
    if refine_scale:
        if eff_group is not None:
            assert isinstance(gamma, np.ndarray)
            W_q, gamma = _refine_per_group_scales(W_orig, W_q, gamma, eff_group, X_2d, y_ref=y_ref)
        elif per_row:
            assert isinstance(gamma, np.ndarray)
            W_q, gamma = _refine_per_row_scales(W_orig, W_q, gamma, X_2d, y_ref=y_ref)
        elif X_2d is not None:
            assert y_ref is not None
            y_unit = X_2d @ W_q.astype(np.float64).T
            denom = float(np.sum(y_unit * y_unit))
            if denom > 1e-12:
                gamma_opt = float(np.sum(y_ref * y_unit)) / denom
                if gamma_opt > 1e-12:
                    gamma = gamma_opt
        else:
            q_f = W_q.astype(np.float64)
            denom = float(np.sum(q_f * q_f))
            if denom > 1e-12:
                gamma_opt = float(np.sum(W_orig * q_f)) / denom
                if gamma_opt > 1e-12:
                    gamma = gamma_opt

    if X_2d is not None:
        assert y_ref is not None
        y_approx = _eval_int8_matmul(W_q, gamma, X_2d, group_size=eff_group)

        # Monotoniklik güvencesi: aşırı kötü koşullu satır/matrislerde Lloyd-Max RTN +
        # optimal ölçekten daha kötü bir sonuç üretilmesine asla izin verme
        W_q_rtn, gamma_rtn = _quantize_lloydmax_ternary(W_orig, per_row=per_row, group_size=eff_group)
        if refine_scale:
            if eff_group is not None:
                assert isinstance(gamma_rtn, np.ndarray)
                W_q_rtn, gamma_rtn = _refine_per_group_scales(
                    W_orig, W_q_rtn, gamma_rtn, eff_group, X_2d, y_ref=y_ref
                )
            elif per_row:
                assert isinstance(gamma_rtn, np.ndarray)
                W_q_rtn, gamma_rtn = _refine_per_row_scales(
                    W_orig, W_q_rtn, gamma_rtn, X_2d, y_ref=y_ref
                )
            else:
                y_unit_rtn = X_2d @ W_q_rtn.astype(np.float64).T
                denom_rtn = float(np.sum(y_unit_rtn * y_unit_rtn))
                if denom_rtn > 1e-12:
                    g_opt_rtn = float(np.sum(y_ref * y_unit_rtn)) / denom_rtn
                    if g_opt_rtn > 1e-12:
                        gamma_rtn = g_opt_rtn
        y_rtn = _eval_int8_matmul(W_q_rtn, gamma_rtn, X_2d, group_size=eff_group)

        if eff_group is not None or per_row:
            assert isinstance(gamma, np.ndarray) and isinstance(gamma_rtn, np.ndarray)
            mse_gptq_rows = np.mean((y_ref - y_approx) ** 2, axis=0)
            mse_rtn_rows = np.mean((y_ref - y_rtn) ** 2, axis=0)
            better_rtn = mse_rtn_rows < mse_gptq_rows
            if np.any(better_rtn):
                W_q = W_q.copy()
                gamma = gamma.copy()
                W_q[better_rtn] = W_q_rtn[better_rtn]
                gamma[better_rtn] = gamma_rtn[better_rtn]
                y_approx[:, better_rtn] = y_rtn[:, better_rtn]
            metrics = compute_metrics(y_ref, y_approx, W_q)
        else:
            metrics = compute_metrics(y_ref, y_approx, W_q)
            rtn_metrics = compute_metrics(y_ref, y_rtn, W_q_rtn)
            if rtn_metrics.mse < metrics.mse:
                W_q = W_q_rtn
                gamma = float(gamma_rtn)
                metrics = rtn_metrics
    else:
        approx_w = _dequantize_ternary(W_q, gamma, group_size=eff_group)
        metrics = compute_metrics(W_orig, approx_w, W_q)

    final_gamma: float | np.ndarray = (
        np.asarray(gamma, dtype=np.float64) if (eff_group is not None or per_row) else float(gamma)
    )
    return QuantizationResult(W_q=W_q, gamma=final_gamma, metrics=metrics)


def eval_rehabilitated_layer_np(
    result: RehabilitationResult,
    X: np.ndarray,
    bias: np.ndarray | None = None,
) -> np.ndarray:
    """
    RehabilitationResult çıktısını INT8 + FWHT + (opsiyonel grup ölçeği + salient artık + bias)
    ile uçtan uca NumPy/float64 olarak değerlendirir.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    X_stage = X_arr.copy()
    if result.smooth_scales is not None:
        X_stage = X_stage / result.smooth_scales if X_stage.ndim == 1 else X_stage / result.smooth_scales[None, :]
    if result.hadamard_block_size > 1:
        X_stage = fwht_1d(X_stage, block_size=result.hadamard_block_size)

    g_size = result.group_size if result.group_size > 0 else None
    y = _eval_int8_matmul(result.W_q, result.gamma, X_stage, group_size=g_size)
    if result.W_q2 is not None and result.gamma2 is not None and result.salient_indices is not None:
        X_sal = X_stage[..., result.salient_indices]
        y = y + _eval_int8_matmul(result.W_q2, result.gamma2, X_sal, group_size=None)
    if bias is not None:
        b = np.asarray(bias, dtype=np.float64)
        y = y + b if y.ndim == 1 else y + b[None, :]
    return y


def rehabilitate_and_quantize_layer(
    W: np.ndarray,
    X_calib: np.ndarray | None = None,
    hadamard_block_size: int | None = None,
    enable_smoothquant: bool = False,
    smooth_alpha: float = 0.5,
    damp_percent: float = 0.05,
    gptq_block_size: int = 128,
    actorder: bool | None = None,
    per_row: bool = True,
    group_size: int | None = None,
    salient_ratio: float = 0.0,
) -> RehabilitationResult:
    """
    Nodus Model Rehabilitasyon ve 1.58-bit Kuantalama Hattı:
      1. Düz AbsMean (RTN) temel skorunu ölçer.
      2. İsteğe bağlı SmoothQuant kanal dengelemesi uygular (önceki norm katmanına
         füzyon yapılabilen senaryolarda).
      3. Aykırı değerleri (outliers) tüm kanallara yaymak için blok-diyagonal
         Hadamard rotasyonu (FWHT) uygular.
      4. Hessian tabanlı GPTQ hata telafisi + kapalı-form ölçek ince ayarıyla
         (per-group, per-row veya per-tensor) 1.58-bit ternary ({-1, 0, +1}) üretir.
      5. İsteğe bağlı salient_ratio > 0 ile en yüksek artık hatalı kanallara
         ikinci kompakt 1.58-bit ternary artık katmanı ekler.
      6. Başlangıç RTN skoru ile rehabilite edilmiş Nodus skorunu raporlar.
    """
    W_f = np.asarray(W, dtype=np.float64)
    if W_f.ndim != 2:
        raise ValueError(f"W 2 boyutlu olmalıdır, alınan: {W_f.shape}")

    _, in_features = W_f.shape
    X_2d: np.ndarray | None = None
    if X_calib is not None:
        X_arr = np.asarray(X_calib, dtype=np.float64)
        X_2d = X_arr[None, :] if X_arr.ndim == 1 else X_arr

    # 1. Temel (Naive RTN AbsMean) karşılaştırma ölçümü
    W_q_rtn, gamma_rtn = quantize_ternary_absmean(W_f, per_row=False)
    y_ref_orig = (X_2d @ W_f.T) if X_2d is not None else None
    if X_2d is not None:
        assert y_ref_orig is not None
        y_rtn = _eval_int8_matmul(W_q_rtn, gamma_rtn, X_2d)
        baseline_metrics = compute_metrics(y_ref_orig, y_rtn, W_q_rtn)
    else:
        baseline_metrics = compute_metrics(W_f, W_q_rtn.astype(np.float64) * float(gamma_rtn), W_q_rtn)

    # 2. Opsiyonel SmoothQuant kanal dengelemesi
    W_stage = W_f
    X_stage = X_2d
    smooth_scales: np.ndarray | None = None
    if enable_smoothquant and X_stage is not None:
        smooth_scales = compute_smooth_scales(W_stage, X_stage, alpha=smooth_alpha)
        W_stage, X_stage = apply_channel_smoothing(W_stage, X_stage, smooth_scales)

    # 3. Blok-diyagonal Hadamard rotasyonu (outlier yayma)
    if hadamard_block_size is None:
        eff_h_block = largest_power_of_two_divisor(in_features, max_block=min(128, in_features))
        # Küçük 2'nin kuvveti boyutlarda tam Hadamard kullan
        if is_power_of_two(in_features) and in_features <= 256:
            eff_h_block = in_features
    else:
        eff_h_block = int(hadamard_block_size)

    if eff_h_block > 1:
        if not is_power_of_two(eff_h_block) or (in_features % eff_h_block != 0):
            eff_h_block = largest_power_of_two_divisor(in_features, max_block=eff_h_block if is_power_of_two(eff_h_block) else 128)
        W_stage = fwht_1d(W_stage, block_size=eff_h_block)
        if X_stage is not None:
            X_stage = fwht_1d(X_stage, block_size=eff_h_block)
    else:
        eff_h_block = 0

    # 4. Hessian tabanlı GPTQ 1.58-bit kuantalama
    eff_group = int(group_size) if (group_size is not None and int(group_size) > 0 and int(group_size) < in_features) else 0
    use_actorder = (eff_h_block <= 1) if actorder is None else bool(actorder)
    gptq_res = quantize_ternary_gptq(
        W_stage,
        X_calib=X_stage,
        damp_percent=damp_percent,
        block_size=gptq_block_size,
        actorder=use_actorder,
        refine_scale=True,
        per_row=per_row,
        group_size=(eff_group if eff_group > 0 else None),
    )

    final_metrics = gptq_res.metrics
    salient_idx: np.ndarray | None = None
    W_q2: np.ndarray | None = None
    gamma2: np.ndarray | None = None
    eff_salient = float(max(0.0, min(1.0, salient_ratio)))

    # 5. İsteğe bağlı salient / artık ikinci ternary düzlemi (kritik kanalları kurtarma)
    if eff_salient > 0.0 and in_features >= 4:
        W_approx1 = _dequantize_ternary(gptq_res.W_q, gptq_res.gamma, group_size=(eff_group or None))
        R = W_stage - W_approx1
        k_sal = max(1, min(in_features, int(round(eff_salient * in_features))))
        if X_stage is not None:
            h_diag = np.mean(X_stage * X_stage, axis=0)
        else:
            h_diag = np.ones(in_features, dtype=np.float64)
        col_scores = np.sum(R * R, axis=0) * np.maximum(h_diag, 1e-12)
        salient_idx = np.sort(np.argsort(-col_scores)[:k_sal]).astype(np.int32)

        R_sal = R[:, salient_idx]
        X_sal = X_stage[:, salient_idx] if X_stage is not None else None
        res2 = quantize_ternary_gptq(
            R_sal,
            X_calib=X_sal,
            damp_percent=damp_percent,
            block_size=min(gptq_block_size, k_sal),
            actorder=False,
            refine_scale=True,
            per_row=True,
            group_size=None,
        )
        W_q2 = res2.W_q
        gamma2 = np.asarray(res2.gamma, dtype=np.float64)

        if X_stage is not None:
            y_ref_stage = y_ref_orig if y_ref_orig is not None else (X_stage @ W_stage.T)
            y1 = _eval_int8_matmul(gptq_res.W_q, gptq_res.gamma, X_stage, group_size=(eff_group or None))
            W_q2, gamma2 = _refine_per_row_scales(
                R_sal,
                W_q2,
                gamma2,
                X_stage[:, salient_idx],
                y_ref=(y_ref_stage - y1),
            )
            y_total = y1 + _eval_int8_matmul(W_q2, gamma2, X_stage[:, salient_idx], group_size=None)
            combined_metrics = compute_metrics(y_ref_stage, y_total, gptq_res.W_q)
            if combined_metrics.mse < final_metrics.mse:
                final_metrics = combined_metrics
            else:
                salient_idx = None
                W_q2 = None
                gamma2 = None
        else:
            W_tot = W_approx1.copy()
            W_tot[:, salient_idx] += _dequantize_ternary(W_q2, gamma2)
            final_metrics = compute_metrics(W_stage, W_tot, gptq_res.W_q)

    return RehabilitationResult(
        W_q=gptq_res.W_q,
        gamma=gptq_res.gamma,
        hadamard_block_size=eff_h_block,
        smooth_scales=smooth_scales,
        baseline_metrics=baseline_metrics,
        rehabilitated_metrics=final_metrics,
        group_size=eff_group,
        salient_ratio=eff_salient if salient_idx is not None else 0.0,
        salient_indices=salient_idx,
        W_q2=W_q2,
        gamma2=gamma2,
    )
