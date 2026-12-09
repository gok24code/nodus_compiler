import numpy as np


def is_power_of_two(n: int) -> bool:
    """n pozitif bir 2'nin kuvveti ise True döndürür."""
    return isinstance(n, (int, np.integer)) and n >= 1 and (int(n) & (int(n) - 1)) == 0


def largest_power_of_two_divisor(dim: int, max_block: int = 128) -> int:
    """
    dim sayısını tam bölen, max_block değerini aşmayan en büyük 2'nin kuvvetini döndürür.
    Örneğin dim=768, max_block=128 -> 128; dim=64, max_block=128 -> 64.
    """
    if dim < 1:
        raise ValueError(f"dim pozitif olmalıdır, alınan: {dim}")
    if max_block < 1 or not is_power_of_two(max_block):
        raise ValueError(f"max_block pozitif bir 2'nin kuvveti olmalıdır, alınan: {max_block}")

    # dim'in en düşük 1 bit değeri dim'i bölen en büyük 2'nin kuvvetidir
    largest_div = dim & -dim
    return min(int(largest_div), int(max_block))


def generate_hadamard(n: int) -> np.ndarray:
    """
    n x n boyutunda ortonormal Sylvester Hadamard matrisi üretir (H @ H.T == I, H == H.T).
    n değeri pozitif bir 2'nin kuvveti olmalıdır; aksi halde ValueError fırlatır.
    """
    if not is_power_of_two(n):
        raise ValueError(f"n değeri pozitif bir 2'nin kuvveti olmalıdır, alınan: {n}")

    H = np.array([[1.0]], dtype=np.float64)
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])

    H *= 1.0 / np.sqrt(float(n))
    return H


def fwht_1d(x: np.ndarray, block_size: int | None = None) -> np.ndarray:
    """
    Son eksen boyunca O(n log b) Fast Walsh-Hadamard Transform (FWHT) uygular.
    Blok-diyagonal ortonormal dönüşüm yapar: H_block @ H_block.T == I.

    Parametreler:
        x: (..., dim) şeklinde 1D veya 2D+ NumPy dizisi.
        block_size: 2'nin kuvveti blok boyutu ve dim'i tam bölmelidir.
                    None verilirse dim 2'nin kuvveti ise dim, değilse dim'i bölen
                    en büyük 2'nin kuvveti seçilir.
    """
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim < 1:
        raise ValueError("Girdi en az 1 boyutlu olmalıdır.")

    dim = arr.shape[-1]
    if dim < 1:
        raise ValueError("Son boyut en az 1 olmalıdır.")

    if block_size is None:
        block_size = dim if is_power_of_two(dim) else largest_power_of_two_divisor(dim, max_block=dim)
    else:
        if not is_power_of_two(block_size):
            raise ValueError(f"block_size 2'nin kuvveti olmalıdır, alınan: {block_size}")
        if dim % block_size != 0:
            raise ValueError(f"dim ({dim}), block_size ({block_size}) değerine tam bölünmelidir.")

    if block_size == 1:
        return arr.copy()

    orig_shape = arr.shape
    num_blocks = dim // block_size
    y = arr.reshape(-1, num_blocks, block_size).copy()

    h = 1
    while h < block_size:
        y = y.reshape(-1, block_size // (2 * h), 2, h)
        a = y[:, :, 0, :].copy()
        b = y[:, :, 1, :].copy()
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        h *= 2

    y = y.reshape(orig_shape)
    y *= 1.0 / np.sqrt(float(block_size))
    return y


def apply_hadamard_rotation(
    W: np.ndarray,
    x: np.ndarray,
    block_size: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Aykırı değerleri (outliers) kanallara yaymak için W ağırlık matrisini ve
    x aktivasyon vektörünü/matrisini ortogonal olarak döndürür.

    W: (out_features, in_features)
    x: (in_features,) veya (num_samples, in_features)

    Matematiksel değişmezlik:
        1D x için: (W_rot) @ (x_rot) == W @ x
        2D X için: (X_rot) @ (W_rot.T) == X @ W.T
    """
    W_arr = np.asarray(W, dtype=np.float64)
    x_arr = np.asarray(x, dtype=np.float64)

    if W_arr.ndim != 2:
        raise ValueError(f"W 2 boyutlu olmalıdır (out_features, in_features), alınan: {W_arr.shape}")
    in_features = W_arr.shape[1]
    if x_arr.shape[-1] != in_features:
        raise ValueError(
            f"x'in son boyutu ({x_arr.shape[-1]}) ile W'nin in_features ({in_features}) boyutu eşleşmiyor."
        )

    if block_size is None:
        block_size = (
            in_features
            if is_power_of_two(in_features)
            else largest_power_of_two_divisor(in_features, max_block=in_features)
        )

    W_rot = fwht_1d(W_arr, block_size=block_size)
    x_rot = fwht_1d(x_arr, block_size=block_size)
    return W_rot, x_rot
