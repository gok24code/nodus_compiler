from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from nodus_math.core.hadamard import generate_hadamard, is_power_of_two, largest_power_of_two_divisor


@dataclass
class QuantEvalConfig:
    """Karşılaştırmalı kuantalama ve rehabilitasyon yapılandırması."""

    method: str  # "fp32", "w8a8", "w4a8", "rtn_158", "nodus_legacy_v2", "nodus_v3", "nodus_salient"
    group_size: int | None = 64
    hadamard_block_size: int | None = None
    enable_smoothquant: bool = False
    smooth_alpha: float = 0.5
    damp_percent: float = 0.05
    gptq_block_size: int = 128
    actorder: bool | None = None
    per_row: bool = True
    salient_ratio: float = 0.0
    quantize_lm_head: bool = False
    drop_bias_legacy: bool = False


@lru_cache(maxsize=16)
def _hadamard_matrix_torch(block_size: int) -> torch.Tensor:
    H_np = generate_hadamard(block_size).astype(np.float32)
    return torch.from_numpy(H_np)


def resolve_hadamard_block(in_features: int, requested: int | None) -> int:
    if requested == 0:
        return 0
    if requested is None:
        if is_power_of_two(in_features) and in_features <= 256:
            return in_features
        b = largest_power_of_two_divisor(in_features, max_block=min(128, in_features))
        return b if b > 1 else 0
    req = int(requested)
    if req <= 1:
        return 0
    if is_power_of_two(req) and (in_features % req == 0):
        return req
    b = largest_power_of_two_divisor(in_features, max_block=req if is_power_of_two(req) else 128)
    return b if b > 1 else 0


def fwht_torch(x: torch.Tensor, block_size: int) -> torch.Tensor:
    """Blok-diyagonal ortonormal Hadamard rotasyonu (son eksende)."""
    if block_size <= 1:
        return x
    H = _hadamard_matrix_torch(block_size).to(device=x.device, dtype=x.dtype)
    orig_shape = x.shape
    last_dim = orig_shape[-1]
    if last_dim % block_size != 0:
        raise ValueError(f"Boyut ({last_dim}) block_size ({block_size}) ile bölünmüyor.")
    view = x.reshape(-1, last_dim // block_size, block_size)
    out = torch.matmul(view, H)
    return out.reshape(orig_shape)


def quantize_activation_int8_torch(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Son eksen boyunca satır-bazlı simetrik INT8 dekuantize aktivasyon + scale döner."""
    x_f = x.float()
    absmax = torch.amax(torch.abs(x_f), dim=-1, keepdim=True)
    scale = torch.where(absmax > 1e-12, absmax / 127.0, torch.ones_like(absmax))
    q = torch.clamp(torch.round(x_f / scale), -127.0, 127.0)
    return q * scale, scale


def _quantize_lloydmax_ternary_torch(
    W: torch.Tensor,
    per_row: bool = True,
    group_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    out_f, in_f = W.shape
    W_f = W.double()
    if group_size is not None and 0 < group_size < in_f:
        n_groups = (in_f + group_size - 1) // group_size
        W_q = torch.zeros((out_f, in_f), dtype=torch.int8, device=W.device)
        gammas = torch.ones((out_f, n_groups), dtype=torch.float64, device=W.device)
        for g in range(n_groups):
            c0 = g * group_size
            c1 = min(c0 + group_size, in_f)
            sub = W_f[:, c0:c1]
            alpha = torch.mean(torch.abs(sub), dim=1, keepdim=True).clamp(min=1e-8)
            q = torch.clamp(torch.round(sub / alpha), -1.0, 1.0)
            for _ in range(4):
                num = torch.sum(sub * q, dim=1, keepdim=True)
                den = torch.sum(q * q, dim=1, keepdim=True)
                valid = den > 1e-12
                alpha = torch.where(valid, (num / den.clamp(min=1e-12)).clamp(min=1e-8), alpha)
                q = torch.clamp(torch.round(sub / alpha), -1.0, 1.0)
            W_q[:, c0:c1] = q.to(torch.int8)
            gammas[:, g] = alpha.squeeze(1)
        return W_q, gammas
    if per_row:
        alpha = torch.mean(torch.abs(W_f), dim=1, keepdim=True).clamp(min=1e-8)
        q = torch.clamp(torch.round(W_f / alpha), -1.0, 1.0)
        for _ in range(4):
            num = torch.sum(W_f * q, dim=1, keepdim=True)
            den = torch.sum(q * q, dim=1, keepdim=True)
            alpha = torch.where(den > 1e-12, (num / den.clamp(min=1e-12)).clamp(min=1e-8), alpha)
            q = torch.clamp(torch.round(W_f / alpha), -1.0, 1.0)
        return q.to(torch.int8), alpha.squeeze(1)
    alpha = torch.clamp(torch.mean(torch.abs(W_f)), min=1e-8)
    q = torch.clamp(torch.round(W_f / alpha), -1.0, 1.0)
    for _ in range(4):
        den = torch.sum(q * q)
        if den > 1e-12:
            alpha = torch.clamp(torch.sum(W_f * q) / den, min=1e-8)
        q = torch.clamp(torch.round(W_f / alpha), -1.0, 1.0)
    return q.to(torch.int8), alpha


def _dequant_ternary_torch(
    W_q: torch.Tensor,
    gamma: torch.Tensor,
    group_size: int | None = None,
) -> torch.Tensor:
    qf = W_q.float()
    if gamma.ndim == 2 and group_size is not None and 0 < group_size < qf.shape[1]:
        out = torch.empty_like(qf)
        n_groups = gamma.shape[1]
        for g in range(n_groups):
            c0 = g * group_size
            c1 = min(c0 + group_size, qf.shape[1])
            out[:, c0:c1] = qf[:, c0:c1] * gamma[:, g : g + 1].float()
        return out
    if gamma.ndim == 1:
        return qf * gamma[:, None].float()
    return qf * gamma.float()


def _refine_scales_ls_torch(
    W_orig: torch.Tensor,
    W_q: torch.Tensor,
    gamma_init: torch.Tensor,
    group_size: int | None,
    X_q: torch.Tensor | None,
    Y_ref: torch.Tensor | None,
    per_row: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    out_f, in_f = W_orig.shape
    W_q = W_q.clone()
    q_f = W_q.double()

    if group_size is not None and 0 < group_size < in_f:
        n_groups = gamma_init.shape[1]
        if X_q is None or Y_ref is None:
            new_g = gamma_init.clone()
            for g in range(n_groups):
                c0 = g * group_size
                c1 = min(c0 + group_size, in_f)
                qg = q_f[:, c0:c1]
                wg = W_orig[:, c0:c1].double()
                denom = torch.sum(qg * qg, dim=1)
                valid = denom > 1e-12
                g_opt = torch.where(valid, torch.sum(wg * qg, dim=1) / denom.clamp(min=1e-12), new_g[:, g])
                flip = g_opt < 0
                if torch.any(flip):
                    W_q[flip, c0:c1] = -W_q[flip, c0:c1]
                    g_opt[flip] = -g_opt[flip]
                new_g[:, g] = torch.where(g_opt > 1e-12, g_opt, new_g[:, g])
            return W_q, new_g

        Xd = X_q.double()
        Yd = Y_ref.double()
        G_basis = torch.empty((Xd.shape[0], out_f, n_groups), dtype=torch.float64, device=W_orig.device)
        for g in range(n_groups):
            c0 = g * group_size
            c1 = min(c0 + group_size, in_f)
            G_basis[:, :, g] = Xd[:, c0:c1] @ q_f[:, c0:c1].T

        # Batched ridge least squares: G^T G + eps I
        Gp = G_basis.permute(1, 0, 2)  # (out_f, N, n_groups)
        XtX = torch.bmm(Gp.transpose(1, 2), Gp)
        diag_mean = torch.mean(torch.diagonal(XtX, dim1=1, dim2=2), dim=1, keepdim=True).unsqueeze(2).clamp(min=1e-12)
        eye = torch.eye(n_groups, dtype=torch.float64, device=W_orig.device).unsqueeze(0)
        A = XtX + (1e-4 * diag_mean) * eye
        rhs = torch.bmm(Gp.transpose(1, 2), Yd.T.unsqueeze(2))  # (out_f, n_groups, 1)
        solved = torch.linalg.solve(A, rhs).squeeze(2)
        new_g = gamma_init.clone()
        for g in range(n_groups):
            c0 = g * group_size
            c1 = min(c0 + group_size, in_f)
            col_s = solved[:, g]
            valid = torch.isfinite(col_s) & (torch.abs(col_s) > 1e-12)
            flip = valid & (col_s < 0)
            if torch.any(flip):
                W_q[flip, c0:c1] = -W_q[flip, c0:c1]
                col_s = torch.where(flip, -col_s, col_s)
            new_g[:, g] = torch.where(valid, col_s, new_g[:, g])
        return W_q, new_g

    if per_row:
        if X_q is None or Y_ref is None:
            den = torch.sum(q_f * q_f, dim=1)
            num = torch.sum(W_orig.double() * q_f, dim=1)
            g_opt = torch.where(den > 1e-12, num / den.clamp(min=1e-12), gamma_init)
        else:
            yu = X_q.double() @ q_f.T
            den = torch.sum(yu * yu, dim=0)
            num = torch.sum(Y_ref.double() * yu, dim=0)
            g_opt = torch.where(den > 1e-12, num / den.clamp(min=1e-12), gamma_init)
        flip = g_opt < 0
        if torch.any(flip):
            W_q[flip] = -W_q[flip]
            g_opt[flip] = -g_opt[flip]
        return W_q, torch.where(g_opt > 1e-12, g_opt, gamma_init)

    # per-tensor
    if X_q is None or Y_ref is None:
        den = torch.sum(q_f * q_f)
        g_opt = torch.sum(W_orig.double() * q_f) / den if den > 1e-12 else gamma_init
    else:
        yu = X_q.double() @ q_f.T
        den = torch.sum(yu * yu)
        g_opt = torch.sum(Y_ref.double() * yu) / den if den > 1e-12 else gamma_init
    if g_opt > 1e-12:
        return W_q, g_opt
    return W_q, gamma_init


def _gptq_ternary_torch(
    W: torch.Tensor,
    H_mat: torch.Tensor | None,
    X_sample: torch.Tensor | None,
    damp_percent: float = 0.05,
    block_size: int = 128,
    actorder: bool = False,
    per_row: bool = True,
    group_size: int | None = None,
    Y_target: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """
    PyTorch vektörize GPTQ 1.58-bit kuantalama + ölçek ince ayarı + Lloyd-Max monotoniklik güvencesi.
    """
    out_f, in_f = W.shape
    eff_g = group_size if (group_size is not None and 0 < group_size < in_f) else None

    W_d = W.double().clone()
    if H_mat is not None:
        H = H_mat.double().clone()
        dead = torch.diagonal(H) <= 1e-12
        if torch.any(dead):
            H[dead, dead] = 1.0
            W_d[:, dead] = 0.0
    else:
        H = torch.eye(in_f, dtype=torch.float64, device=W.device)

    perm = None
    inv_perm = None
    if actorder and H_mat is not None:
        perm = torch.argsort(-torch.diagonal(H))
        inv_perm = torch.argsort(perm)
        W_d = W_d[:, perm]
        H = H[perm][:, perm]

    diag_mean = torch.mean(torch.diagonal(H))
    damp = max(damp_percent * float(diag_mean), 1e-6)
    idx = torch.arange(in_f, device=W.device)
    H_reg = H.clone()
    H_reg[idx, idx] += damp

    L = None
    for mult in (1.0, 10.0, 100.0):
        try:
            if mult > 1.0:
                H_reg = H.clone()
                H_reg[idx, idx] += damp * mult
            L = torch.linalg.cholesky(H_reg)
            break
        except RuntimeError:
            L = None
    if L is None:
        H_inv_diag = 1.0 / torch.clamp(torch.diagonal(H_reg), min=1e-6)
        U = torch.diag(torch.sqrt(H_inv_diag))
    else:
        L_inv = torch.linalg.solve_triangular(
            L, torch.eye(in_f, dtype=torch.float64, device=W.device), upper=False
        )
        H_inv = L_inv.T @ L_inv
        H_inv = 0.5 * (H_inv + H_inv.T)
        # Upper Cholesky of H^-1
        try:
            U = torch.linalg.cholesky(H_inv, upper=True)
        except RuntimeError:
            H_inv[idx, idx] += damp
            U = torch.linalg.cholesky(H_inv, upper=True)

    # Başlangıç Lloyd-Max ölçekleri
    _, gamma_init = _quantize_lloydmax_ternary_torch(W.double(), per_row=per_row, group_size=eff_g)
    col_orig = perm if perm is not None else torch.arange(in_f, device=W.device)
    Q_work = torch.zeros((out_f, in_f), dtype=torch.int8, device=W.device)
    eff_b = max(1, min(int(block_size), in_f))

    for i1 in range(0, in_f, eff_b):
        i2 = min(i1 + eff_b, in_f)
        cnt = i2 - i1
        Wb = W_d[:, i1:i2].clone()
        Qb = torch.zeros((out_f, cnt), dtype=torch.int8, device=W.device)
        Eb = torch.zeros((out_f, cnt), dtype=torch.float64, device=W.device)
        Ub = U[i1:i2, i1:i2]

        for j in range(cnt):
            w_col = Wb[:, j]
            d_jj = Ub[j, j]
            if eff_g is not None:
                g_idx = int(col_orig[i1 + j].item()) // eff_g
                g_scale = gamma_init[:, g_idx]
            else:
                g_scale = gamma_init
            q_col = torch.clamp(torch.round(w_col / g_scale), -1.0, 1.0)
            Qb[:, j] = q_col.to(torch.int8)
            err_col = (w_col - q_col * g_scale) / d_jj
            Eb[:, j] = err_col
            if j + 1 < cnt:
                Wb[:, j + 1 :] -= torch.outer(err_col, Ub[j, j + 1 :])

        Q_work[:, i1:i2] = Qb
        if i2 < in_f:
            W_d[:, i2:] -= Eb @ U[i1:i2, i2:]

    W_q = Q_work[:, inv_perm] if inv_perm is not None else Q_work
    gamma = gamma_init.clone()

    X_q_sample = None
    Y_ref = None
    if X_sample is not None:
        X_q_sample, _ = quantize_activation_int8_torch(X_sample)
        Y_ref = Y_target if Y_target is not None else (X_sample.double() @ W.double().T).float()

    W_q, gamma = _refine_scales_ls_torch(
        W, W_q, gamma, eff_g, X_q_sample, Y_ref, per_row=per_row
    )

    # Monotoniklik güvencesi vs Lloyd-Max RTN
    if X_sample is not None and X_q_sample is not None and Y_ref is not None:
        W_dq_gptq = _dequant_ternary_torch(W_q, gamma, group_size=eff_g)
        Y_gptq = X_q_sample @ W_dq_gptq.T

        W_q_rtn, gamma_rtn = _quantize_lloydmax_ternary_torch(W.double(), per_row=per_row, group_size=eff_g)
        W_q_rtn, gamma_rtn = _refine_scales_ls_torch(
            W, W_q_rtn, gamma_rtn, eff_g, X_q_sample, Y_ref, per_row=per_row
        )
        W_dq_rtn = _dequant_ternary_torch(W_q_rtn, gamma_rtn, group_size=eff_g)
        Y_rtn = X_q_sample @ W_dq_rtn.T

        if eff_g is not None or per_row:
            mse_g = torch.mean((Y_ref - Y_gptq) ** 2, dim=0)
            mse_r = torch.mean((Y_ref - Y_rtn) ** 2, dim=0)
            better = mse_r < mse_g
            if torch.any(better):
                W_q[better] = W_q_rtn[better]
                gamma[better] = gamma_rtn[better]
        else:
            if float(torch.mean((Y_ref - Y_rtn) ** 2)) < float(torch.mean((Y_ref - Y_gptq) ** 2)):
                W_q = W_q_rtn
                gamma = gamma_rtn

    return W_q, gamma.float(), X_q_sample


class RehabilitatedLinear(nn.Module):
    """
    nn.Linear yerine geçen sıkıştırılmış/rehabilite edilmiş çıkarım modülü.
    Tüm desteklenen kıyaslama modlarını donanım sadakatiyle çalıştırır:
      - w8a8, w4a8, rtn_158, nodus_legacy_v2, nodus_v3, nodus_salient
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        method: str,
        bias: torch.Tensor | None = None,
        hadamard_block_size: int = 0,
        smooth_scales: torch.Tensor | None = None,
        group_size: int = 0,
        w_q_int: torch.Tensor | None = None,
        gamma: torch.Tensor | None = None,
        salient_indices: torch.Tensor | None = None,
        w_q2_int: torch.Tensor | None = None,
        gamma2: torch.Tensor | None = None,
        bitwidth: int = 2,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.method = method
        self.hadamard_block_size = int(hadamard_block_size)
        self.group_size = int(group_size)
        self.bitwidth = int(bitwidth)

        if bias is not None:
            self.register_buffer("bias", bias.float().clone())
        else:
            self.bias = None

        if smooth_scales is not None:
            self.register_buffer("smooth_scales", smooth_scales.float().clone())
        else:
            self.smooth_scales = None

        self.register_buffer("w_q_int", w_q_int.to(torch.int8).clone())
        self.register_buffer("gamma", gamma.float().clone())

        if salient_indices is not None and w_q2_int is not None and gamma2 is not None:
            self.register_buffer("salient_indices", salient_indices.long().clone())
            self.register_buffer("w_q2_int", w_q2_int.to(torch.int8).clone())
            self.register_buffer("gamma2", gamma2.float().clone())
        else:
            self.salient_indices = None
            self.w_q2_int = None
            self.gamma2 = None

    def _effective_weight(self) -> torch.Tensor:
        w = self.w_q_int.float()
        if self.gamma.ndim == 2 and self.group_size > 0 and self.group_size < self.in_features:
            n_groups = self.gamma.shape[1]
            padded = n_groups * self.group_size
            if padded == self.in_features:
                w = (w.reshape(self.out_features, n_groups, self.group_size) * self.gamma.unsqueeze(2)).reshape(
                    self.out_features, self.in_features
                )
            else:
                out_w = torch.empty_like(w)
                for g in range(n_groups):
                    c0 = g * self.group_size
                    c1 = min(c0 + self.group_size, self.in_features)
                    out_w[:, c0:c1] = w[:, c0:c1] * self.gamma[:, g : g + 1]
                w = out_w
        elif self.gamma.ndim == 1:
            w = w * self.gamma[:, None]
        else:
            w = w * self.gamma
        return w

    def effective_bytes(self) -> tuple[float, float]:
        """Döner: (payload_weight_bytes_packed, scale_plus_bias_bytes)."""
        n_w = self.out_features * self.in_features
        if self.bitwidth == 8:
            weight_bytes = float(n_w)
        elif self.bitwidth == 4:
            weight_bytes = float((n_w + 1) // 2)
        else:
            # Gerçek .nodus 2-bit paketleme: satır başına ceil(in/4) bayt
            weight_bytes = float(self.out_features * ((self.in_features + 3) // 4))
        extra = float(self.gamma.numel() * 4)
        if self.w_q2_int is not None and self.gamma2 is not None and self.salient_indices is not None:
            weight_bytes += float(self.out_features * ((int(self.salient_indices.numel()) + 3) // 4))
            extra += float(self.gamma2.numel() * 4 + self.salient_indices.numel() * 2)
        if self.bias is not None:
            extra += float(self.bias.numel() * 4)
        return weight_bytes, extra

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xs = x.float()
        if self.smooth_scales is not None:
            xs = xs / self.smooth_scales
        if self.hadamard_block_size > 1:
            xs = fwht_torch(xs, self.hadamard_block_size)

        xq, _ = quantize_activation_int8_torch(xs)
        w_eff = self._effective_weight()
        y = F.linear(xq, w_eff, None)

        if self.w_q2_int is not None and self.gamma2 is not None and self.salient_indices is not None:
            x_sal, _ = quantize_activation_int8_torch(xs[..., self.salient_indices])
            w2_eff = self.w_q2_int.float() * self.gamma2[:, None]
            y = y + F.linear(x_sal, w2_eff, None)

        if self.bias is not None:
            y = y + self.bias
        return y.to(orig_dtype)


def quantize_linear_module(
    linear: nn.Linear,
    cfg: QuantEvalConfig,
    H_raw: torch.Tensor | None = None,
    X_sample: torch.Tensor | None = None,
) -> RehabilitatedLinear:
    """Tek bir nn.Linear katmanını belirtilen kıyaslama metoduna dönüştürür."""
    W = linear.weight.detach().float()
    out_f, in_f = W.shape
    bias = None if (linear.bias is None or cfg.drop_bias_legacy) else linear.bias.detach().float()
    method = cfg.method

    if method == "w8a8":
        absmax = torch.amax(torch.abs(W), dim=1, keepdim=True)
        gamma = torch.where(absmax > 1e-12, absmax / 127.0, torch.ones_like(absmax)).squeeze(1)
        w_q = torch.clamp(torch.round(W / gamma[:, None]), -127.0, 127.0).to(torch.int8)
        return RehabilitatedLinear(in_f, out_f, method, bias=bias, w_q_int=w_q, gamma=gamma, bitwidth=8)

    if method == "w4a8":
        eff_g = cfg.group_size if (cfg.group_size is not None and 0 < cfg.group_size < in_f) else 0
        if eff_g > 0:
            n_g = (in_f + eff_g - 1) // eff_g
            w_q = torch.zeros((out_f, in_f), dtype=torch.int8, device=W.device)
            gamma = torch.ones((out_f, n_g), dtype=torch.float32, device=W.device)
            for g in range(n_g):
                c0, c1 = g * eff_g, min((g + 1) * eff_g, in_f)
                sub = W[:, c0:c1]
                amax = torch.amax(torch.abs(sub), dim=1, keepdim=True)
                sc = torch.where(amax > 1e-12, amax / 7.0, torch.ones_like(amax))
                w_q[:, c0:c1] = torch.clamp(torch.round(sub / sc), -7.0, 7.0).to(torch.int8)
                gamma[:, g] = sc.squeeze(1)
        else:
            amax = torch.amax(torch.abs(W), dim=1, keepdim=True)
            gamma = torch.where(amax > 1e-12, amax / 7.0, torch.ones_like(amax)).squeeze(1)
            w_q = torch.clamp(torch.round(W / gamma[:, None]), -7.0, 7.0).to(torch.int8)
        return RehabilitatedLinear(
            in_f, out_f, method, bias=bias, group_size=eff_g, w_q_int=w_q, gamma=gamma, bitwidth=4
        )

    if method == "rtn_158":
        alpha = torch.clamp(torch.mean(torch.abs(W)), min=1e-8)
        w_q = torch.clamp(torch.round(W / alpha), -1.0, 1.0).to(torch.int8)
        return RehabilitatedLinear(in_f, out_f, method, bias=bias, w_q_int=w_q, gamma=alpha, bitwidth=2)

    # Nodus rehabilitasyon modları (nodus_legacy_v2, nodus_v3, nodus_salient)
    W_stage = W.clone()
    X_stage = X_sample.float().clone() if X_sample is not None else None
    H_stage = H_raw.double().clone() if H_raw is not None else None

    smooth_scales = None
    if cfg.enable_smoothquant and X_stage is not None:
        w_max = torch.amax(torch.abs(W_stage), dim=0).clamp(min=1e-5)
        x_max = torch.amax(torch.abs(X_stage), dim=0).clamp(min=1e-5)
        s = torch.pow(x_max, cfg.smooth_alpha) / torch.pow(w_max, 1.0 - cfg.smooth_alpha)
        s = torch.clamp(s, min=1e-3, max=1e3)
        smooth_scales = s.float()
        W_stage = W_stage * s[None, :]
        X_stage = X_stage / s[None, :]
        if H_stage is not None:
            inv_s = (1.0 / s.double())
            H_stage = H_stage * torch.outer(inv_s, inv_s)

    h_block = resolve_hadamard_block(in_f, cfg.hadamard_block_size)
    if h_block > 1:
        W_stage = fwht_torch(W_stage, h_block)
        if X_stage is not None:
            X_stage = fwht_torch(X_stage, h_block)
        if H_stage is not None:
            # Ortonormal simetrik H: (X H)^T (X H) = H (X^T X) H (float64 hassasiyeti koru)
            H_stage = fwht_torch(fwht_torch(H_stage, h_block).T, h_block).T

    eff_g = cfg.group_size if (cfg.group_size is not None and 0 < cfg.group_size < in_f) else 0
    use_actorder = (h_block <= 1) if cfg.actorder is None else bool(cfg.actorder)
    Y_ref = (X_sample.float() @ W.T) if X_sample is not None else None

    W_q, gamma, _ = _gptq_ternary_torch(
        W_stage,
        H_mat=H_stage,
        X_sample=X_stage,
        damp_percent=cfg.damp_percent,
        block_size=cfg.gptq_block_size,
        actorder=use_actorder,
        per_row=cfg.per_row,
        group_size=(eff_g if eff_g > 0 else None),
        Y_target=Y_ref,
    )

    salient_idx = None
    W_q2 = None
    gamma2 = None
    if cfg.salient_ratio > 0.0 and in_f >= 4:
        W_approx1 = _dequant_ternary_torch(W_q, gamma, group_size=(eff_g if eff_g > 0 else None))
        R = W_stage - W_approx1
        k_sal = max(1, min(in_f, int(round(cfg.salient_ratio * in_f))))
        if H_stage is not None:
            h_diag = torch.clamp(torch.diagonal(H_stage).float(), min=1e-12)
        else:
            h_diag = torch.ones(in_f, dtype=torch.float32, device=W.device)
        col_scores = torch.sum(R * R, dim=0) * h_diag
        salient_idx = torch.sort(torch.topk(col_scores, k=k_sal).indices).values

        R_sal = R[:, salient_idx]
        X_sal = X_stage[:, salient_idx] if X_stage is not None else None
        H_sal = H_stage[salient_idx][:, salient_idx] if H_stage is not None else None

        y1_mse = None
        Y_res = None
        if X_stage is not None and Y_ref is not None:
            xq1, _ = quantize_activation_int8_torch(X_stage)
            y1 = xq1 @ W_approx1.T
            y1_mse = float(torch.mean((Y_ref - y1) ** 2))
            Y_res = Y_ref - y1

        W_q2, gamma2, xq_sal = _gptq_ternary_torch(
            R_sal,
            H_mat=H_sal,
            X_sample=X_sal,
            damp_percent=cfg.damp_percent,
            block_size=min(cfg.gptq_block_size, k_sal),
            actorder=False,
            per_row=True,
            group_size=None,
            Y_target=Y_res,
        )

        if y1_mse is not None and xq_sal is not None and Y_res is not None:
            y2 = xq_sal @ _dequant_ternary_torch(W_q2, gamma2).T
            comb_mse = float(torch.mean((Y_res - y2) ** 2))
            if comb_mse >= y1_mse:
                salient_idx = None
                W_q2 = None
                gamma2 = None

    return RehabilitatedLinear(
        in_features=in_f,
        out_features=out_f,
        method=method,
        bias=bias,
        hadamard_block_size=h_block,
        smooth_scales=smooth_scales,
        group_size=eff_g,
        w_q_int=W_q,
        gamma=gamma,
        salient_indices=salient_idx,
        w_q2_int=W_q2,
        gamma2=gamma2,
        bitwidth=2,
    )
