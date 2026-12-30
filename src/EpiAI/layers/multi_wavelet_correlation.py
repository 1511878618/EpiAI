import math
from functools import partial

import numpy as np
import torch
import torch.nn as nn
from scipy.special import eval_legendre
from sympy import Poly, Symbol, chebyshevt, legendre
from torch import Tensor
from torch.nn import functional

from EpiAI._compat import legacy_keywords, legacy_methods


def legendre_der(k, x):
    def _legendre(k, x):
        return (2 * k + 1) * eval_legendre(k, x)

    out = 0
    for i in np.arange(k - 1, -1, -2):
        out += _legendre(i, x)
    return out


def phi_(phi_c, x, lb=0, ub=1):
    mask = np.logical_or(x < lb, x > ub) * 1.0
    return np.polynomial.polynomial.Polynomial(phi_c)(x) * (1 - mask)


def get_phi_psi(k, base):
    x = Symbol("x")
    phi_coeff = np.zeros((k, k))
    phi_2x_coeff = np.zeros((k, k))
    if base == "legendre":
        for ki in range(k):
            coeff_ = Poly(legendre(ki, 2 * x - 1), x).all_coeffs()
            phi_coeff[ki, : ki + 1] = np.flip(
                np.sqrt(2 * ki + 1) * np.array(coeff_).astype(np.float64)
            )
            coeff_ = Poly(legendre(ki, 4 * x - 1), x).all_coeffs()
            phi_2x_coeff[ki, : ki + 1] = np.flip(
                np.sqrt(2) * np.sqrt(2 * ki + 1) * np.array(coeff_).astype(np.float64)
            )

        psi1_coeff = np.zeros((k, k))
        psi2_coeff = np.zeros((k, k))
        for ki in range(k):
            psi1_coeff[ki, :] = phi_2x_coeff[ki, :]
            for i in range(k):
                a = phi_2x_coeff[ki, : ki + 1]
                b = phi_coeff[i, : i + 1]
                prod_ = np.convolve(a, b)
                prod_[np.abs(prod_) < 1e-8] = 0
                proj_ = (
                    prod_
                    * 1
                    / (np.arange(len(prod_)) + 1)
                    * np.power(0.5, 1 + np.arange(len(prod_)))
                ).sum()
                psi1_coeff[ki, :] -= proj_ * phi_coeff[i, :]
                psi2_coeff[ki, :] -= proj_ * phi_coeff[i, :]
            for j in range(ki):
                a = phi_2x_coeff[ki, : ki + 1]
                b = psi1_coeff[j, :]
                prod_ = np.convolve(a, b)
                prod_[np.abs(prod_) < 1e-8] = 0
                proj_ = (
                    prod_
                    * 1
                    / (np.arange(len(prod_)) + 1)
                    * np.power(0.5, 1 + np.arange(len(prod_)))
                ).sum()
                psi1_coeff[ki, :] -= proj_ * psi1_coeff[j, :]
                psi2_coeff[ki, :] -= proj_ * psi2_coeff[j, :]

            a = psi1_coeff[ki, :]
            prod_ = np.convolve(a, a)
            prod_[np.abs(prod_) < 1e-8] = 0
            norm1 = (
                prod_ * 1 / (np.arange(len(prod_)) + 1) * np.power(0.5, 1 + np.arange(len(prod_)))
            ).sum()

            a = psi2_coeff[ki, :]
            prod_ = np.convolve(a, a)
            prod_[np.abs(prod_) < 1e-8] = 0
            norm2 = (
                prod_
                * 1
                / (np.arange(len(prod_)) + 1)
                * (1 - np.power(0.5, 1 + np.arange(len(prod_))))
            ).sum()
            norm_ = np.sqrt(norm1 + norm2)
            psi1_coeff[ki, :] /= norm_
            psi2_coeff[ki, :] /= norm_
            psi1_coeff[np.abs(psi1_coeff) < 1e-8] = 0
            psi2_coeff[np.abs(psi2_coeff) < 1e-8] = 0

        phi = [np.poly1d(np.flip(phi_coeff[i, :])) for i in range(k)]
        psi1 = [np.poly1d(np.flip(psi1_coeff[i, :])) for i in range(k)]
        psi2 = [np.poly1d(np.flip(psi2_coeff[i, :])) for i in range(k)]

    elif base == "chebyshev":
        for ki in range(k):
            if ki == 0:
                phi_coeff[ki, : ki + 1] = np.sqrt(2 / np.pi)
                phi_2x_coeff[ki, : ki + 1] = np.sqrt(2 / np.pi) * np.sqrt(2)
            else:
                coeff_ = Poly(chebyshevt(ki, 2 * x - 1), x).all_coeffs()
                phi_coeff[ki, : ki + 1] = np.flip(
                    2 / np.sqrt(np.pi) * np.array(coeff_).astype(np.float64)
                )
                coeff_ = Poly(chebyshevt(ki, 4 * x - 1), x).all_coeffs()
                phi_2x_coeff[ki, : ki + 1] = np.flip(
                    np.sqrt(2) * 2 / np.sqrt(np.pi) * np.array(coeff_).astype(np.float64)
                )

        phi = [partial(phi_, phi_coeff[i, :]) for i in range(k)]

        x = Symbol("x")
        k_use = 2 * k
        roots = Poly(chebyshevt(k_use, 2 * x - 1)).all_roots()
        x_m = np.array([rt.evalf(20) for rt in roots]).astype(np.float64)
        # x_m[x_m==0.5] = 0.5 + 1e-8 # add small noise to avoid the case of 0.5 belonging to both phi(2x) and phi(2x-1)
        # not needed for our purpose here, we use even k always to avoid
        wm = np.pi / k_use / 2

        psi1_coeff = np.zeros((k, k))
        psi2_coeff = np.zeros((k, k))

        psi1 = [[] for _ in range(k)]
        psi2 = [[] for _ in range(k)]

        for ki in range(k):
            psi1_coeff[ki, :] = phi_2x_coeff[ki, :]
            for i in range(k):
                proj_ = (wm * phi[i](x_m) * np.sqrt(2) * phi[ki](2 * x_m)).sum()
                psi1_coeff[ki, :] -= proj_ * phi_coeff[i, :]
                psi2_coeff[ki, :] -= proj_ * phi_coeff[i, :]

            for j in range(ki):
                proj_ = (wm * psi1[j](x_m) * np.sqrt(2) * phi[ki](2 * x_m)).sum()
                psi1_coeff[ki, :] -= proj_ * psi1_coeff[j, :]
                psi2_coeff[ki, :] -= proj_ * psi2_coeff[j, :]

            psi1[ki] = partial(phi_, psi1_coeff[ki, :], lb=0, ub=0.5)
            psi2[ki] = partial(phi_, psi2_coeff[ki, :], lb=0.5, ub=1)

            norm1 = (wm * psi1[ki](x_m) * psi1[ki](x_m)).sum()
            norm2 = (wm * psi2[ki](x_m) * psi2[ki](x_m)).sum()

            norm_ = np.sqrt(norm1 + norm2)
            psi1_coeff[ki, :] /= norm_
            psi2_coeff[ki, :] /= norm_
            psi1_coeff[np.abs(psi1_coeff) < 1e-8] = 0
            psi2_coeff[np.abs(psi2_coeff) < 1e-8] = 0

            psi1[ki] = partial(phi_, psi1_coeff[ki, :], lb=0, ub=0.5 + 1e-16)
            psi2[ki] = partial(phi_, psi2_coeff[ki, :], lb=0.5 + 1e-16, ub=1)

    return phi, psi1, psi2


def get_filter(base, k):
    def psi(psi1, psi2, i, inp):
        mask = (inp <= 0.5) * 1.0
        return psi1[i](inp) * mask + psi2[i](inp) * (1 - mask)

    if base not in ["legendre", "chebyshev"]:
        raise Exception("Base not supported")

    x = Symbol("x")
    h0 = np.zeros((k, k))
    h1 = np.zeros((k, k))
    g0 = np.zeros((k, k))
    g1 = np.zeros((k, k))
    phi0 = np.zeros((k, k))
    phi1 = np.zeros((k, k))
    phi, psi1, psi2 = get_phi_psi(k, base)
    if base == "legendre":
        roots = Poly(legendre(k, 2 * x - 1)).all_roots()
        x_m = np.array([rt.evalf(20) for rt in roots]).astype(np.float64)
        wm = 1 / k / legendre_der(k, 2 * x_m - 1) / eval_legendre(k - 1, 2 * x_m - 1)

        for ki in range(k):
            for kpi in range(k):
                h0[ki, kpi] = 1 / np.sqrt(2) * (wm * phi[ki](x_m / 2) * phi[kpi](x_m)).sum()
                g0[ki, kpi] = (
                    1 / np.sqrt(2) * (wm * psi(psi1, psi2, ki, x_m / 2) * phi[kpi](x_m)).sum()
                )
                h1[ki, kpi] = 1 / np.sqrt(2) * (wm * phi[ki]((x_m + 1) / 2) * phi[kpi](x_m)).sum()
                g1[ki, kpi] = (
                    1 / np.sqrt(2) * (wm * psi(psi1, psi2, ki, (x_m + 1) / 2) * phi[kpi](x_m)).sum()
                )

        phi0 = np.eye(k)
        phi1 = np.eye(k)

    elif base == "chebyshev":
        x = Symbol("x")
        k_use = 2 * k
        roots = Poly(chebyshevt(k_use, 2 * x - 1)).all_roots()
        x_m = np.array([rt.evalf(20) for rt in roots]).astype(np.float64)
        # x_m[x_m==0.5] = 0.5 + 1e-8 # add small noise to avoid the case of 0.5 belonging to both phi(2x) and phi(2x-1)
        # not needed for our purpose here, we use even k always to avoid
        wm = np.pi / k_use / 2

        for ki in range(k):
            for kpi in range(k):
                h0[ki, kpi] = 1 / np.sqrt(2) * (wm * phi[ki](x_m / 2) * phi[kpi](x_m)).sum()
                g0[ki, kpi] = (
                    1 / np.sqrt(2) * (wm * psi(psi1, psi2, ki, x_m / 2) * phi[kpi](x_m)).sum()
                )
                h1[ki, kpi] = 1 / np.sqrt(2) * (wm * phi[ki]((x_m + 1) / 2) * phi[kpi](x_m)).sum()
                g1[ki, kpi] = (
                    1 / np.sqrt(2) * (wm * psi(psi1, psi2, ki, (x_m + 1) / 2) * phi[kpi](x_m)).sum()
                )

                phi0[ki, kpi] = (wm * phi[ki](2 * x_m) * phi[kpi](2 * x_m)).sum() * 2
                phi1[ki, kpi] = (wm * phi[ki](2 * x_m - 1) * phi[kpi](2 * x_m - 1)).sum() * 2

        phi0[np.abs(phi0) < 1e-8] = 0
        phi1[np.abs(phi1) < 1e-8] = 0

    h0[np.abs(h0) < 1e-8] = 0
    h1[np.abs(h1) < 1e-8] = 0
    g0[np.abs(g0) < 1e-8] = 0
    g1[np.abs(g1) < 1e-8] = 0

    return h0, h1, g0, g1, phi0, phi1


class MultiWaveletTransform(nn.Module):
    """
    1D multiwavelet block.
    """

    @legacy_keywords(nCZ="num_blocks", L="level")
    def __init__(
        self,
        ich=1,
        k=8,
        alpha=16,
        c=128,
        num_blocks=1,
        level=0,
        base="legendre",
        attention_dropout=0.1,
    ):
        super().__init__()
        print("base", base)
        self.k = k
        self.c = c
        self.L = level
        self.nCZ = num_blocks
        self.Lk0 = nn.Linear(ich, c * k)
        self.Lk1 = nn.Linear(c * k, ich)
        self.ich = ich
        self.MWT_CZ = nn.ModuleList(MWT_CZ1d(k, alpha, level, c, base) for i in range(num_blocks))

    def forward(self, queries, keys, values, attn_mask):
        batch_size, length, num_heads, head_dim = queries.shape
        _, source_length, _, dimension = values.shape
        if length > source_length:
            zeros = torch.zeros_like(queries[:, : (length - source_length), :]).float()
            values = torch.cat([values, zeros], dim=1)
            keys = torch.cat([keys, zeros], dim=1)
        else:
            values = values[:, :length, :, :]
            keys = keys[:, :length, :, :]
        values = values.view(batch_size, length, -1)

        value_tensor = self.Lk0(values).view(batch_size, length, self.c, -1)
        for i in range(self.nCZ):
            value_tensor = self.MWT_CZ[i](value_tensor)
            if i < self.nCZ - 1:
                value_tensor = functional.relu(value_tensor)

        value_tensor = self.Lk1(value_tensor.view(batch_size, length, -1))
        value_tensor = value_tensor.view(batch_size, length, -1, dimension)
        return (value_tensor.contiguous(), None)


@legacy_methods(evenOdd="even_odd")
class MultiWaveletCross(nn.Module):
    """
    1D Multiwavelet Cross Attention layer.
    """

    @legacy_keywords(L="level")
    def __init__(
        self,
        in_channels,
        out_channels,
        seq_len_q,
        seq_len_kv,
        modes,
        c=64,
        k=8,
        ich=512,
        level=0,
        base="legendre",
        mode_select_method="random",
        initializer=None,
        activation="tanh",
        **kwargs,
    ):
        super().__init__()
        print("base", base)

        self.c = c
        self.k = k
        self.L = level
        h0, h1, g0, g1, phi0, phi1 = get_filter(base, k)
        h0r = h0 @ phi0
        g0r = g0 @ phi0
        h1r = h1 @ phi1
        g1r = g1 @ phi1

        h0r[np.abs(h0r) < 1e-8] = 0
        h1r[np.abs(h1r) < 1e-8] = 0
        g0r[np.abs(g0r) < 1e-8] = 0
        g1r[np.abs(g1r) < 1e-8] = 0
        self.max_item = 3

        self.attn1 = FourierCrossAttentionW(
            in_channels=in_channels,
            out_channels=out_channels,
            seq_len_q=seq_len_q,
            seq_len_kv=seq_len_kv,
            modes=modes,
            activation=activation,
            mode_select_method=mode_select_method,
        )
        self.attn2 = FourierCrossAttentionW(
            in_channels=in_channels,
            out_channels=out_channels,
            seq_len_q=seq_len_q,
            seq_len_kv=seq_len_kv,
            modes=modes,
            activation=activation,
            mode_select_method=mode_select_method,
        )
        self.attn3 = FourierCrossAttentionW(
            in_channels=in_channels,
            out_channels=out_channels,
            seq_len_q=seq_len_q,
            seq_len_kv=seq_len_kv,
            modes=modes,
            activation=activation,
            mode_select_method=mode_select_method,
        )
        self.attn4 = FourierCrossAttentionW(
            in_channels=in_channels,
            out_channels=out_channels,
            seq_len_q=seq_len_q,
            seq_len_kv=seq_len_kv,
            modes=modes,
            activation=activation,
            mode_select_method=mode_select_method,
        )
        self.T0 = nn.Linear(k, k)
        self.register_buffer("ec_s", torch.Tensor(np.concatenate((h0.T, h1.T), axis=0)))
        self.register_buffer("ec_d", torch.Tensor(np.concatenate((g0.T, g1.T), axis=0)))

        self.register_buffer("rc_e", torch.Tensor(np.concatenate((h0r, g0r), axis=0)))
        self.register_buffer("rc_o", torch.Tensor(np.concatenate((h1r, g1r), axis=0)))

        self.Lk = nn.Linear(ich, c * k)
        self.Lq = nn.Linear(ich, c * k)
        self.Lv = nn.Linear(ich, c * k)
        self.out = nn.Linear(c * k, ich)
        self.modes1 = modes

    def forward(self, q, k, v, mask=None):
        batch_size, count, num_heads, head_dim = q.shape  # (B, N, H, E) torch.Size([3, 768, 8, 2])
        _, source_length, _, _ = k.shape  # (B, S, H, E) torch.Size([3, 96, 8, 2])

        q = q.view(q.shape[0], q.shape[1], -1)
        k = k.view(k.shape[0], k.shape[1], -1)
        v = v.view(v.shape[0], v.shape[1], -1)
        q = self.Lq(q)
        q = q.view(q.shape[0], q.shape[1], self.c, self.k)
        k = self.Lk(k)
        k = k.view(k.shape[0], k.shape[1], self.c, self.k)
        v = self.Lv(v)
        v = v.view(v.shape[0], v.shape[1], self.c, self.k)

        if count > source_length:
            zeros = torch.zeros_like(q[:, : (count - source_length), :]).float()
            v = torch.cat([v, zeros], dim=1)
            k = torch.cat([k, zeros], dim=1)
        else:
            v = v[:, :count, :, :]
            k = k[:, :count, :, :]

        ns = math.floor(np.log2(count))
        nl = pow(2, math.ceil(np.log2(count)))
        extra_q = q[:, 0 : nl - count, :, :]
        extra_k = k[:, 0 : nl - count, :, :]
        extra_v = v[:, 0 : nl - count, :, :]
        q = torch.cat([q, extra_q], 1)
        k = torch.cat([k, extra_k], 1)
        v = torch.cat([v, extra_v], 1)

        ud_q = torch.jit.annotate(list[tuple[Tensor]], [])
        ud_k = torch.jit.annotate(list[tuple[Tensor]], [])
        ud_v = torch.jit.annotate(list[tuple[Tensor]], [])

        us_q = torch.jit.annotate(list[Tensor], [])
        us_k = torch.jit.annotate(list[Tensor], [])
        us_v = torch.jit.annotate(list[Tensor], [])

        details = torch.jit.annotate(list[Tensor], [])
        smooth = torch.jit.annotate(list[Tensor], [])

        # decompose
        for _ in range(ns - self.L):
            # print('q shape',q.shape)
            d, q = self.wavelet_transform(q)
            ud_q += [(d, q)]
            us_q += [d]
        for _ in range(ns - self.L):
            d, k = self.wavelet_transform(k)
            ud_k += [(d, k)]
            us_k += [d]
        for _ in range(ns - self.L):
            d, v = self.wavelet_transform(v)
            ud_v += [(d, v)]
            us_v += [d]
        for i in range(ns - self.L):
            dk, sk = ud_k[i], us_k[i]
            dq, sq = ud_q[i], us_q[i]
            dv, sv = ud_v[i], us_v[i]
            details += [
                self.attn1(dq[0], dk[0], dv[0], mask)[0] + self.attn2(dq[1], dk[1], dv[1], mask)[0]
            ]
            smooth += [self.attn3(sq, sk, sv, mask)[0]]
        v = self.attn4(q, k, v, mask)[0]

        # reconstruct
        for i in range(ns - 1 - self.L, -1, -1):
            v = v + smooth[i]
            v = torch.cat((v, details[i]), -1)
            v = self.evenOdd(v)
        v = self.out(v[:, :count, :, :].contiguous().view(batch_size, count, -1))
        return (v.contiguous(), None)

    def wavelet_transform(self, x):
        xa = torch.cat(
            [
                x[:, ::2, :, :],
                x[:, 1::2, :, :],
            ],
            -1,
        )
        d = torch.matmul(xa, self.ec_d)
        s = torch.matmul(xa, self.ec_s)
        return d, s

    def even_odd(self, x):
        batch_size, count, c, ich = x.shape  # (B, N, c, k)
        assert ich == 2 * self.k
        x_e = torch.matmul(x, self.rc_e)
        x_o = torch.matmul(x, self.rc_o)

        x = torch.zeros(batch_size, count * 2, c, self.k, device=x.device)
        x[..., ::2, :, :] = x_e
        x[..., 1::2, :, :] = x_o
        return x


class FourierCrossAttentionW(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        seq_len_q,
        seq_len_kv,
        modes=16,
        activation="tanh",
        mode_select_method="random",
    ):
        super().__init__()
        print("corss fourier correlation used!")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes
        self.activation = activation

    def compl_mul1d(self, order, x, weights):
        x_flag = True
        w_flag = True
        if not torch.is_complex(x):
            x_flag = False
            x = torch.complex(x, torch.zeros_like(x).to(x.device))
        if not torch.is_complex(weights):
            w_flag = False
            weights = torch.complex(weights, torch.zeros_like(weights).to(weights.device))
        if x_flag or w_flag:
            return torch.complex(
                torch.einsum(order, x.real, weights.real)
                - torch.einsum(order, x.imag, weights.imag),
                torch.einsum(order, x.real, weights.imag)
                + torch.einsum(order, x.imag, weights.real),
            )
        else:
            return torch.einsum(order, x.real, weights.real)

    def forward(self, q, k, v, mask):
        batch_size, length, head_dim, num_heads = q.shape

        xq = q.permute(0, 3, 2, 1)  # size = [B, H, E, L] torch.Size([3, 8, 64, 512])
        xk = k.permute(0, 3, 2, 1)
        xv = v.permute(0, 3, 2, 1)
        self.index_q = list(range(0, min(int(length // 2), self.modes1)))
        self.index_k_v = list(range(0, min(int(xv.shape[3] // 2), self.modes1)))

        # Compute Fourier coefficients
        xq_ft_ = torch.zeros(
            batch_size, num_heads, head_dim, len(self.index_q), device=xq.device, dtype=torch.cfloat
        )
        xq_ft = torch.fft.rfft(xq, dim=-1)
        for i, j in enumerate(self.index_q):
            xq_ft_[:, :, :, i] = xq_ft[:, :, :, j]

        xk_ft_ = torch.zeros(
            batch_size,
            num_heads,
            head_dim,
            len(self.index_k_v),
            device=xq.device,
            dtype=torch.cfloat,
        )
        xk_ft = torch.fft.rfft(xk, dim=-1)
        for i, j in enumerate(self.index_k_v):
            xk_ft_[:, :, :, i] = xk_ft[:, :, :, j]
        xqk_ft = self.compl_mul1d("bhex,bhey->bhxy", xq_ft_, xk_ft_)
        if self.activation == "tanh":
            xqk_ft = torch.complex(xqk_ft.real.tanh(), xqk_ft.imag.tanh())
        elif self.activation == "softmax":
            xqk_ft = torch.softmax(abs(xqk_ft), dim=-1)
            xqk_ft = torch.complex(xqk_ft, torch.zeros_like(xqk_ft))
        else:
            raise Exception(f"{self.activation} actiation function is not implemented")
        xqkv_ft = self.compl_mul1d("bhxy,bhey->bhex", xqk_ft, xk_ft_)

        xqkvw = xqkv_ft
        out_ft = torch.zeros(
            batch_size, num_heads, head_dim, length // 2 + 1, device=xq.device, dtype=torch.cfloat
        )
        for i, j in enumerate(self.index_q):
            out_ft[:, :, :, j] = xqkvw[:, :, :, i]

        out = torch.fft.irfft(out_ft / self.in_channels / self.out_channels, n=xq.size(-1)).permute(
            0, 3, 2, 1
        )
        # size = [B, L, H, E]
        return (out, None)


class SparseKernelFT1d(nn.Module):
    def __init__(self, k, alpha, c=1, nl=1, initializer=None, **kwargs):
        super().__init__()

        self.modes1 = alpha
        self.scale = 1 / (c * k * c * k)
        self.weights1 = nn.Parameter(
            self.scale * torch.rand(c * k, c * k, self.modes1, dtype=torch.float)
        )
        self.weights2 = nn.Parameter(
            self.scale * torch.rand(c * k, c * k, self.modes1, dtype=torch.float)
        )
        self.weights1.requires_grad = True
        self.weights2.requires_grad = True
        self.k = k

    def compl_mul1d(self, order, x, weights):
        x_flag = True
        w_flag = True
        if not torch.is_complex(x):
            x_flag = False
            x = torch.complex(x, torch.zeros_like(x).to(x.device))
        if not torch.is_complex(weights):
            w_flag = False
            weights = torch.complex(weights, torch.zeros_like(weights).to(weights.device))
        if x_flag or w_flag:
            return torch.complex(
                torch.einsum(order, x.real, weights.real)
                - torch.einsum(order, x.imag, weights.imag),
                torch.einsum(order, x.real, weights.imag)
                + torch.einsum(order, x.imag, weights.real),
            )
        else:
            return torch.einsum(order, x.real, weights.real)

    def forward(self, x):
        batch_size, count, c, k = x.shape  # (B, N, c, k)

        x = x.view(batch_size, count, -1)
        x = x.permute(0, 2, 1)
        x_fft = torch.fft.rfft(x)
        # Multiply relevant Fourier modes
        modes = min(self.modes1, count // 2 + 1)
        out_ft = torch.zeros(batch_size, c * k, count // 2 + 1, device=x.device, dtype=torch.cfloat)
        out_ft[:, :, :modes] = self.compl_mul1d(
            "bix,iox->box",
            x_fft[:, :, :modes],
            torch.complex(self.weights1, self.weights2)[:, :, :modes],
        )
        x = torch.fft.irfft(out_ft, n=count)
        x = x.permute(0, 2, 1).view(batch_size, count, c, k)
        return x


# ##
@legacy_methods(evenOdd="even_odd")
class MWTCZ1d(nn.Module):
    @legacy_keywords(L="level")
    def __init__(self, k=3, alpha=64, level=0, c=1, base="legendre", initializer=None, **kwargs):
        super().__init__()

        self.k = k
        self.L = level
        h0, h1, g0, g1, phi0, phi1 = get_filter(base, k)
        h0r = h0 @ phi0
        g0r = g0 @ phi0
        h1r = h1 @ phi1
        g1r = g1 @ phi1

        h0r[np.abs(h0r) < 1e-8] = 0
        h1r[np.abs(h1r) < 1e-8] = 0
        g0r[np.abs(g0r) < 1e-8] = 0
        g1r[np.abs(g1r) < 1e-8] = 0
        self.max_item = 3

        self.A = SparseKernelFT1d(k, alpha, c)
        self.B = SparseKernelFT1d(k, alpha, c)
        self.C = SparseKernelFT1d(k, alpha, c)

        self.T0 = nn.Linear(k, k)

        self.register_buffer("ec_s", torch.Tensor(np.concatenate((h0.T, h1.T), axis=0)))
        self.register_buffer("ec_d", torch.Tensor(np.concatenate((g0.T, g1.T), axis=0)))

        self.register_buffer("rc_e", torch.Tensor(np.concatenate((h0r, g0r), axis=0)))
        self.register_buffer("rc_o", torch.Tensor(np.concatenate((h1r, g1r), axis=0)))

    def forward(self, x):
        batch_size, count, c, k = x.shape  # (B, N, k)
        ns = math.floor(np.log2(count))
        nl = pow(2, math.ceil(np.log2(count)))
        extra_x = x[:, 0 : nl - count, :, :]
        x = torch.cat([x, extra_x], 1)
        details = torch.jit.annotate(list[Tensor], [])
        smooth = torch.jit.annotate(list[Tensor], [])
        for _ in range(ns - self.L):
            d, x = self.wavelet_transform(x)
            details += [self.A(d) + self.B(x)]
            smooth += [self.C(d)]
        x = self.T0(x)  # coarsest scale transform

        #        reconstruct
        for i in range(ns - 1 - self.L, -1, -1):
            x = x + smooth[i]
            x = torch.cat((x, details[i]), -1)
            x = self.evenOdd(x)
        x = x[:, :count, :, :]

        return x

    def wavelet_transform(self, x):
        xa = torch.cat(
            [
                x[:, ::2, :, :],
                x[:, 1::2, :, :],
            ],
            -1,
        )
        d = torch.matmul(xa, self.ec_d)
        s = torch.matmul(xa, self.ec_s)
        return d, s

    def even_odd(self, x):

        batch_size, count, c, ich = x.shape  # (B, N, c, k)
        assert ich == 2 * self.k
        x_e = torch.matmul(x, self.rc_e)
        x_o = torch.matmul(x, self.rc_o)

        x = torch.zeros(batch_size, count * 2, c, self.k, device=x.device)
        x[..., ::2, :, :] = x_e
        x[..., 1::2, :, :] = x_o
        return x


MWT_CZ1d = MWTCZ1d  # Backward-compatible name


# Old checkpoints and notebooks may still look up these exported symbols.
globals().update({"legendreDer": legendre_der, "sparseKernelFT1d": SparseKernelFT1d})
