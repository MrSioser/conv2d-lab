"""Згортка за алгоритмом Винограда F(2×2, 3×3) (Lavin & Gray, 2016).

Алгоритми мінімальної фільтрації Винограда зменшують кількість множень ціною
додаткових додавань. Для F(2×2, 3×3) вихідний блок 2×2 обчислюється з блоку входу
4×4 за 16 множень замість 36 (у 2,25 раза менше):

    Y = Aᵀ [ (G g Gᵀ) ⊙ (Bᵀ d B) ] A

де g — ядро 3×3, d — блок входу 4×4, ⊙ — поелементний добуток, а Bᵀ, G, Aᵀ —
сталі матриці перетворень. Перетворення ядер (U = G g Gᵀ) виконується один раз,
а сума по вхідних каналах для кожної з 16 позицій зводиться до множення матриць
(16 незалежних GEMM), як у бібліотеках cuDNN і MKL-DNN.

Обмеження: лише ядра 3×3 і stride 1. У float32 похибка помітно більша, ніж у
прямої згортки, через дробові коефіцієнти матриці G.
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .base import Conv2DBase, to_pair

# Матриці перетворень для F(2×2, 3×3).
B_T = np.array(
    [
        [1, 0, -1, 0],
        [0, 1, 1, 0],
        [0, -1, 1, 0],
        [0, 1, 0, -1],
    ],
    dtype=np.float64,
)
G = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.5, 0.5, 0.5],
        [0.5, -0.5, 0.5],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)
A_T = np.array(
    [
        [1, 1, 1, 0],
        [0, 1, -1, -1],
    ],
    dtype=np.float64,
)


def transform_kernels(w: np.ndarray) -> np.ndarray:
    """U = G g Gᵀ для всіх ядер: (OC, C, 3, 3) -> (OC, C, 4, 4)."""
    g = G.astype(w.dtype)
    return np.einsum("ij,ocjk,lk->ocil", g, w, g, optimize=True)


class WinogradConv(Conv2DBase):
    """Згортка Винограда F(2×2, 3×3)."""

    name = "winograd"
    title = "Winograd F(2×2, 3×3)"

    def supports(self, x_shape, w_shape, stride=1, padding=0):
        return tuple(w_shape[2:]) == (3, 3) and to_pair(stride, "stride") == (1, 1)

    def _compute(self, x, w, sh, sw):
        dtype = x.dtype
        n, c, h, wd = x.shape
        oc = w.shape[0]
        oh, ow = h - 2, wd - 2
        th, tw = -(-oh // 2), -(-ow // 2)  # кількість блоків 2×2 (округлення вгору)

        # Доповнюємо вхід справа/знизу, щоб він ділився на блоки без залишку.
        x = np.pad(x, ((0, 0), (0, 0), (0, 2 * th + 2 - h), (0, 2 * tw + 2 - wd)))

        # Блоки входу 4×4 з кроком 2 (перекриваються на 2 пікселі): (N, C, TH, TW, 4, 4).
        d = sliding_window_view(x, (4, 4), axis=(2, 3))[:, :, ::2, ::2]

        bt = B_T.astype(dtype)
        at = A_T.astype(dtype)

        # V = Bᵀ d B для всіх блоків -> (N, C, TH, TW, 4, 4).
        v = np.einsum("ij,nctujk,lk->nctuil", bt, d, bt, optimize=True)
        u = transform_kernels(w)  # (OC, C, 4, 4)

        # 16 GEMM: для кожної позиції (i, j) блоку сумуємо по вхідних каналах.
        p = n * th * tw
        v_mat = v.transpose(4, 5, 1, 0, 2, 3).reshape(16, c, p)  # (16, C, P)
        u_mat = u.transpose(2, 3, 0, 1).reshape(16, oc, c)        # (16, OC, C)
        m = np.matmul(u_mat, v_mat)                                # (16, OC, P)
        m = m.reshape(4, 4, oc, n, th, tw).transpose(3, 2, 4, 5, 0, 1)  # (N, OC, TH, TW, 4, 4)

        # Y = Aᵀ M A -> блоки виходу 2×2.
        y = np.einsum("ij,notujk,lk->notuil", at, m, at, optimize=True)  # (N, OC, TH, TW, 2, 2)
        y = y.transpose(0, 1, 2, 4, 3, 5).reshape(n, oc, 2 * th, 2 * tw)
        return y[:, :, :oh, :ow]
