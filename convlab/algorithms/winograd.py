"""Згортка за алгоритмом Винограда F(2×2, 3×3) (Lavin & Gray, 2016).

Алгоритми мінімальної фільтрації Винограда зменшують кількість множень ціною
додаткових додавань. Для F(2×2, 3×3) вихідний блок 2×2 обчислюється з блоку входу
4×4 за 16 множень замість 36 (у 2,25 раза менше):

    Y = Aᵀ [ (G g Gᵀ) ⊙ (Bᵀ d B) ] A

де g — ядро 3×3, d — блок входу 4×4, ⊙ — поелементний добуток, а Bᵀ, G, Aᵀ —
сталі матриці перетворень. Сума по вхідних каналах для кожної з 16 позицій
зводиться до множення матриць (16 незалежних GEMM), як у бібліотеках cuDNN і
MKL-DNN.

Усі три перетворення (ядер, блоків входу, блоків виходу) записано через добуток
Кронекера як множення матриць, тож увесь алгоритм складається з операцій BLAS і
однаково працює на CPU (NumPy) і GPU (CuPy, див. ``WinogradCUDA``).

Обмеження: лише ядра 3×3 і stride 1. Для F(2×2, 3×3) числова похибка близька до
прямої згортки; для більших блоків (F(4×4, 3×3) тощо) вона зростає через більші
коефіцієнти матриць перетворень.
"""

from __future__ import annotations

import numpy as np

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


# Двовимірні перетворення через добуток Кронекера: для блоку X розміром a×b
# вираз L X Rᵀ дорівнює (L ⊗ R) · vec(X). Тоді перетворення всіх блоків (або всіх
# ядер) одночасно — це одне множення матриць, яке виконує BLAS.
KRON_G = np.kron(G, G)        # (16, 9):  U = G g Gᵀ
KRON_BT = np.kron(B_T, B_T)   # (16, 16): V = Bᵀ d B
KRON_AT = np.kron(A_T, A_T)   # (4, 16):  Y = Aᵀ M A


def transform_kernels(w, xp=np):
    """U = G g Gᵀ для всіх ядер: (OC, C, 3, 3) -> (16, OC, C).

    Перша вісь — позиція (i, j) у блоці 4×4, тобто результат одразу має
    форму, потрібну для 16 множень матриць.
    """
    oc, c = w.shape[:2]
    w9 = w.transpose(2, 3, 0, 1).reshape(9, oc * c)
    return (xp.asarray(KRON_G, dtype=w.dtype) @ w9).reshape(16, oc, c)


def winograd_f2x3(x, w, xp=np):
    """Згортка F(2×2, 3×3) доповненого входу x (N, C, H, W) з ядрами w (OC, C, 3, 3).

    ``xp`` — модуль масивів: numpy (CPU) або cupy (GPU).
    """
    dtype = x.dtype
    n, c, h, wd = x.shape
    oc = w.shape[0]
    oh, ow = h - 2, wd - 2
    th, tw = -(-oh // 2), -(-ow // 2)  # кількість блоків 2×2 (округлення вгору)
    p = n * th * tw

    # Доповнюємо вхід справа/знизу, щоб він ділився на блоки без залишку.
    x = xp.ascontiguousarray(xp.pad(x, ((0, 0), (0, 0), (0, 2 * th + 2 - h), (0, 2 * tw + 2 - wd))))

    # Блоки входу 4×4 з кроком 2 (перекриваються на 2 пікселі) як представлення
    # без копіювання: (N, C, TH, TW, 4, 4). Далі — матриця (16, C·P), де стовпці —
    # блоки, рядки — 16 елементів блоку (тут дані копіюються).
    s_n, s_c, s_h, s_w = x.strides
    d = xp.lib.stride_tricks.as_strided(
        x, shape=(n, c, th, tw, 4, 4), strides=(s_n, s_c, 2 * s_h, 2 * s_w, s_h, s_w))
    d = d.transpose(4, 5, 1, 0, 2, 3).reshape(16, c * p)

    v = (xp.asarray(KRON_BT, dtype=dtype) @ d).reshape(16, c, p)   # V = Bᵀ d B
    u = transform_kernels(w, xp)                                     # U = G g Gᵀ, (16, OC, C)

    # 16 GEMM: для кожної позиції блоку сумуємо по вхідних каналах.
    m = xp.matmul(u, v)                                              # (16, OC, P)

    y = xp.asarray(KRON_AT, dtype=dtype) @ m.reshape(16, oc * p)     # Y = Aᵀ M A, (4, OC·P)
    y = y.reshape(2, 2, oc, n, th, tw).transpose(3, 2, 4, 0, 5, 1)  # (N, OC, TH, 2, TW, 2)
    return y.reshape(n, oc, 2 * th, 2 * tw)[:, :, :oh, :ow]


class WinogradConv(Conv2DBase):
    """Згортка Винограда F(2×2, 3×3) на CPU."""

    name = "winograd"
    title = "Winograd F(2×2, 3×3)"

    def supports(self, x_shape, w_shape, stride=1, padding=0):
        return tuple(w_shape[2:]) == (3, 3) and to_pair(stride, "stride") == (1, 1)

    def _compute(self, x, w, sh, sw):
        return winograd_f2x3(x, w, np)
