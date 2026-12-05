"""Пряма (наївна) згортка: обчислення безпосередньо за визначенням.

    y[n, o, i, j] = sum_{c, p, q} x[n, c, i*sh + p, j*sw + q] * w[o, c, p, q]

Складність: O(N * OC * OH * OW * C * KH * KW) множень.
"""

from __future__ import annotations

import numpy as np

from .base import Conv2DBase, output_size

try:  # Numba необов'язкова: без неї просто недоступний алгоритм DirectNumba.
    from numba import njit, prange

    NUMBA_AVAILABLE = True
except ImportError:  # pragma: no cover
    NUMBA_AVAILABLE = False


class DirectConv(Conv2DBase):
    """Пряма згортка на NumPy.

    Цикл у Python іде по кожній позиції вихідної карти (i, j). Для кожної позиції
    вирізається вікно входу розміром C×KH×KW і множиться скалярно на всі ядра
    одразу (``np.tensordot``). Це базова точка відліку: найпростіша реалізація.
    Її швидкість обмежена кількістю ітерацій циклу Python (OH×OW викликів), тому
    вона різко сповільнюється зі зростанням розміру карти ознак.
    """

    name = "direct"
    title = "Пряма згортка (NumPy)"

    def _compute(self, x, w, sh, sw):
        n, _, h, wd = x.shape
        oc, _, kh, kw = w.shape
        oh = output_size(h, kh, sh, 0)
        ow = output_size(wd, kw, sw, 0)
        y = np.empty((n, oc, oh, ow), dtype=x.dtype)
        for i in range(oh):
            r = i * sh
            for j in range(ow):
                c = j * sw
                window = x[:, :, r:r + kh, c:c + kw]  # (N, C, KH, KW)
                y[:, :, i, j] = np.tensordot(window, w, axes=([1, 2, 3], [1, 2, 3]))
        return y


if NUMBA_AVAILABLE:

    @njit(parallel=True, fastmath=True, cache=True)
    def _direct_numba_kernel(x, w, y, sh, sw):  # pragma: no cover - компілюється Numba
        n, c_in, _, _ = x.shape
        oc, _, kh, kw = w.shape
        _, _, oh, ow = y.shape
        # Паралелимо по парах (зразок, вихідний канал): вони незалежні.
        for t in prange(n * oc):
            b = t // oc
            o = t % oc
            y[b, o, :, :] = 0
            # Цикли по ядру винесено назовні: внутрішній цикл по j іде вздовж рядка
            # пам'яті, тому компілятор може векторизувати його (SIMD), а вага
            # w[o, c, p, q] читається один раз на весь прохід по карті.
            for c in range(c_in):
                for p in range(kh):
                    for q in range(kw):
                        wv = w[o, c, p, q]
                        for i in range(oh):
                            r = i * sh + p
                            for j in range(ow):
                                y[b, o, i, j] += x[b, c, r, j * sw + q] * wv


class DirectNumba(Conv2DBase):
    """Пряма згортка, скомпільована Numba у машинний код.

    Той самий алгоритм за визначенням (сім вкладених циклів), але без накладних
    витрат інтерпретатора Python і з паралелізмом по ядрах CPU (``prange``).
    Перший виклик повільний через JIT-компіляцію, тому в бенчмарках потрібен прогрів.
    """

    name = "direct_numba"
    title = "Пряма згортка (Numba)"

    def supports(self, x_shape, w_shape, stride=1, padding=0):
        return NUMBA_AVAILABLE

    def _compute(self, x, w, sh, sw):
        n, _, h, wd = x.shape
        oc, _, kh, kw = w.shape
        y = np.empty((n, oc, output_size(h, kh, sh, 0), output_size(wd, kw, sw, 0)), dtype=x.dtype)
        _direct_numba_kernel(x, w, y, sh, sw)
        return y
