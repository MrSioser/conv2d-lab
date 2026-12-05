"""Згортка через швидке перетворення Фур'є (Mathieu et al., 2013; Vasilache et al., 2014).

За теоремою про згортку, згортка в просторовій області дорівнює поелементному
добутку в частотній:

    x * k = IFFT( FFT(x) · FFT(k) )

Взаємна кореляція (те, що рахують нейромережі) — це згортка з перевернутим ядром.
Після оберненого перетворення з повної згортки вирізається «valid»-частина, а stride
реалізується проріджуванням результату.

Складність на одну пару каналів: O(H*W*log(H*W)) замість O(H*W*KH*KW), тому FFT
виграє для великих ядер і програє для малих (3×3), де накладні витрати
перетворень переважають. Окремо доводиться перетворювати кожне ядро (OC×C
перетворень за виклик), а stride > 1 не зменшує обсяг обчислень, бо спершу
рахується повна згортка. Додатковий мінус — великі комплексні проміжні масиви.
"""

from __future__ import annotations

import numpy as np
from scipy import fft as sfft

from .base import Conv2DBase


def _spectral_product(x_f, w_f, xp):
    """Σ_c X[n, c] · K[o, c] для кожної частоти як пакетне множення матриць.

    Для кожної частоти (x, y) це добуток матриць (N, C) @ (C, OC). Запис через
    ``matmul`` використовує BLAS (на GPU — cuBLAS) і швидший за ``einsum``.
    """
    n, c, fh, fw = x_f.shape
    oc = w_f.shape[0]
    a = x_f.transpose(2, 3, 0, 1).reshape(fh * fw, n, c)
    b = w_f.transpose(2, 3, 1, 0).reshape(fh * fw, c, oc)
    y = xp.matmul(a, b)  # (FH*FW, N, OC)
    return y.reshape(fh, fw, n, oc).transpose(2, 3, 0, 1)


class FFTConv(Conv2DBase):
    """Згортка через FFT (scipy.fft, дійсне перетворення rfft2)."""

    name = "fft"
    title = "FFT-згортка"

    def _compute(self, x, w, sh, sw):
        _, _, h, wd = x.shape
        _, _, kh, kw = w.shape
        # Розмір повної лінійної згортки, округлений до «зручної» для FFT довжини.
        fh = sfft.next_fast_len(h + kh - 1, real=True)
        fw = sfft.next_fast_len(wd + kw - 1, real=True)

        w_flipped = w[:, :, ::-1, ::-1]
        x_f = sfft.rfft2(x, s=(fh, fw), workers=-1)          # (N, C, FH, FW/2+1)
        w_f = sfft.rfft2(w_flipped, s=(fh, fw), workers=-1)  # (OC, C, FH, FW/2+1)

        # Добуток спектрів і сума по вхідних каналах.
        y_f = _spectral_product(x_f, w_f, np)
        y_full = sfft.irfft2(y_f, s=(fh, fw), workers=-1)

        # «valid»-частина повної згортки = взаємна кореляція без доповнення.
        y = y_full[:, :, kh - 1:h, kw - 1:wd]
        return y[:, :, ::sh, ::sw].astype(x.dtype, copy=False)
