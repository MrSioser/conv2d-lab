"""Згортка через швидке перетворення Фур'є (Mathieu et al., 2013; Vasilache et al., 2014).

За теоремою про згортку, згортка в просторовій області дорівнює поелементному
добутку в частотній:

    x * k = IFFT( FFT(x) · FFT(k) )

Взаємна кореляція (те, що рахують нейромережі) — це згортка з перевернутим ядром.
Після оберненого перетворення з повної згортки вирізається «valid»-частина, а stride
реалізується проріджуванням результату.

Складність на одну пару каналів: O(H*W*log(H*W)) замість O(H*W*KH*KW), тому FFT
виграє для великих ядер і програє для малих (3×3), де накладні витрати
перетворень переважають. Додатковий мінус — комплексні проміжні масиви й більша
числова похибка у float32.
"""

from __future__ import annotations

import numpy as np
from scipy import fft as sfft

from .base import Conv2DBase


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
        y_f = np.einsum("ncxy,ocxy->noxy", x_f, w_f, optimize=True)
        y_full = sfft.irfft2(y_f, s=(fh, fw), workers=-1)

        # «valid»-частина повної згортки = взаємна кореляція без доповнення.
        y = y_full[:, :, kh - 1:h, kw - 1:wd]
        return y[:, :, ::sh, ::sw].astype(x.dtype, copy=False)
