"""Згортка через im2col + GEMM (Chellapilla et al., 2006; Caffe, cuDNN).

Ідея: кожне вікно входу C×KH×KW розгортається в рядок матриці («image to
columns»). Тоді згортка зводиться до одного множення матриць (GEMM):

    cols:    (N*OH*OW, C*KH*KW)
    kernels: (C*KH*KW, OC)
    y = cols @ kernels -> (N*OH*OW, OC)

Перевага: GEMM реалізований в оптимізованих BLAS-бібліотеках (кеш-блокування,
SIMD, багатопотоковість). Недолік: матриця cols займає приблизно в KH*KW разів
більше пам'яті, ніж сам вхід, бо кожен піксель дублюється в кількох вікнах.
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .base import Conv2DBase


def im2col(x: np.ndarray, kh: int, kw: int, sh: int = 1, sw: int = 1) -> np.ndarray:
    """Розгортає вхід (N, C, H, W) у матрицю вікон (N*OH*OW, C*KH*KW).

    ``sliding_window_view`` створює представлення без копіювання, а ``reshape``
    після транспонування фізично копіює дані — саме тут виникає перевитрата пам'яті.
    """
    n, c, _, _ = x.shape
    windows = sliding_window_view(x, (kh, kw), axis=(2, 3))[:, :, ::sh, ::sw]
    # windows: (N, C, OH, OW, KH, KW) -> (N, OH, OW, C, KH, KW)
    oh, ow = windows.shape[2], windows.shape[3]
    cols = windows.transpose(0, 2, 3, 1, 4, 5).reshape(n * oh * ow, c * kh * kw)
    return cols


class Im2ColConv(Conv2DBase):
    """Згортка як множення матриць після перетворення im2col."""

    name = "im2col"
    title = "im2col + GEMM"

    def _compute(self, x, w, sh, sw):
        n = x.shape[0]
        oc, c, kh, kw = w.shape
        cols = im2col(x, kh, kw, sh, sw)
        oh = (x.shape[2] - kh) // sh + 1
        ow = (x.shape[3] - kw) // sw + 1
        kernels = w.reshape(oc, c * kh * kw).T  # (C*KH*KW, OC)
        y = cols @ kernels  # GEMM: (N*OH*OW, OC)
        return y.reshape(n, oh, ow, oc).transpose(0, 3, 1, 2)
