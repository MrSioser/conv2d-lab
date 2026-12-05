"""Власні реалізації згортки на GPU (NVIDIA CUDA через бібліотеку CuPy).

  * ``direct_cuda`` — пряма згортка: власне CUDA-ядро, один потік GPU обчислює
    один елемент виходу;
  * ``im2col_cuda`` — власне CUDA-ядро im2col + множення матриць cuBLAS;
  * ``fft_cuda`` — FFT-згортка на cuFFT;
  * ``winograd_cuda`` — Winograd F(2×2, 3×3): той самий код, що й на CPU, але на CuPy/cuBLAS.

Ядра написано мовою CUDA C і компілюються під час першого виклику (NVRTC), тому в
бенчмарках потрібен прогрів. Обчислення на GPU асинхронні: для коректного
вимірювання часу після виклику потрібно :meth:`synchronize`.
"""

from __future__ import annotations

import numpy as np
from scipy.fft import next_fast_len

from .base import Conv2DBase, output_size
from .fft import _spectral_product
from .winograd import WinogradConv, winograd_f2x3

try:
    import cupy as cp

    CUPY_AVAILABLE = True
except ImportError:  # pragma: no cover
    cp = None
    CUPY_AVAILABLE = False

THREADS_PER_BLOCK = 256

_CUDA_SOURCE = r"""
// Пряма згортка: потік idx обчислює y[n, o, i, j].
template <typename T>
__device__ void direct_conv(const T* x, const T* w, T* y,
                            int N, int C, int H, int W,
                            int OC, int KH, int KW, int OH, int OW,
                            int SH, int SW) {
    long long idx = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    long long total = (long long)N * OC * OH * OW;
    if (idx >= total) return;
    int j = idx % OW;
    int i = (idx / OW) % OH;
    int o = (idx / ((long long)OW * OH)) % OC;
    int n = idx / ((long long)OW * OH * OC);
    T acc = 0;
    for (int c = 0; c < C; ++c) {
        const T* xc = x + ((long long)n * C + c) * H * W;
        const T* wc = w + ((long long)o * C + c) * KH * KW;
        for (int p = 0; p < KH; ++p) {
            const T* xrow = xc + (long long)(i * SH + p) * W + j * SW;
            for (int q = 0; q < KW; ++q) {
                acc += xrow[q] * wc[p * KW + q];
            }
        }
    }
    y[idx] = acc;
}

// im2col: потік idx заповнює один елемент матриці cols (N*OH*OW, C*KH*KW).
template <typename T>
__device__ void im2col(const T* x, T* cols,
                       int N, int C, int H, int W,
                       int KH, int KW, int OH, int OW, int SH, int SW) {
    long long idx = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    long long K = (long long)C * KH * KW;
    long long total = (long long)N * OH * OW * K;
    if (idx >= total) return;
    long long col = idx % K;
    long long row = idx / K;
    int q = col % KW;
    int p = (col / KW) % KH;
    int c = col / ((long long)KW * KH);
    int j = row % OW;
    int i = (row / OW) % OH;
    int n = row / ((long long)OW * OH);
    cols[idx] = x[(((long long)n * C + c) * H + i * SH + p) * W + j * SW + q];
}

extern "C" {
__global__ void direct_conv_f32(const float* x, const float* w, float* y, int N, int C, int H, int W,
                                int OC, int KH, int KW, int OH, int OW, int SH, int SW) {
    direct_conv<float>(x, w, y, N, C, H, W, OC, KH, KW, OH, OW, SH, SW);
}
__global__ void direct_conv_f64(const double* x, const double* w, double* y, int N, int C, int H, int W,
                                int OC, int KH, int KW, int OH, int OW, int SH, int SW) {
    direct_conv<double>(x, w, y, N, C, H, W, OC, KH, KW, OH, OW, SH, SW);
}
__global__ void im2col_f32(const float* x, float* cols, int N, int C, int H, int W,
                           int KH, int KW, int OH, int OW, int SH, int SW) {
    im2col<float>(x, cols, N, C, H, W, KH, KW, OH, OW, SH, SW);
}
__global__ void im2col_f64(const double* x, double* cols, int N, int C, int H, int W,
                           int KH, int KW, int OH, int OW, int SH, int SW) {
    im2col<double>(x, cols, N, C, H, W, KH, KW, OH, OW, SH, SW);
}
}
"""

_module = None


def _kernel(name: str):
    """Компілює модуль CUDA один раз і повертає ядро за назвою."""
    global _module
    if _module is None:
        _module = cp.RawModule(code=_CUDA_SOURCE, options=("-std=c++11",))
    return _module.get_function(name)


def _suffix(dtype) -> str:
    if dtype == np.float32:
        return "f32"
    if dtype == np.float64:
        return "f64"
    raise TypeError(f"Непідтримуваний тип даних для GPU: {dtype}")


def _grid(total: int):
    return ((total + THREADS_PER_BLOCK - 1) // THREADS_PER_BLOCK,)


class CuPyConvBase(Conv2DBase):
    """Спільна частина GPU-алгоритмів на CuPy."""

    device = "gpu"
    xp = cp

    @classmethod
    def is_available(cls):
        if not CUPY_AVAILABLE:
            return False
        try:
            return cp.cuda.runtime.getDeviceCount() > 0
        except Exception:  # немає драйвера або GPU
            return False

    def to_host(self, a):
        return cp.asnumpy(a)

    def synchronize(self):
        cp.cuda.Device().synchronize()


class DirectCUDA(CuPyConvBase):
    """Пряма згортка: власне CUDA-ядро, один потік на елемент виходу."""

    name = "direct_cuda"
    title = "Пряма згортка (CUDA)"

    def _compute(self, x, w, sh, sw):
        n, c, h, wd = x.shape
        oc, _, kh, kw = w.shape
        oh, ow = output_size(h, kh, sh, 0), output_size(wd, kw, sw, 0)
        y = cp.empty((n, oc, oh, ow), dtype=x.dtype)
        _kernel("direct_conv_" + _suffix(x.dtype))(
            _grid(y.size), (THREADS_PER_BLOCK,),
            (x, w, y, np.int32(n), np.int32(c), np.int32(h), np.int32(wd),
             np.int32(oc), np.int32(kh), np.int32(kw), np.int32(oh), np.int32(ow),
             np.int32(sh), np.int32(sw)),
        )
        return y


class Im2ColCUDA(CuPyConvBase):
    """im2col власним CUDA-ядром + множення матриць cuBLAS."""

    name = "im2col_cuda"
    title = "im2col + GEMM (CUDA)"

    def _compute(self, x, w, sh, sw):
        n, c, h, wd = x.shape
        oc, _, kh, kw = w.shape
        oh, ow = output_size(h, kh, sh, 0), output_size(wd, kw, sw, 0)
        k = c * kh * kw
        cols = cp.empty((n * oh * ow, k), dtype=x.dtype)
        _kernel("im2col_" + _suffix(x.dtype))(
            _grid(cols.size), (THREADS_PER_BLOCK,),
            (x, cols, np.int32(n), np.int32(c), np.int32(h), np.int32(wd),
             np.int32(kh), np.int32(kw), np.int32(oh), np.int32(ow), np.int32(sh), np.int32(sw)),
        )
        y = cols @ w.reshape(oc, k).T  # cuBLAS GEMM: (N*OH*OW, OC)
        return y.reshape(n, oh, ow, oc).transpose(0, 3, 1, 2)


class FFTCUDA(CuPyConvBase):
    """FFT-згортка на GPU (cuFFT). Алгоритм той самий, що й у FFTConv."""

    name = "fft_cuda"
    title = "FFT-згортка (CUDA)"

    def _compute(self, x, w, sh, sw):
        _, _, h, wd = x.shape
        _, _, kh, kw = w.shape
        fh = next_fast_len(h + kh - 1, real=True)
        fw = next_fast_len(wd + kw - 1, real=True)
        x_f = cp.fft.rfft2(x, s=(fh, fw))
        w_f = cp.fft.rfft2(w[:, :, ::-1, ::-1], s=(fh, fw))
        y_f = _spectral_product(x_f, w_f, cp)
        y_full = cp.fft.irfft2(y_f, s=(fh, fw))
        y = y_full[:, :, kh - 1:h, kw - 1:wd]
        return y[:, :, ::sh, ::sw].astype(x.dtype, copy=False)


class WinogradCUDA(CuPyConvBase):
    """Winograd F(2×2, 3×3) на GPU (перетворення й 16 GEMM виконує cuBLAS)."""

    name = "winograd_cuda"
    title = "Winograd F(2×2, 3×3) (CUDA)"
    supports = WinogradConv.supports

    def _compute(self, x, w, sh, sw):
        return winograd_f2x3(x, w, cp)
