"""Бібліотечні еталони: згортка PyTorch на CPU і на GPU (cuDNN).

Ці «алгоритми» не є власними реалізаціями (``own = False``). Вони потрібні, щоб
порівняти власні реалізації з промисловими бібліотеками:
  * ``torch_cpu`` — PyTorch на CPU (бібліотека oneDNN / власні ядра PyTorch);
  * ``torch_cuda`` — PyTorch на GPU, тобто NVIDIA cuDNN.

Для cuDNN увімкнено ``cudnn.benchmark``: бібліотека сама пробує кілька своїх
алгоритмів (GEMM, FFT, Winograd тощо) і обирає найшвидший для кожної форми шару.
"""

from __future__ import annotations

import numpy as np

from .base import Conv2DBase, to_pair

try:
    import torch
    import torch.nn.functional as F

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    TORCH_AVAILABLE = False


class TorchConv(Conv2DBase):
    """Спільна частина для еталонів PyTorch."""

    own = False
    torch_device = "cpu"

    def to_device(self, a):
        return torch.from_numpy(np.ascontiguousarray(a)).to(self.torch_device)

    def to_host(self, a):
        return a.detach().cpu().numpy()

    def forward(self, x, w, b=None, stride=1, padding=0):
        sh, sw = to_pair(stride, "stride")
        ph, pw = to_pair(padding, "padding")
        self._validate(tuple(x.shape), tuple(w.shape), None if b is None else tuple(b.shape),
                       sh, sw, ph, pw)
        with torch.no_grad():
            return F.conv2d(x, w, b, stride=(sh, sw), padding=(ph, pw))

    __call__ = forward

    def _compute(self, x, w, sh, sw):  # pragma: no cover - не використовується
        raise NotImplementedError


class TorchCPUConv(TorchConv):
    name = "torch_cpu"
    title = "PyTorch (CPU)"
    device = "cpu"

    @classmethod
    def is_available(cls):
        return TORCH_AVAILABLE


class TorchCUDAConv(TorchConv):
    name = "torch_cuda"
    title = "PyTorch cuDNN (GPU)"
    device = "gpu"
    torch_device = "cuda"

    def __init__(self):
        torch.backends.cudnn.benchmark = True

    @classmethod
    def is_available(cls):
        return TORCH_AVAILABLE and torch.cuda.is_available()

    def synchronize(self):
        torch.cuda.synchronize()
