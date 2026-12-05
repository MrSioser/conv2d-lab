"""Реалізації двовимірної згортки та реєстр алгоритмів."""

from __future__ import annotations

from typing import Dict, List, Optional, Type

from .base import Conv2DBase, output_size
from .direct import DirectConv, DirectNumba
from .fft import FFTConv
from .gpu import DirectCUDA, FFTCUDA, Im2ColCUDA, WinogradCUDA
from .im2col import Im2ColConv, im2col
from .torch_ref import TorchCPUConv, TorchCUDAConv
from .winograd import WinogradConv

#: Реєстр усіх алгоритмів: машинна назва -> клас.
ALGORITHMS: Dict[str, Type[Conv2DBase]] = {
    cls.name: cls
    for cls in (
        # власні, CPU
        DirectConv, DirectNumba, Im2ColConv, FFTConv, WinogradConv,
        # власні, GPU
        DirectCUDA, Im2ColCUDA, FFTCUDA, WinogradCUDA,
        # бібліотечні еталони
        TorchCPUConv, TorchCUDAConv,
    )
}


def get_algorithm(name: str) -> Conv2DBase:
    """Створює екземпляр алгоритму за його назвою."""
    try:
        cls = ALGORITHMS[name]
    except KeyError:
        raise KeyError(f"Невідомий алгоритм '{name}'. Доступні: {', '.join(ALGORITHMS)}") from None
    if not cls.is_available():
        raise RuntimeError(f"Алгоритм '{name}' недоступний у цьому середовищі (немає GPU чи бібліотеки)")
    return cls()


def list_algorithms(device: Optional[str] = None, own: Optional[bool] = None,
                    available_only: bool = True) -> List[str]:
    """Назви алгоритмів з фільтрами за пристроєм ("cpu"/"gpu") і типом (власний/бібліотечний)."""
    names = []
    for name, cls in ALGORITHMS.items():
        if device is not None and cls.device != device:
            continue
        if own is not None and cls.own != own:
            continue
        if available_only and not cls.is_available():
            continue
        names.append(name)
    return names


__all__ = [
    "ALGORITHMS",
    "Conv2DBase",
    "DirectCUDA",
    "DirectConv",
    "DirectNumba",
    "FFTCUDA",
    "FFTConv",
    "Im2ColCUDA",
    "Im2ColConv",
    "TorchCPUConv",
    "TorchCUDAConv",
    "WinogradCUDA",
    "WinogradConv",
    "get_algorithm",
    "im2col",
    "list_algorithms",
    "output_size",
]
