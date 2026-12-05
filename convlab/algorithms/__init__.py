"""Реалізації двовимірної згортки та реєстр алгоритмів."""

from __future__ import annotations

from typing import Dict, List, Type

from .base import Conv2DBase, output_size
from .direct import DirectConv, DirectNumba
from .fft import FFTConv
from .im2col import Im2ColConv, im2col
from .winograd import WinogradConv

#: Реєстр CPU-алгоритмів: машинна назва -> клас.
ALGORITHMS: Dict[str, Type[Conv2DBase]] = {
    cls.name: cls
    for cls in (DirectConv, DirectNumba, Im2ColConv, FFTConv, WinogradConv)
}


def get_algorithm(name: str) -> Conv2DBase:
    """Створює екземпляр алгоритму за його назвою."""
    try:
        return ALGORITHMS[name]()
    except KeyError:
        raise KeyError(f"Невідомий алгоритм '{name}'. Доступні: {', '.join(ALGORITHMS)}") from None


def list_algorithms() -> List[str]:
    """Назви всіх зареєстрованих алгоритмів."""
    return list(ALGORITHMS)


__all__ = [
    "ALGORITHMS",
    "Conv2DBase",
    "DirectConv",
    "DirectNumba",
    "FFTConv",
    "Im2ColConv",
    "WinogradConv",
    "get_algorithm",
    "im2col",
    "list_algorithms",
    "output_size",
]
