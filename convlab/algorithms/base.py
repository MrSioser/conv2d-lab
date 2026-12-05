"""Базовий клас для всіх реалізацій двовимірної згортки.

Угоди, спільні для всіх алгоритмів (збігаються з PyTorch):
  * вхід ``x`` має форму (N, C, H, W): батч, канали, висота, ширина;
  * ваги ``w`` мають форму (OC, C, KH, KW): вихідні канали, вхідні канали, розмір ядра;
  * зсув ``b`` (необов'язковий) має форму (OC,);
  * обчислюється взаємна кореляція (як у більшості фреймворків глибокого навчання),
    тобто ядро не перевертається;
  * вихід має форму (N, OC, OH, OW), де
    OH = (H + 2 * pad_h - KH) // stride_h + 1, аналогічно для OW.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Tuple, Union

import numpy as np

IntPair = Union[int, Tuple[int, int]]


def to_pair(value: IntPair, name: str) -> Tuple[int, int]:
    """Перетворює ціле число або пару чисел на пару (h, w)."""
    if isinstance(value, (int, np.integer)):
        pair = (int(value), int(value))
    else:
        pair = tuple(int(v) for v in value)
        if len(pair) != 2:
            raise ValueError(f"{name} має бути числом або парою чисел, отримано {value!r}")
    return pair  # type: ignore[return-value]


def output_size(size: int, kernel: int, stride: int, pad: int) -> int:
    """Розмір виходу згортки вздовж однієї осі."""
    return (size + 2 * pad - kernel) // stride + 1


class Conv2DBase(ABC):
    """Абстрактна реалізація 2D-згортки.

    Нащадки реалізують лише метод :meth:`_compute`, який отримує вже доповнений
    нулями (padded) вхід. Перевірка аргументів, доповнення та додавання зсуву
    виконуються тут, тому всі алгоритми поводяться однаково.
    """

    #: Коротка машинна назва (використовується в БД і конфігураціях).
    name: str = "base"
    #: Назва для інтерфейсу та звіту.
    title: str = "Базовий клас"
    #: Пристрій, на якому виконуються обчислення.
    device: str = "cpu"

    def supports(self, x_shape, w_shape, stride: IntPair = 1, padding: IntPair = 0) -> bool:
        """Чи може алгоритм обчислити згортку з такими параметрами."""
        return True

    def forward(
        self,
        x: np.ndarray,
        w: np.ndarray,
        b: np.ndarray | None = None,
        stride: IntPair = 1,
        padding: IntPair = 0,
    ) -> np.ndarray:
        """Обчислює згортку ``x`` з ядрами ``w`` і додає зсув ``b``."""
        x = np.asarray(x)
        w = np.asarray(w)
        sh, sw = to_pair(stride, "stride")
        ph, pw = to_pair(padding, "padding")
        self._validate(x, w, b, sh, sw, ph, pw)
        if not self.supports(x.shape, w.shape, (sh, sw), (ph, pw)):
            raise NotImplementedError(
                f"Алгоритм '{self.name}' не підтримує параметри: ядро {w.shape[2:]}, "
                f"stride {(sh, sw)}, padding {(ph, pw)}"
            )

        # Усі обчислення ведемо в типі входу (float32 або float64).
        dtype = np.result_type(x.dtype, w.dtype, np.float32)
        x = x.astype(dtype, copy=False)
        w = w.astype(dtype, copy=False)

        if ph or pw:
            x = np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)))

        y = self._compute(np.ascontiguousarray(x), np.ascontiguousarray(w), sh, sw)

        if b is not None:
            y = y + np.asarray(b, dtype=dtype).reshape(1, -1, 1, 1)
        return np.ascontiguousarray(y, dtype=dtype)

    __call__ = forward

    @abstractmethod
    def _compute(self, x: np.ndarray, w: np.ndarray, sh: int, sw: int) -> np.ndarray:
        """Згортка вже доповненого входу (padding = 0)."""

    @staticmethod
    def _validate(x, w, b, sh, sw, ph, pw) -> None:
        if x.ndim != 4:
            raise ValueError(f"Вхід має бути 4-вимірним (N, C, H, W), отримано форму {x.shape}")
        if w.ndim != 4:
            raise ValueError(f"Ваги мають бути 4-вимірними (OC, C, KH, KW), отримано форму {w.shape}")
        if x.shape[1] != w.shape[1]:
            raise ValueError(
                f"Кількість вхідних каналів не збігається: вхід {x.shape[1]}, ваги {w.shape[1]}"
            )
        if sh < 1 or sw < 1:
            raise ValueError("stride має бути не меншим за 1")
        if ph < 0 or pw < 0:
            raise ValueError("padding не може бути від'ємним")
        if b is not None and np.asarray(b).shape != (w.shape[0],):
            raise ValueError(f"Зсув має форму ({w.shape[0]},), отримано {np.asarray(b).shape}")
        kh, kw = w.shape[2:]
        if x.shape[2] + 2 * ph < kh or x.shape[3] + 2 * pw < kw:
            raise ValueError("Ядро більше за доповнений вхід")

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r}, device={self.device!r})"
