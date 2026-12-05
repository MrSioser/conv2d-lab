"""Базовий клас для всіх реалізацій двовимірної згортки.

Угоди, спільні для всіх алгоритмів (збігаються з PyTorch):
  * вхід ``x`` має форму (N, C, H, W): батч, канали, висота, ширина;
  * ваги ``w`` мають форму (OC, C, KH, KW): вихідні канали, вхідні канали, розмір ядра;
  * зсув ``b`` (необов'язковий) має форму (OC,);
  * обчислюється взаємна кореляція (як у більшості фреймворків глибокого навчання),
    тобто ядро не перевертається;
  * вихід має форму (N, OC, OH, OW), де
    OH = (H + 2 * pad_h - KH) // stride_h + 1, аналогічно для OW.

Один і той самий інтерфейс використовується для CPU (масиви NumPy) і GPU
(масиви CuPy або тензори PyTorch). Для цього кожен алгоритм має:
  * ``to_device`` / ``to_host`` — перенесення масиву NumPy на пристрій і назад;
  * ``synchronize`` — очікування завершення асинхронних обчислень на GPU
    (без цього вимірювання часу на GPU некоректне);
  * ``run_host`` — повний цикл «копіювання на пристрій → згортка → копіювання назад».
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Tuple, Union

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
    #: Пристрій, на якому виконуються обчислення: "cpu" або "gpu".
    device: str = "cpu"
    #: Чи є реалізація власною (False — бібліотечний еталон, напр. PyTorch/cuDNN).
    own: bool = True
    #: Модуль масивів: numpy для CPU, cupy для GPU.
    xp: Any = np

    # ------------------------------------------------------------------ пристрій
    @classmethod
    def is_available(cls) -> bool:
        """Чи можна використати алгоритм у поточному середовищі."""
        return True

    def to_device(self, a: np.ndarray):
        """Копіює масив NumPy на пристрій алгоритму."""
        return self.xp.asarray(a)

    def to_host(self, a) -> np.ndarray:
        """Копіює результат з пристрою в масив NumPy."""
        return np.asarray(a)

    def synchronize(self) -> None:
        """Чекає завершення обчислень на пристрої (для CPU нічого не робить)."""

    def run_host(self, x, w, b=None, stride: IntPair = 1, padding: IntPair = 0) -> np.ndarray:
        """Згортка для даних у пам'яті CPU, включно з копіюванням на пристрій і назад."""
        xd, wd = self.to_device(x), self.to_device(w)
        bd = None if b is None else self.to_device(b)
        y = self.forward(xd, wd, bd, stride=stride, padding=padding)
        return self.to_host(y)

    # ---------------------------------------------------------------- згортка
    def supports(self, x_shape, w_shape, stride: IntPair = 1, padding: IntPair = 0) -> bool:
        """Чи може алгоритм обчислити згортку з такими параметрами."""
        return True

    def forward(self, x, w, b=None, stride: IntPair = 1, padding: IntPair = 0):
        """Обчислює згортку ``x`` з ядрами ``w`` і додає зсув ``b``.

        Масиви мають бути на пристрої алгоритму (див. :meth:`to_device`);
        для CPU-алгоритмів це звичайні масиви NumPy.
        """
        xp = self.xp
        x = xp.asarray(x)
        w = xp.asarray(w)
        if b is not None:
            b = xp.asarray(b)
        sh, sw = to_pair(stride, "stride")
        ph, pw = to_pair(padding, "padding")
        self._validate(x.shape, w.shape, None if b is None else tuple(b.shape), sh, sw, ph, pw)
        if not self.supports(x.shape, w.shape, (sh, sw), (ph, pw)):
            raise NotImplementedError(
                f"Алгоритм '{self.name}' не підтримує параметри: ядро {tuple(w.shape[2:])}, "
                f"stride {(sh, sw)}, padding {(ph, pw)}"
            )

        # Усі обчислення ведемо в типі входу (float32 або float64).
        dtype = np.result_type(x.dtype, w.dtype, np.float32)
        x = x.astype(dtype, copy=False)
        w = w.astype(dtype, copy=False)

        if ph or pw:
            x = xp.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)))

        y = self._compute(xp.ascontiguousarray(x), xp.ascontiguousarray(w), sh, sw)

        if b is not None:
            y = y + xp.asarray(b, dtype=dtype).reshape(1, -1, 1, 1)
        return xp.ascontiguousarray(y, dtype=dtype)

    __call__ = forward

    @abstractmethod
    def _compute(self, x, w, sh: int, sw: int):
        """Згортка вже доповненого входу (padding = 0)."""

    @staticmethod
    def _validate(x_shape, w_shape, b_shape, sh, sw, ph, pw) -> None:
        if len(x_shape) != 4:
            raise ValueError(f"Вхід має бути 4-вимірним (N, C, H, W), отримано форму {tuple(x_shape)}")
        if len(w_shape) != 4:
            raise ValueError(f"Ваги мають бути 4-вимірними (OC, C, KH, KW), отримано форму {tuple(w_shape)}")
        if x_shape[1] != w_shape[1]:
            raise ValueError(
                f"Кількість вхідних каналів не збігається: вхід {x_shape[1]}, ваги {w_shape[1]}"
            )
        if sh < 1 or sw < 1:
            raise ValueError("stride має бути не меншим за 1")
        if ph < 0 or pw < 0:
            raise ValueError("padding не може бути від'ємним")
        if b_shape is not None and tuple(b_shape) != (w_shape[0],):
            raise ValueError(f"Зсув має форму ({w_shape[0]},), отримано {tuple(b_shape)}")
        kh, kw = w_shape[2:]
        if x_shape[2] + 2 * ph < kh or x_shape[3] + 2 * pw < kw:
            raise ValueError("Ядро більше за доповнений вхід")

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r}, device={self.device!r})"
