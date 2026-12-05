"""Власний рушій інференсу CNN з вибором алгоритму згортки.

Мережа будується з тих самих шарів, що й модель PyTorch (:data:`ARCHITECTURE`),
але всі обчислення виконуються власним кодом: згорткові шари — обраним
алгоритмом з :mod:`convlab.algorithms`, решта шарів (ReLU, MaxPool, Linear) —
операціями NumPy (на GPU — CuPy). Ваги беруться з навченої PyTorch-моделі.

Для кожного шару вимірюється час виконання, що дає змогу оцінити частку
згорткових шарів у загальному часі інференсу.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..algorithms import Conv2DBase, get_algorithm
from .model import ARCHITECTURE, load_weights


class ConvNet:
    """CNN для MNIST на власних реалізаціях згортки."""

    def __init__(self, weights: Dict[str, np.ndarray], algorithm: str | Conv2DBase = "im2col"):
        self.algo = get_algorithm(algorithm) if isinstance(algorithm, str) else algorithm
        if not self.algo.own:
            raise ValueError("Рушій працює лише з власними реалізаціями (для PyTorch є еталонна модель)")
        self.xp = self.algo.xp
        # Ваги одразу переносимо на пристрій алгоритму.
        self.params = {k: self.algo.to_device(v.astype(np.float32)) for k, v in weights.items()}
        self.layer_times: Dict[str, float] = OrderedDict((l["name"], 0.0) for l in ARCHITECTURE)
        self.calls = 0

    @classmethod
    def from_file(cls, path: str | Path, algorithm: str | Conv2DBase = "im2col") -> "ConvNet":
        return cls(load_weights(path), algorithm)

    # ------------------------------------------------------------------ шари
    def _layer(self, layer: dict, x):
        xp = self.xp
        t = layer["type"]
        if t == "conv":
            name = layer["name"]
            return self.algo.forward(x, self.params[f"{name}.weight"], self.params[f"{name}.bias"],
                                     stride=layer["stride"], padding=layer["padding"])
        if t == "relu":
            return xp.maximum(x, 0)
        if t == "maxpool":
            s = layer["size"]
            n, c, h, w = x.shape
            x = x[:, :, : h // s * s, : w // s * s]
            return x.reshape(n, c, h // s, s, w // s, s).max(axis=(3, 5))
        if t == "flatten":
            return x.reshape(x.shape[0], -1)
        if t == "linear":
            name = layer["name"]
            return x @ self.params[f"{name}.weight"].T + self.params[f"{name}.bias"]
        raise ValueError(f"Невідомий тип шару: {t}")

    def forward(self, x: np.ndarray, timed: bool = True,
                keep: Optional[List[str]] = None) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """Прямий прохід для нормалізованого входу (N, 1, 28, 28) у пам'яті CPU.

        Повертає логіти (N, 10) і, за потреби, проміжні результати шарів з ``keep``
        (наприклад, карти ознак для візуалізації).
        """
        h = self.algo.to_device(np.ascontiguousarray(x, dtype=np.float32))
        kept: Dict[str, np.ndarray] = {}
        for layer in ARCHITECTURE:
            if timed:
                self.algo.synchronize()
                t0 = time.perf_counter()
            h = self._layer(layer, h)
            if timed:
                self.algo.synchronize()
                self.layer_times[layer["name"]] += (time.perf_counter() - t0) * 1000
            if keep and layer["name"] in keep:
                kept[layer["name"]] = self.algo.to_host(h)
        self.calls += 1
        return self.algo.to_host(h), kept

    def predict(self, x: np.ndarray) -> np.ndarray:
        logits, _ = self.forward(x, timed=False)
        return logits.argmax(axis=1)

    def reset_timers(self) -> None:
        for k in self.layer_times:
            self.layer_times[k] = 0.0
        self.calls = 0


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)
