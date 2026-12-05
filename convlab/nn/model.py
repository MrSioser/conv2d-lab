"""Згорткова нейронна мережа для MNIST (визначення в PyTorch) і експорт ваг.

Архітектура (LeNet-подібна, усі ядра 3×3, щоб можна було застосувати всі
алгоритми згортки, зокрема Winograd F(2×2, 3×3)):

    вхід 1×28×28
    conv1: 1→16, 3×3, padding 1  → ReLU → MaxPool 2×2   → 16×14×14
    conv2: 16→32, 3×3, padding 1 → ReLU → MaxPool 2×2   → 32×7×7
    flatten                                              → 1568
    fc1: 1568→128 → ReLU
    fc2: 128→10 (логіти класів 0–9)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

#: Нормалізація входу (середнє й стандартне відхилення пікселів навчальної вибірки MNIST).
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081

#: Опис шарів, спільний для PyTorch-моделі й власного рушія інференсу.
ARCHITECTURE = [
    {"type": "conv", "name": "conv1", "in": 1, "out": 16, "kernel": 3, "stride": 1, "padding": 1},
    {"type": "relu", "name": "relu1"},
    {"type": "maxpool", "name": "pool1", "size": 2},
    {"type": "conv", "name": "conv2", "in": 16, "out": 32, "kernel": 3, "stride": 1, "padding": 1},
    {"type": "relu", "name": "relu2"},
    {"type": "maxpool", "name": "pool2", "size": 2},
    {"type": "flatten", "name": "flatten"},
    {"type": "linear", "name": "fc1", "in": 32 * 7 * 7, "out": 128},
    {"type": "relu", "name": "relu3"},
    {"type": "linear", "name": "fc2", "in": 128, "out": 10},
]


def build_torch_model():
    """Створює модель PyTorch відповідно до :data:`ARCHITECTURE`."""
    import torch.nn as nn

    modules = []
    for layer in ARCHITECTURE:
        t = layer["type"]
        if t == "conv":
            modules.append((layer["name"], nn.Conv2d(layer["in"], layer["out"], layer["kernel"],
                                                     stride=layer["stride"], padding=layer["padding"])))
        elif t == "relu":
            modules.append((layer["name"], nn.ReLU()))
        elif t == "maxpool":
            modules.append((layer["name"], nn.MaxPool2d(layer["size"])))
        elif t == "flatten":
            modules.append((layer["name"], nn.Flatten()))
        elif t == "linear":
            modules.append((layer["name"], nn.Linear(layer["in"], layer["out"])))
    from collections import OrderedDict

    return nn.Sequential(OrderedDict(modules))


def export_weights(model, path: str | Path, meta: Optional[Dict[str, Any]] = None) -> Path:
    """Зберігає ваги моделі PyTorch у файл .npz (і метадані в .json поруч)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}
    np.savez(path, **arrays)
    if meta is not None:
        path.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_weights(path: str | Path) -> Dict[str, np.ndarray]:
    with np.load(path) as data:
        return {k: data[k] for k in data.files}


def load_into_torch(path: str | Path):
    """Модель PyTorch з вагами з файлу .npz (для еталонного інференсу)."""
    import torch

    model = build_torch_model()
    model.load_state_dict({k: torch.from_numpy(v) for k, v in load_weights(path).items()})
    return model.eval()


def preprocess(images: np.ndarray) -> np.ndarray:
    """Зображення uint8 (N, 28, 28) або (N, 1, 28, 28) -> нормалізований float32 (N, 1, 28, 28)."""
    x = np.asarray(images, dtype=np.float32)
    if x.ndim == 3:
        x = x[:, None]
    if x.max() > 1.0:
        x = x / 255.0
    return ((x - MNIST_MEAN) / MNIST_STD).astype(np.float32)
