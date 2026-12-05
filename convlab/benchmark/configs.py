"""Конфігурації згорткових шарів для експериментів.

Реальні шари взято з архітектур ResNet-18 (He et al., 2016) і VGG-16
(Simonyan & Zisserman, 2015) для вхідного зображення 224×224; для кожної
архітектури наведено лише унікальні форми шарів.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import List, Tuple

import numpy as np


@dataclass(frozen=True)
class ConvConfig:
    """Параметри одного згорткового шару."""

    source: str        # звідки шар: resnet18, vgg16, sweep_kernel, sweep_input
    layer: str         # назва шару або точки сітки
    n: int             # розмір батчу
    c: int             # вхідні канали
    h: int             # висота входу
    w: int             # ширина входу
    oc: int            # вихідні канали
    kh: int            # висота ядра
    kw: int            # ширина ядра
    stride: int = 1
    padding: int = 0
    dtype: str = "float32"

    @property
    def out_hw(self) -> Tuple[int, int]:
        oh = (self.h + 2 * self.padding - self.kh) // self.stride + 1
        ow = (self.w + 2 * self.padding - self.kw) // self.stride + 1
        return oh, ow

    @property
    def macs(self) -> int:
        """Кількість множень-додавань у прямій згортці."""
        oh, ow = self.out_hw
        return self.n * self.oc * oh * ow * self.c * self.kh * self.kw

    @property
    def label(self) -> str:
        return (f"{self.n}×{self.c}×{self.h}×{self.w} → {self.oc}, "
                f"{self.kh}×{self.kw}, s{self.stride}, p{self.padding}")

    def with_batch(self, n: int) -> "ConvConfig":
        return replace(self, n=n)

    def make_inputs(self, seed: int = 0):
        """Випадкові вхід, ваги й зсув (нормальний розподіл, фіксоване зерно)."""
        rng = np.random.default_rng(seed)
        dt = np.dtype(self.dtype)
        x = rng.standard_normal((self.n, self.c, self.h, self.w)).astype(dt)
        # Масштаб ваг як в ініціалізації He: значення виходу лишаються порядку одиниці.
        scale = np.sqrt(2.0 / (self.c * self.kh * self.kw))
        w = (rng.standard_normal((self.oc, self.c, self.kh, self.kw)) * scale).astype(dt)
        b = rng.standard_normal(self.oc).astype(dt) * dt.type(0.1)
        return x, w, b

    def to_dict(self):
        d = asdict(self)
        d["macs"] = self.macs
        return d


def _sq(source, layer, c, hw, oc, k, stride, padding, n=1):
    return ConvConfig(source, layer, n, c, hw, hw, oc, k, k, stride, padding)


#: Унікальні згорткові шари ResNet-18 (вхід 224×224).
RESNET18_LAYERS: List[ConvConfig] = [
    _sq("resnet18", "conv1", 3, 224, 64, 7, 2, 3),
    _sq("resnet18", "layer1.conv", 64, 56, 64, 3, 1, 1),
    _sq("resnet18", "layer2.0.conv1", 64, 56, 128, 3, 2, 1),
    _sq("resnet18", "layer2.0.downsample", 64, 56, 128, 1, 2, 0),
    _sq("resnet18", "layer2.conv", 128, 28, 128, 3, 1, 1),
    _sq("resnet18", "layer3.0.conv1", 128, 28, 256, 3, 2, 1),
    _sq("resnet18", "layer3.0.downsample", 128, 28, 256, 1, 2, 0),
    _sq("resnet18", "layer3.conv", 256, 14, 256, 3, 1, 1),
    _sq("resnet18", "layer4.0.conv1", 256, 14, 512, 3, 2, 1),
    _sq("resnet18", "layer4.0.downsample", 256, 14, 512, 1, 2, 0),
    _sq("resnet18", "layer4.conv", 512, 7, 512, 3, 1, 1),
]

#: Унікальні згорткові шари VGG-16 (вхід 224×224; усі ядра 3×3, stride 1, padding 1).
VGG16_LAYERS: List[ConvConfig] = [
    _sq("vgg16", "conv1_1", 3, 224, 64, 3, 1, 1),
    _sq("vgg16", "conv1_2", 64, 224, 64, 3, 1, 1),
    _sq("vgg16", "conv2_1", 64, 112, 128, 3, 1, 1),
    _sq("vgg16", "conv2_2", 128, 112, 128, 3, 1, 1),
    _sq("vgg16", "conv3_1", 128, 56, 256, 3, 1, 1),
    _sq("vgg16", "conv3_2", 256, 56, 256, 3, 1, 1),
    _sq("vgg16", "conv4_1", 256, 28, 512, 3, 1, 1),
    _sq("vgg16", "conv4_2", 512, 28, 512, 3, 1, 1),
    _sq("vgg16", "conv5", 512, 14, 512, 3, 1, 1),
]

#: Сітка за розміром ядра: вхід 1×32×64×64, 32 вихідні канали, padding «same».
KERNEL_SWEEP: List[ConvConfig] = [
    _sq("sweep_kernel", f"k={k}", 32, 64, 32, k, 1, k // 2) for k in (1, 3, 5, 7, 9, 11, 13, 15)
]

#: Сітка за розміром входу: 32→32 канали, ядро 3×3, padding 1.
INPUT_SWEEP: List[ConvConfig] = [
    _sq("sweep_input", f"{s}×{s}", 32, s, 32, 3, 1, 1) for s in (16, 32, 64, 128, 256)
]
