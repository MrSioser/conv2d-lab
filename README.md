# ConvLab (conv2d-lab)

Система дослідження методів і засобів реалізації двовимірних згорток у нейронних
мережах. Курсова робота з дисципліни «Передові інформаційні технології».

## Реалізовані алгоритми (CPU)

| Назва | Клас | Метод |
|---|---|---|
| `direct` | `DirectConv` | пряма згортка за визначенням (NumPy) |
| `direct_numba` | `DirectNumba` | пряма згортка, скомпільована Numba, паралельна |
| `im2col` | `Im2ColConv` | im2col + множення матриць (GEMM) |
| `fft` | `FFTConv` | згортка через швидке перетворення Фур'є |
| `winograd` | `WinogradConv` | алгоритм Винограда F(2×2, 3×3) |

Усі алгоритми мають однаковий інтерфейс (як у PyTorch, формат NCHW):

```python
import numpy as np
from convlab.algorithms import get_algorithm

x = np.random.randn(1, 3, 32, 32).astype(np.float32)   # (N, C, H, W)
w = np.random.randn(16, 3, 3, 3).astype(np.float32)    # (OC, C, KH, KW)

y = get_algorithm("im2col").forward(x, w, stride=1, padding=1)  # (1, 16, 32, 32)
```

## Встановлення

```bash
git clone https://github.com/MrSioser/conv2d-lab.git
cd conv2d-lab
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Тести

```bash
python -m pytest
```

Тести порівнюють кожен алгоритм з еталоном `torch.nn.functional.conv2d`.

## Структура

```
convlab/
  algorithms/      реалізації згортки (base, direct, im2col, fft, winograd)
tests/             тести коректності
docs/DEV_LOG.md    журнал проблем і рішень
```
