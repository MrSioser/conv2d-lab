# ConvLab (conv2d-lab)

Система дослідження методів і засобів реалізації двовимірних згорток у нейронних
мережах. Курсова робота з дисципліни «Передові інформаційні технології».

## Можливості

- 9 власних реалізацій 2D-згортки (5 на CPU, 4 на GPU) з єдиним інтерфейсом
  і 2 бібліотечні еталони (PyTorch на CPU, cuDNN на GPU);
- вимірювання часу, пам'яті й похибки на реальних шарах ResNet-18 і VGG-16;
- база даних SQLite з результатами експериментів;
- згорткова нейронна мережа для MNIST із власним рушієм інференсу, у якому
  можна обрати алгоритм згортки.

## Алгоритми

| Назва | Пристрій | Метод |
|---|---|---|
| `direct` | CPU | пряма згортка за визначенням (NumPy) |
| `direct_numba` | CPU | пряма згортка, скомпільована Numba, паралельна |
| `im2col` | CPU | im2col + множення матриць (BLAS) |
| `fft` | CPU | згортка через швидке перетворення Фур'є |
| `winograd` | CPU | алгоритм Винограда F(2×2, 3×3) |
| `direct_cuda` | GPU | пряма згортка, власне CUDA-ядро |
| `im2col_cuda` | GPU | власне CUDA-ядро im2col + cuBLAS |
| `fft_cuda` | GPU | FFT-згортка на cuFFT |
| `winograd_cuda` | GPU | Winograd F(2×2, 3×3) на cuBLAS |
| `torch_cpu` | CPU | еталон: PyTorch |
| `torch_cuda` | GPU | еталон: PyTorch + cuDNN |

Усі алгоритми мають однаковий інтерфейс (формат NCHW, як у PyTorch):

```python
import numpy as np
from convlab.algorithms import get_algorithm

x = np.random.randn(1, 3, 32, 32).astype(np.float32)   # (N, C, H, W)
w = np.random.randn(16, 3, 3, 3).astype(np.float32)    # (OC, C, KH, KW)

y = get_algorithm("im2col").run_host(x, w, stride=1, padding=1)  # (1, 16, 32, 32)
```

## Встановлення

```bash
git clone https://github.com/MrSioser/conv2d-lab.git
cd conv2d-lab
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

GPU-алгоритми потребують відеокарти NVIDIA з CUDA і бібліотеки CuPy
(`pip install cupy-cuda12x`). У Google Colab усе вже встановлено.

## Використання

```bash
python -m pytest                                        # тести коректності
python -m convlab.benchmark list                        # експерименти й алгоритми
python -m convlab.benchmark run exp1_params --device cpu
python -m convlab.benchmark run exp3_hardware --device gpu
python -m convlab.nn.train --epochs 3                   # навчання CNN на MNIST
python -m convlab.nn.inference --device cpu             # експеримент 4
```

Результати записуються в `results/convlab.db`. Повторний запуск продовжує
перерваний прогін. Для GPU-частини є готовий ноутбук `notebooks/colab_run.ipynb`.

## Веб-інтерфейс

```bash
streamlit run app/app.py
```

Відкривається в браузері (типово http://localhost:8501). Сторінки:

- **Головна** — алгоритми, характеристики комп'ютера, версії бібліотек;
- **Демо** — розпізнавання цифр MNIST (зображення з тестової вибірки або власне),
  вибір алгоритму згортки, ймовірності класів, час кожного шару, карти ознак;
- **Порівняння** — згортка з параметрами користувача всіма CPU-алгоритмами:
  час, пам'ять, похибка (з можливістю зберегти в БД);
- **Результати** — графіки й таблиці експериментів 1–4 з бази даних.

Інтерфейсу потрібні файли `results/convlab.db`, `models/mnist_cnn.npz` і
`data/mnist_test.npz` (створюються експериментами й навчанням, див. вище).

## Експерименти

1. `exp1_params` — вплив розміру ядра (1…15) і розміру входу (16…256) на час.
2. Витрати пам'яті — аналіз пікової пам'яті з прогонів експериментів 1 і 3.
3. `exp3_hardware` — CPU проти GPU, власні реалізації проти PyTorch/cuDNN на шарах
   ResNet-18 і VGG-16.
4. Інференс CNN на MNIST — точність і час залежно від алгоритму й розміру батчу.

## Структура

```
convlab/
  algorithms/      реалізації згортки (base, direct, im2col, fft, winograd, gpu, torch_ref)
  benchmark/       конфігурації шарів, вимірювання, експерименти, командний рядок
  nn/              модель CNN, навчання, власний рушій інференсу, експеримент 4
  db.py            база даних SQLite
  device_info.py   характеристики CPU/GPU і версії бібліотек
app/               веб-інтерфейс (Streamlit)
notebooks/         ноутбук для Google Colab
tests/             тести
docs/DEV_LOG.md    журнал проблем і рішень
```
