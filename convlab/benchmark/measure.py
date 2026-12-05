"""Вимірювання часу, пам'яті й похибки однієї згортки.

Методика:
  1. Прогрів: кілька викликів без вимірювання (JIT-компіляція Numba/CUDA, вибір
     алгоритму cuDNN, «розігрів» кешів і частоти процесора).
  2. Час обчислення: дані вже на пристрої; після кожного виклику — синхронізація
     GPU. Кількість повторів підбирається так, щоб сумарний час був ≈ 1 с
     (від ``min_repeats`` до ``max_repeats``). Основна метрика — медіана, бо вона
     стійка до випадкових затримок операційної системи.
  3. Час «від початку до кінця» (e2e): копіювання входу на пристрій, згортка,
     копіювання результату назад. Для CPU збігається з часом обчислення.
  4. Пікова пам'ять: окремий виклик, щоб інструменти вимірювання не впливали на час.
  5. Похибка: порівняння з еталоном PyTorch у float64.
"""

from __future__ import annotations

import gc
import statistics
import time
import tracemalloc
from typing import Any, Callable, Dict, Optional

import numpy as np

from ..algorithms.base import Conv2DBase
from .configs import ConvConfig

_reference_cache: Dict[ConvConfig, np.ndarray] = {}


def reference_output(cfg: ConvConfig, seed: int = 0) -> np.ndarray:
    """Еталонний результат: PyTorch, float64, CPU."""
    if cfg not in _reference_cache:
        import torch
        import torch.nn.functional as F

        x, w, b = cfg.make_inputs(seed)
        with torch.no_grad():
            y = F.conv2d(torch.from_numpy(x.astype(np.float64)), torch.from_numpy(w.astype(np.float64)),
                         torch.from_numpy(b.astype(np.float64)), stride=cfg.stride, padding=cfg.padding)
        _reference_cache.clear()  # тримаємо в пам'яті лише останній еталон
        _reference_cache[cfg] = y.numpy()
    return _reference_cache[cfg]


def _peak_memory_mb(algo: Conv2DBase, fn: Callable[[], Any]) -> Optional[float]:
    """Пікова пам'ять, виділена під час виклику ``fn`` (включно з результатом), МБ."""
    if algo.device == "cpu" and algo.own:
        # tracemalloc бачить виділення NumPy (і масивів, створених у коді Numba).
        gc.collect()
        tracemalloc.start()
        try:
            base = tracemalloc.get_traced_memory()[0]
            result = fn()
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        del result
        return (peak - base) / 2**20

    if algo.name == "torch_cuda":
        import torch

        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        result = fn()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()
        del result
        return (peak - base) / 2**20

    if algo.device == "gpu" and algo.own:
        import cupy as cp

        class PeakHook(cp.cuda.MemoryHook):
            name = "PeakHook"

            def __init__(self):
                self.current = 0
                self.peak = 0

            def malloc_postprocess(self, device_id, size, mem_size, mem_ptr, pmem_id):
                self.current += mem_size
                self.peak = max(self.peak, self.current)

            def free_postprocess(self, device_id, mem_size, mem_ptr, pmem_id):
                self.current -= mem_size

        hook = PeakHook()
        with hook:
            result = fn()
            algo.synchronize()
            del result
        return hook.peak / 2**20

    # PyTorch на CPU використовує власний розподільник пам'яті, недоступний tracemalloc.
    return None


def measure(
    algo: Conv2DBase,
    cfg: ConvConfig,
    *,
    seed: int = 0,
    warmup: int = 2,
    min_repeats: int = 3,
    max_repeats: int = 30,
    target_seconds: float = 1.0,
    e2e_repeats: int = 5,
    check_error: bool = True,
) -> Dict[str, Any]:
    """Вимірює одну згортку. Повертає словник у форматі таблиці ``benchmark_runs``."""
    x, w, b = cfg.make_inputs(seed)
    if not algo.supports(x.shape, w.shape, cfg.stride, cfg.padding):
        return {"status": "unsupported", "message": "алгоритм не підтримує ці параметри"}

    xd, wd, bd = algo.to_device(x), algo.to_device(w), algo.to_device(b)

    def call():
        return algo.forward(xd, wd, bd, stride=cfg.stride, padding=cfg.padding)

    # 1. Прогрів.
    t0 = time.perf_counter()
    for _ in range(max(1, warmup)):
        y = call()
        algo.synchronize()
    single = (time.perf_counter() - t0) / max(1, warmup)

    # 2. Час обчислення.
    repeats = int(np.clip(target_seconds / max(single, 1e-6), min_repeats, max_repeats))
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        y = call()
        algo.synchronize()
        times.append((time.perf_counter() - t) * 1000)

    # 3. Час із копіюванням даних.
    e2e = []
    for _ in range(min(e2e_repeats, repeats)):
        t = time.perf_counter()
        algo.run_host(x, w, b, stride=cfg.stride, padding=cfg.padding)
        e2e.append((time.perf_counter() - t) * 1000)

    # 5. Похибка (до вимірювання пам'яті, поки y ще існує).
    max_abs = rel = None
    if check_error:
        y_host = algo.to_host(y).astype(np.float64)
        ref = reference_output(cfg, seed)
        max_abs = float(np.max(np.abs(y_host - ref)))
        rel = max_abs / float(np.max(np.abs(ref)) or 1.0)
    del y

    # 4. Пам'ять.
    peak_mb = _peak_memory_mb(algo, call)

    median = statistics.median(times)
    return {
        "status": "ok",
        "repeats": repeats,
        "time_median_ms": median,
        "time_min_ms": min(times),
        "time_std_ms": statistics.pstdev(times),
        "time_e2e_ms": statistics.median(e2e),
        "peak_memory_mb": peak_mb,
        "max_abs_error": max_abs,
        "rel_error": rel,
        "gflops": 2 * cfg.macs / (median / 1000) / 1e9,
        "message": None,
    }
