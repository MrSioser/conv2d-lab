"""Опис експериментів і запуск серії вимірювань із записом у БД.

Експерименти (див. план реалізації):
  1. ``exp1_params``  — вплив параметрів згортки (розмір ядра, розмір входу) на час;
  2. витрати пам'яті — окремих прогонів не потребує: пікова пам'ять вимірюється
     в кожному прогоні експериментів 1 і 3 і аналізується окремо;
  3. ``exp3_hardware`` — апаратне прискорення: CPU проти GPU, власні реалізації
     проти бібліотечних (PyTorch, cuDNN) на реальних шарах ResNet-18 і VGG-16;
  4. інференс CNN — модуль :mod:`convlab.nn.inference`.
"""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from .. import db
from ..algorithms import ALGORITHMS, list_algorithms
from ..device_info import describe_device
from .configs import INPUT_SWEEP, KERNEL_SWEEP, RESNET18_LAYERS, VGG16_LAYERS, ConvConfig
from .measure import measure


@dataclass
class Experiment:
    name: str
    title: str
    configs: List[ConvConfig]
    description: str = ""


EXPERIMENTS: Dict[str, Experiment] = {
    "exp1_params": Experiment(
        name="exp1_params",
        title="Вплив параметрів згортки на час виконання",
        configs=KERNEL_SWEEP + INPUT_SWEEP,
        description="Розмір ядра 1…15 при вході 1×32×64×64; розмір входу 16…256 при ядрі 3×3.",
    ),
    "exp3_hardware": Experiment(
        name="exp3_hardware",
        title="Апаратне прискорення: CPU проти GPU, власні реалізації проти бібліотечних",
        configs=RESNET18_LAYERS + VGG16_LAYERS + INPUT_SWEEP,
        description="Реальні шари ResNet-18 і VGG-16 (батч 1) та сітка за розміром входу.",
    ),
}

#: Обмеження обсягу для найповільніших реалізацій (у кількості MAC), щоб прогін
#: тривав хвилини, а не години. Конфігурації понад ліміт записуються зі статусом «skipped».
MAX_MACS: Dict[str, float] = {
    "direct": 5e8,
    "direct_numba": 2e9,
}


def _free_gpu_memory() -> None:
    gc.collect()
    try:
        import cupy as cp

        cp.get_default_memory_pool().free_all_blocks()
    except Exception:
        pass
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def select_configs(exp: Experiment, quick: bool) -> List[ConvConfig]:
    """У швидкому режимі (перевірка працездатності) — по 2 конфігурації з кожного джерела."""
    if not quick:
        return exp.configs
    seen: Dict[str, int] = {}
    out = []
    for cfg in exp.configs:
        if seen.get(cfg.source, 0) < 2:
            out.append(cfg)
            seen[cfg.source] = seen.get(cfg.source, 0) + 1
    return out


def run_experiment(
    exp_name: str,
    device: str,
    db_path: str | Path,
    algorithms: Optional[Iterable[str]] = None,
    quick: bool = False,
    verbose: bool = True,
) -> Dict[str, int]:
    """Виконує експеримент на пристрої ``device`` ("cpu"/"gpu") і пише результати в БД.

    Уже виміряні комбінації (експеримент, алгоритм, пристрій, конфігурація) пропускаються,
    тому перерваний прогін можна просто запустити повторно.
    """
    exp = EXPERIMENTS[exp_name]
    names = list(algorithms) if algorithms else list_algorithms(device=device)
    for n in names:
        if ALGORITHMS[n].device != device:
            raise ValueError(f"Алгоритм {n} призначений для пристрою {ALGORITHMS[n].device}, а не {device}")
    configs = select_configs(exp, quick)
    measure_kwargs = dict(min_repeats=2, max_repeats=3, target_seconds=0.1, e2e_repeats=2) if quick else {}

    stats = {"ok": 0, "skipped": 0, "unsupported": 0, "error": 0, "cached": 0}
    total = len(configs) * len(names)
    started = time.perf_counter()
    with db.open_db(db_path) as conn:
        dev_id = db.get_or_create_device(conn, describe_device(device))
        if verbose:
            print(f"[{exp.name}] {exp.title}\n  пристрій: {device}, алгоритми: {', '.join(names)}, "
                  f"конфігурацій: {len(configs)}, усього вимірювань: {total}")
        done = 0
        for cfg in configs:
            cfg_id = db.get_or_create_config(conn, cfg)
            for name in names:
                done += 1
                cls = ALGORITHMS[name]
                algo_id = db.get_or_create_algorithm(conn, cls)
                if db.run_exists(conn, exp.name, algo_id, dev_id, cfg_id):
                    stats["cached"] += 1
                    continue

                if cfg.macs > MAX_MACS.get(name, float("inf")):
                    result = {"status": "skipped",
                              "message": f"{cfg.macs / 1e6:.0f} млн MAC перевищує ліміт для {name}"}
                else:
                    try:
                        result = measure(cls(), cfg, **measure_kwargs)
                    except Exception as e:  # напр. нестача пам'яті GPU
                        result = {"status": "error", "message": f"{type(e).__name__}: {e}"[:500]}
                    finally:
                        if device == "gpu":
                            _free_gpu_memory()

                db.insert_benchmark_run(conn, exp.name, algo_id, dev_id, cfg_id, result)
                stats[result["status"]] += 1
                if verbose:
                    status = result["status"]
                    extra = (f"{result['time_median_ms']:9.3f} мс" if status == "ok"
                             else f"{status}: {result.get('message') or ''}")
                    print(f"  [{done:3d}/{total}] {cfg.source:13s} {cfg.layer:20s} {name:13s} {extra}")
    if verbose:
        print(f"  готово за {time.perf_counter() - started:.1f} с: {stats}")
    return stats
