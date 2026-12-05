"""Сховище результатів: база даних SQLite.

Схема (5 таблиць):
  * ``devices`` — обчислювальні пристрої (модель CPU/GPU, ядра, пам'ять, середовище);
  * ``algorithms`` — алгоритми згортки (назва, пристрій, власний чи бібліотечний);
  * ``configs`` — параметри згорткового шару (розміри входу, ядра, stride, padding, тип даних);
  * ``benchmark_runs`` — результати вимірювань для експериментів 1–3;
  * ``inference_runs`` — результати інференсу CNN (експеримент 4).

Кожен результат записується одразу після вимірювання, а унікальний ключ
(експеримент, алгоритм, пристрій, конфігурація) дає змогу продовжити перерваний
прогін: уже виміряні комбінації пропускаються.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Union

SCHEMA = """
CREATE TABLE IF NOT EXISTS devices (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    kind        TEXT NOT NULL CHECK (kind IN ('cpu', 'gpu')),
    model       TEXT NOT NULL,
    cores       INTEGER,
    memory_gb   REAL,
    platform    TEXT,
    environment TEXT,
    UNIQUE (kind, model, environment)
);

CREATE TABLE IF NOT EXISTS algorithms (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL UNIQUE,
    title       TEXT NOT NULL,
    device_kind TEXT NOT NULL CHECK (device_kind IN ('cpu', 'gpu')),
    is_own      INTEGER NOT NULL CHECK (is_own IN (0, 1))
);

CREATE TABLE IF NOT EXISTS configs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    source      TEXT NOT NULL,          -- звідки шар: resnet18, vgg16, sweep_kernel, ...
    layer       TEXT NOT NULL,          -- назва шару або точки сітки
    batch       INTEGER NOT NULL,
    in_channels INTEGER NOT NULL,
    height      INTEGER NOT NULL,
    width       INTEGER NOT NULL,
    out_channels INTEGER NOT NULL,
    kernel_h    INTEGER NOT NULL,
    kernel_w    INTEGER NOT NULL,
    stride      INTEGER NOT NULL,
    padding     INTEGER NOT NULL,
    dtype       TEXT NOT NULL,
    macs        INTEGER NOT NULL,       -- кількість множень-додавань у прямій згортці
    UNIQUE (source, layer, batch, in_channels, height, width, out_channels,
            kernel_h, kernel_w, stride, padding, dtype)
);

CREATE TABLE IF NOT EXISTS benchmark_runs (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment      TEXT NOT NULL,
    algorithm_id    INTEGER NOT NULL REFERENCES algorithms(id),
    device_id       INTEGER NOT NULL REFERENCES devices(id),
    config_id       INTEGER NOT NULL REFERENCES configs(id),
    status          TEXT NOT NULL CHECK (status IN ('ok', 'unsupported', 'skipped', 'error')),
    repeats         INTEGER,
    time_median_ms  REAL,               -- лише обчислення (дані вже на пристрої)
    time_min_ms     REAL,
    time_std_ms     REAL,
    time_e2e_ms     REAL,               -- з копіюванням даних на пристрій і назад
    peak_memory_mb  REAL,               -- додаткова пам'ять під час обчислення
    max_abs_error   REAL,               -- відносно еталона float64
    rel_error       REAL,
    gflops          REAL,               -- 2 * MACs / час
    message         TEXT,
    created_at      TEXT NOT NULL,
    UNIQUE (experiment, algorithm_id, device_id, config_id)
);

CREATE TABLE IF NOT EXISTS inference_runs (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    algorithm_id    INTEGER NOT NULL REFERENCES algorithms(id),
    device_id       INTEGER NOT NULL REFERENCES devices(id),
    model_name      TEXT NOT NULL,
    batch_size      INTEGER NOT NULL,
    n_images        INTEGER NOT NULL,
    accuracy        REAL NOT NULL,
    time_total_ms   REAL NOT NULL,
    time_per_image_ms REAL NOT NULL,
    conv_time_share REAL,               -- частка часу, що припадає на згорткові шари
    layer_times_json TEXT,              -- середній час кожного шару, мс
    created_at      TEXT NOT NULL,
    UNIQUE (algorithm_id, device_id, model_name, batch_size, n_images)
);
"""

PathLike = Union[str, Path]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect(path: PathLike) -> sqlite3.Connection:
    """Відкриває (і за потреби створює) базу даних."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    return conn


@contextmanager
def open_db(path: PathLike) -> Iterator[sqlite3.Connection]:
    conn = connect(path)
    try:
        yield conn
    finally:
        conn.close()


def _get_or_create(conn: sqlite3.Connection, table: str, keys: Dict[str, Any],
                   extra: Optional[Dict[str, Any]] = None) -> int:
    where = " AND ".join(f"{k} IS ?" for k in keys)
    row = conn.execute(f"SELECT id FROM {table} WHERE {where}", tuple(keys.values())).fetchone()
    if row is not None:
        return int(row["id"])
    values = {**keys, **(extra or {})}
    cols = ", ".join(values)
    marks = ", ".join("?" for _ in values)
    cur = conn.execute(f"INSERT INTO {table} ({cols}) VALUES ({marks})", tuple(values.values()))
    conn.commit()
    return int(cur.lastrowid)


def get_or_create_device(conn, info: Dict[str, Any]) -> int:
    """``info`` — словник з :func:`convlab.device_info.describe_device`."""
    return _get_or_create(
        conn, "devices",
        {"kind": info["kind"], "model": info["model"], "environment": info.get("environment")},
        {"cores": info.get("cores"), "memory_gb": info.get("memory_gb"), "platform": info.get("platform")},
    )


def get_or_create_algorithm(conn, algo) -> int:
    """``algo`` — клас або екземпляр нащадка Conv2DBase."""
    return _get_or_create(
        conn, "algorithms", {"name": algo.name},
        {"title": algo.title, "device_kind": algo.device, "is_own": int(algo.own)},
    )


def get_or_create_config(conn, cfg) -> int:
    """``cfg`` — :class:`convlab.benchmark.configs.ConvConfig`."""
    return _get_or_create(
        conn, "configs",
        {
            "source": cfg.source, "layer": cfg.layer, "batch": cfg.n, "in_channels": cfg.c,
            "height": cfg.h, "width": cfg.w, "out_channels": cfg.oc, "kernel_h": cfg.kh,
            "kernel_w": cfg.kw, "stride": cfg.stride, "padding": cfg.padding, "dtype": cfg.dtype,
        },
        {"macs": cfg.macs},
    )


def run_exists(conn, experiment: str, algorithm_id: int, device_id: int, config_id: int) -> bool:
    row = conn.execute(
        "SELECT 1 FROM benchmark_runs WHERE experiment=? AND algorithm_id=? AND device_id=? AND config_id=?",
        (experiment, algorithm_id, device_id, config_id),
    ).fetchone()
    return row is not None


def insert_benchmark_run(conn, experiment: str, algorithm_id: int, device_id: int,
                         config_id: int, result: Dict[str, Any]) -> int:
    fields = ["status", "repeats", "time_median_ms", "time_min_ms", "time_std_ms", "time_e2e_ms",
              "peak_memory_mb", "max_abs_error", "rel_error", "gflops", "message"]
    values = [result.get(f) for f in fields]
    cur = conn.execute(
        f"INSERT OR REPLACE INTO benchmark_runs (experiment, algorithm_id, device_id, config_id, "
        f"{', '.join(fields)}, created_at) VALUES (?, ?, ?, ?, {', '.join('?' for _ in fields)}, ?)",
        (experiment, algorithm_id, device_id, config_id, *values, _now()),
    )
    conn.commit()
    return int(cur.lastrowid)


def insert_inference_run(conn, algorithm_id: int, device_id: int, result: Dict[str, Any]) -> int:
    cur = conn.execute(
        "INSERT OR REPLACE INTO inference_runs (algorithm_id, device_id, model_name, batch_size, "
        "n_images, accuracy, time_total_ms, time_per_image_ms, conv_time_share, layer_times_json, "
        "created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (algorithm_id, device_id, result["model_name"], result["batch_size"], result["n_images"],
         result["accuracy"], result["time_total_ms"], result["time_per_image_ms"],
         result.get("conv_time_share"), json.dumps(result.get("layer_times_ms", {}), ensure_ascii=False),
         _now()),
    )
    conn.commit()
    return int(cur.lastrowid)


#: Зручне представлення результатів бенчмарків для аналізу й інтерфейсу.
BENCHMARK_VIEW_SQL = """
SELECT r.experiment, a.name AS algorithm, a.title AS algorithm_title, a.device_kind,
       a.is_own, d.model AS device_model, d.environment,
       c.source, c.layer, c.batch, c.in_channels, c.height, c.width, c.out_channels,
       c.kernel_h, c.kernel_w, c.stride, c.padding, c.dtype, c.macs,
       r.status, r.repeats, r.time_median_ms, r.time_min_ms, r.time_std_ms, r.time_e2e_ms,
       r.peak_memory_mb, r.max_abs_error, r.rel_error, r.gflops, r.message, r.created_at
FROM benchmark_runs r
JOIN algorithms a ON a.id = r.algorithm_id
JOIN devices d ON d.id = r.device_id
JOIN configs c ON c.id = r.config_id
"""

INFERENCE_VIEW_SQL = """
SELECT a.name AS algorithm, a.title AS algorithm_title, a.device_kind, a.is_own,
       d.model AS device_model, d.environment, i.model_name, i.batch_size, i.n_images,
       i.accuracy, i.time_total_ms, i.time_per_image_ms, i.conv_time_share,
       i.layer_times_json, i.created_at
FROM inference_runs i
JOIN algorithms a ON a.id = i.algorithm_id
JOIN devices d ON d.id = i.device_id
"""


def load_benchmarks(path: PathLike, experiment: Optional[str] = None):
    """Результати бенчмарків як pandas.DataFrame."""
    import pandas as pd

    with open_db(path) as conn:
        sql = BENCHMARK_VIEW_SQL + (" WHERE r.experiment = ?" if experiment else "")
        return pd.read_sql_query(sql, conn, params=(experiment,) if experiment else None)


def load_inference(path: PathLike):
    """Результати інференсу як pandas.DataFrame."""
    import pandas as pd

    with open_db(path) as conn:
        return pd.read_sql_query(INFERENCE_VIEW_SQL, conn)
