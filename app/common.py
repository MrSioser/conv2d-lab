"""Спільні функції веб-інтерфейсу: шляхи до файлів, кешоване завантаження даних."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # щоб працював імпорт convlab при запуску з будь-якої теки
    sys.path.insert(0, str(ROOT))

from convlab import db  # noqa: E402
from convlab.algorithms import ALGORITHMS, list_algorithms  # noqa: E402

#: Тека з даними (results/, models/, data/); типово — корінь проєкту.
DATA_ROOT = Path(os.environ.get("CONVLAB_HOME", ROOT))
DB_PATH = DATA_ROOT / "results" / "convlab.db"
WEIGHTS_PATH = DATA_ROOT / "models" / "mnist_cnn.npz"
META_PATH = DATA_ROOT / "models" / "mnist_cnn.json"
TEST_SET_PATH = DATA_ROOT / "data" / "mnist_test.npz"

#: Кольори алгоритмів — однакові на всіх графіках.
ALGO_ORDER = ["direct", "direct_numba", "im2col", "fft", "winograd", "torch_cpu",
              "direct_cuda", "im2col_cuda", "fft_cuda", "winograd_cuda", "torch_cuda"]


#: Постійний колір кожного алгоритму на всіх графіках: метод задає відтінок,
#: GPU-версія того самого методу — темніший тон.
ALGO_COLORS = {
    "direct": "#257de0", "direct_numba": "#f47230", "im2col": "#00b894", "fft": "#f2a600",
    "winograd": "#ee7fac", "torch_cpu": "#008a17",
    "direct_cuda": "#0b4a91", "im2col_cuda": "#006b55", "fft_cuda": "#8a5f00",
    "winograd_cuda": "#a8336a", "torch_cuda": "#004d0d",
}


def color_scale(present=None):
    """Шкала кольорів Altair для назв алгоритмів (поле algorithm_title).

    present — назви алгоритмів, що є на графіку: легенда показує лише їх,
    а кожен алгоритм зберігає свій колір на всіх графіках."""
    import altair as alt

    algos = [a for a in ALGO_ORDER if present is None or algo_title(a) in set(present)]
    return alt.Scale(domain=[algo_title(a) for a in algos], range=[ALGO_COLORS[a] for a in algos])


def algo_color(df):
    """Кодування кольору за алгоритмом з легендою лише для наявних у df алгоритмів."""
    import altair as alt

    return alt.Color("algorithm_title:N", title="Алгоритм", scale=color_scale(df["algorithm_title"].unique()),
                     legend=alt.Legend(labelLimit=220))


def algo_title(name: str) -> str:
    cls = ALGORITHMS.get(name)
    return cls.title if cls else name


def cpu_algorithms(own_only: bool = False):
    return list_algorithms(device="cpu", own=True if own_only else None)


@st.cache_data(show_spinner=False)
def load_benchmarks(mtime: float):
    """Результати бенчмарків. ``mtime`` — час зміни файлу БД (для скидання кешу)."""
    df = db.load_benchmarks(DB_PATH)
    df["algorithm_title"] = df["algorithm"].map(algo_title)
    df["device_label"] = df["device_kind"].str.upper() + ": " + df["device_model"]
    return df


@st.cache_data(show_spinner=False)
def load_inference(mtime: float):
    df = db.load_inference(DB_PATH)
    df["algorithm_title"] = df["algorithm"].map(algo_title)
    df["device_label"] = df["device_kind"].str.upper() + ": " + df["device_model"]
    return df


def db_mtime() -> float:
    return DB_PATH.stat().st_mtime if DB_PATH.exists() else 0.0


@st.cache_data(show_spinner=False)
def load_test_set():
    with np.load(TEST_SET_PATH) as d:
        return d["images"], d["labels"]


@st.cache_data(show_spinner=False)
def load_model_meta():
    if META_PATH.exists():
        return json.loads(META_PATH.read_text(encoding="utf-8"))
    return None


def file_status() -> None:
    """Стан необхідних файлів у бічній панелі."""
    st.sidebar.markdown("**Дані системи**")
    items = [
        ("База даних результатів", DB_PATH),
        ("Ваги моделі CNN", WEIGHTS_PATH),
        ("Тестова вибірка MNIST", TEST_SET_PATH),
    ]
    for label, path in items:
        mark = "✅" if path.exists() else "⚠️"
        st.sidebar.markdown(f"{mark} {label}  \n`{path.relative_to(DATA_ROOT)}`")
