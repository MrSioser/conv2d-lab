"""Тести коректності: кожен алгоритм порівнюється з еталоном torch.nn.functional.conv2d."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional

from convlab.algorithms import ALGORITHMS, Im2ColConv, get_algorithm, im2col  # noqa: E402


def get_or_skip(name):
    """Алгоритм або пропуск тесту, якщо він недоступний (напр. немає GPU)."""
    if not ALGORITHMS[name].is_available():
        pytest.skip(f"{name} недоступний у цьому середовищі")
    return get_algorithm(name)

# Допустима похибка відносно еталона.
TOLERANCE = {
    np.float64: dict(rtol=1e-9, atol=1e-9),
    np.float32: dict(rtol=1e-4, atol=1e-4),
}

# (N, C, H, W, OC, KH, KW, stride, padding)
CONFIGS = [
    (1, 1, 5, 5, 1, 3, 3, 1, 0),
    (2, 3, 8, 8, 4, 3, 3, 1, 1),
    (2, 3, 9, 7, 5, 3, 3, 1, 0),     # непарні розміри (неповні блоки Winograd)
    (1, 4, 10, 10, 2, 3, 3, 2, 1),   # stride 2
    (2, 2, 12, 11, 3, 5, 5, 1, 2),   # ядро 5×5
    (1, 3, 16, 16, 2, 7, 7, 3, 3),   # ядро 7×7, stride 3
    (3, 2, 6, 6, 3, 1, 1, 1, 0),     # ядро 1×1
    (1, 2, 9, 12, 2, 3, 5, (1, 2), (1, 2)),  # прямокутне ядро, різні stride/padding по осях
]


def reference(x, w, b, stride, padding):
    y = F.conv2d(torch.from_numpy(x), torch.from_numpy(w),
                 None if b is None else torch.from_numpy(b), stride=stride, padding=padding)
    return y.numpy()


def make_inputs(cfg, dtype, seed=0):
    n, c, h, wd, oc, kh, kw, _, _ = cfg
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, c, h, wd)).astype(dtype)
    w = rng.standard_normal((oc, c, kh, kw)).astype(dtype)
    b = rng.standard_normal(oc).astype(dtype)
    return x, w, b


@pytest.mark.parametrize("name", list(ALGORITHMS))
@pytest.mark.parametrize("cfg", CONFIGS, ids=lambda c: "x".join(map(str, c[:7])) + f"_s{c[7]}_p{c[8]}")
@pytest.mark.parametrize("dtype", [np.float64, np.float32], ids=["f64", "f32"])
def test_matches_torch(name, cfg, dtype):
    algo = get_or_skip(name)
    x, w, b = make_inputs(cfg, dtype)
    stride, padding = cfg[7], cfg[8]
    if not algo.supports(x.shape, w.shape, stride, padding):
        pytest.skip(f"{name} не підтримує цю конфігурацію")

    y = algo.run_host(x, w, b, stride=stride, padding=padding)
    y_ref = reference(x, w, b, stride, padding)

    assert y.shape == y_ref.shape
    assert y.dtype == dtype
    assert y.flags.c_contiguous
    np.testing.assert_allclose(y, y_ref, **TOLERANCE[dtype])


@pytest.mark.parametrize("name", list(ALGORITHMS))
def test_without_bias(name):
    algo = get_or_skip(name)
    x, w, _ = make_inputs((1, 2, 6, 6, 3, 3, 3, 1, 1), np.float64)
    np.testing.assert_allclose(algo.run_host(x, w, padding=1), reference(x, w, None, 1, 1), rtol=1e-9, atol=1e-9)


def test_winograd_rejects_unsupported():
    algo = get_algorithm("winograd")
    x = np.zeros((1, 1, 8, 8))
    assert not algo.supports(x.shape, (1, 1, 5, 5))
    assert not algo.supports(x.shape, (1, 1, 3, 3), stride=2)
    with pytest.raises(NotImplementedError):
        algo(x, np.zeros((1, 1, 5, 5)))


@pytest.mark.parametrize(
    "x_shape, w_shape, kwargs",
    [
        ((1, 3, 8), (2, 3, 3, 3), {}),                 # вхід не 4-вимірний
        ((1, 3, 8, 8), (2, 4, 3, 3), {}),              # не збігаються канали
        ((1, 3, 8, 8), (2, 3, 3, 3), {"stride": 0}),   # нульовий stride
        ((1, 3, 8, 8), (2, 3, 3, 3), {"padding": -1}),
        ((1, 3, 2, 2), (2, 3, 3, 3), {}),              # ядро більше за вхід
    ],
)
def test_invalid_arguments(x_shape, w_shape, kwargs):
    with pytest.raises(ValueError):
        Im2ColConv().forward(np.zeros(x_shape), np.zeros(w_shape), **kwargs)


def test_im2col_shape_and_content():
    x = np.arange(16, dtype=np.float64).reshape(1, 1, 4, 4)
    cols = im2col(x, 3, 3)
    assert cols.shape == (4, 9)  # 2×2 вікна по 9 елементів
    np.testing.assert_array_equal(cols[0], [0, 1, 2, 4, 5, 6, 8, 9, 10])
    np.testing.assert_array_equal(cols[3], [5, 6, 7, 9, 10, 11, 13, 14, 15])


def test_unknown_algorithm():
    with pytest.raises(KeyError):
        get_algorithm("does_not_exist")
