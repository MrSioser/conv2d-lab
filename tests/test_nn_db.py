"""Тести рушія інференсу CNN, бази даних і фреймворку бенчмарків."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from convlab import db  # noqa: E402
from convlab.algorithms import list_algorithms  # noqa: E402
from convlab.benchmark import KERNEL_SWEEP, measure, run_experiment  # noqa: E402
from convlab.nn import ConvNet, build_torch_model, export_weights, preprocess  # noqa: E402
from convlab.nn.inference import run_inference_experiment  # noqa: E402


@pytest.fixture(scope="module")
def weights_file(tmp_path_factory):
    torch.manual_seed(0)
    model = build_torch_model().eval()
    path = tmp_path_factory.mktemp("model") / "cnn.npz"
    export_weights(model, path, meta={"test": True})
    return model, path


@pytest.mark.parametrize("name", list_algorithms(device="cpu", own=True))
def test_engine_matches_torch_model(weights_file, name):
    """Власний рушій з кожним алгоритмом дає ті самі логіти, що й модель PyTorch."""
    model, path = weights_file
    rng = np.random.default_rng(1)
    images = rng.integers(0, 256, size=(4, 28, 28), dtype=np.uint8)
    x = preprocess(images)
    with torch.no_grad():
        expected = model(torch.from_numpy(x)).numpy()
    net = ConvNet.from_file(path, name)
    logits, kept = net.forward(x, keep=["conv1"])
    np.testing.assert_allclose(logits, expected, rtol=1e-4, atol=1e-4)
    assert kept["conv1"].shape == (4, 16, 28, 28)
    assert all(t >= 0 for t in net.layer_times.values())


def test_preprocess_shapes():
    x = preprocess(np.zeros((3, 28, 28), dtype=np.uint8))
    assert x.shape == (3, 1, 28, 28) and x.dtype == np.float32


def test_measure_returns_metrics():
    from convlab.algorithms import Im2ColConv

    res = measure(Im2ColConv(), KERNEL_SWEEP[1], min_repeats=2, max_repeats=2, target_seconds=0.01)
    assert res["status"] == "ok"
    assert res["time_median_ms"] > 0 and res["peak_memory_mb"] > 0
    assert res["rel_error"] < 1e-5


def test_experiment_resume(tmp_path):
    path = tmp_path / "r.db"
    first = run_experiment("exp1_params", "cpu", path, algorithms=["im2col", "winograd"],
                           quick=True, verbose=False)
    assert first["ok"] > 0 and first["unsupported"] > 0
    second = run_experiment("exp1_params", "cpu", path, algorithms=["im2col", "winograd"],
                            quick=True, verbose=False)
    assert second["cached"] == sum(first.values())  # усе взято з БД
    df = db.load_benchmarks(path)
    assert len(df) == sum(first.values())
    assert set(df["algorithm"]) == {"im2col", "winograd"}


def test_inference_experiment(tmp_path, weights_file):
    _, wpath = weights_file
    rng = np.random.default_rng(0)
    data = tmp_path / "mnist.npz"
    np.savez(data, images=rng.integers(0, 256, (40, 28, 28), dtype=np.uint8),
             labels=rng.integers(0, 10, 40))
    dbp = tmp_path / "r.db"
    run_inference_experiment("cpu", dbp, wpath, data, batch_sizes=(8,), n_images=40,
                             algorithms=["im2col", "winograd", "torch_cpu"], verbose=False)
    df = db.load_inference(dbp)
    assert len(df) == 3
    # Однакові ваги -> однакові передбачення -> однакова «точність» на випадкових даних.
    assert df["accuracy"].nunique() == 1
