"""Тести веб-інтерфейсу: кожна сторінка запускається без помилок на тестових даних."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("streamlit")
torch = pytest.importorskip("torch")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP_DIR = Path(__file__).resolve().parents[1] / "app"


@pytest.fixture(scope="module")
def data_home(tmp_path_factory):
    """Тимчасова тека з моделлю, тестовою вибіркою й базою результатів."""
    from convlab.benchmark import run_experiment
    from convlab.nn import build_torch_model, export_weights
    from convlab.nn.inference import run_inference_experiment

    home = tmp_path_factory.mktemp("convlab_home")
    torch.manual_seed(0)
    export_weights(build_torch_model(), home / "models" / "mnist_cnn.npz",
                   meta={"architecture": "тест", "test_accuracy": 0.99})
    rng = np.random.default_rng(0)
    (home / "data").mkdir()
    np.savez(home / "data" / "mnist_test.npz", images=rng.integers(0, 256, (20, 28, 28), dtype=np.uint8),
             labels=rng.integers(0, 10, 20))
    dbp = home / "results" / "convlab.db"
    run_experiment("exp1_params", "cpu", dbp, algorithms=["im2col", "winograd"], quick=True, verbose=False)
    run_inference_experiment("cpu", dbp, home / "models" / "mnist_cnn.npz", home / "data" / "mnist_test.npz",
                             batch_sizes=(4,), n_images=20, algorithms=["im2col"], verbose=False)
    return home


@pytest.mark.parametrize("page", ["page_home.py", "page_demo.py", "page_results.py", "page_compare.py"])
def test_page_runs(page, data_home, monkeypatch):
    monkeypatch.setenv("CONVLAB_HOME", str(data_home))
    monkeypatch.syspath_prepend(str(APP_DIR))
    sys.modules.pop("common", None)  # перечитати шляхи з нового CONVLAB_HOME
    at = AppTest.from_file(str(APP_DIR / page), default_timeout=120)
    at.run()
    if page == "page_compare.py":
        at.number_input[1].set_value(4)
        at.number_input[2].set_value(12)
        at.number_input[3].set_value(4)
        at.button[0].click()
        at.run()
        assert len(at.metric) >= 1
    if page == "page_demo.py":
        assert at.metric[0].value in [str(i) for i in range(10)]
    assert not at.exception, [e.value for e in at.exception]
