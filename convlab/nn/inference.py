"""Експеримент 4: інференс CNN на MNIST з різними алгоритмами згортки.

Для кожного алгоритму й розміру батчу вимірюються точність класифікації, загальний
час, час на одне зображення і частка часу згорткових шарів. Ваги однакові для всіх
алгоритмів, тому точність має збігатися (відмінності можливі лише в окремих
зображеннях через похибку обчислень у float32).

Запуск:
    python -m convlab.nn.inference --device cpu
    python -m convlab.nn.inference --device gpu --n-images 2000
"""

from __future__ import annotations

import argparse
import time
from typing import Dict, Iterable, Optional

import numpy as np

from .. import db
from ..algorithms import ALGORITHMS, get_algorithm, list_algorithms
from ..device_info import describe_device
from .engine import ConvNet
from .model import load_into_torch, load_weights, preprocess

MODEL_NAME = "mnist_cnn"
CONV_LAYERS = ("conv1", "conv2")

#: Найповільніша реалізація з батчем 1 обробляє зображення по одному в циклі Python,
#: тому для неї кількість зображень обмежено.
MAX_IMAGES: Dict[str, int] = {"direct": 1000}


def load_test_set(path: str = "data/mnist_test.npz"):
    with np.load(path) as d:
        return d["images"], d["labels"]


def run_own(name: str, weights, images, labels, batch_size: int, warmup_batches: int = 2) -> Dict:
    net = ConvNet(weights, name)
    x_all = preprocess(images)
    # Прогрів (JIT-компіляція, кеші) на перших батчах.
    for i in range(min(warmup_batches, len(x_all) // batch_size)):
        net.forward(x_all[i * batch_size:(i + 1) * batch_size], timed=False)
    net.reset_timers()

    preds = []
    started = time.perf_counter()
    for i in range(0, len(x_all), batch_size):
        logits, _ = net.forward(x_all[i:i + batch_size], timed=True)
        preds.append(logits.argmax(axis=1))
    total_ms = (time.perf_counter() - started) * 1000
    pred = np.concatenate(preds)

    layer_total = sum(net.layer_times.values())
    conv_ms = sum(net.layer_times[c] for c in CONV_LAYERS)
    return {
        "model_name": MODEL_NAME,
        "batch_size": batch_size,
        "n_images": len(x_all),
        "accuracy": float((pred == labels).mean()),
        "time_total_ms": total_ms,
        "time_per_image_ms": total_ms / len(x_all),
        "conv_time_share": conv_ms / layer_total if layer_total else None,
        "layer_times_ms": {k: v / net.calls for k, v in net.layer_times.items()},
    }


def run_torch(name: str, weights_path: str, images, labels, batch_size: int) -> Dict:
    """Еталон: та сама модель у PyTorch (CPU або cuDNN)."""
    import torch

    algo = get_algorithm(name)
    dev = "cuda" if algo.device == "gpu" else "cpu"
    model = load_into_torch(weights_path).to(dev)
    x_all = torch.from_numpy(preprocess(images))

    def sync():
        if dev == "cuda":
            torch.cuda.synchronize()

    with torch.no_grad():
        for i in range(2):
            model(x_all[i * batch_size:(i + 1) * batch_size].to(dev))
        sync()
        preds = []
        started = time.perf_counter()
        for i in range(0, len(x_all), batch_size):
            preds.append(model(x_all[i:i + batch_size].to(dev)).argmax(1).cpu())
        sync()
        total_ms = (time.perf_counter() - started) * 1000
    pred = torch.cat(preds).numpy()
    return {
        "model_name": MODEL_NAME,
        "batch_size": batch_size,
        "n_images": len(x_all),
        "accuracy": float((pred == labels).mean()),
        "time_total_ms": total_ms,
        "time_per_image_ms": total_ms / len(x_all),
        "conv_time_share": None,
        "layer_times_ms": {},
    }


def run_inference_experiment(
    device: str,
    db_path: str,
    weights_path: str = "models/mnist_cnn.npz",
    data_path: str = "data/mnist_test.npz",
    batch_sizes: Iterable[int] = (1, 32, 256),
    n_images: int = 2000,
    algorithms: Optional[Iterable[str]] = None,
    verbose: bool = True,
) -> None:
    images, labels = load_test_set(data_path)
    weights = load_weights(weights_path)
    names = list(algorithms) if algorithms else list_algorithms(device=device)
    with db.open_db(db_path) as conn:
        dev_id = db.get_or_create_device(conn, describe_device(device))
        for name in names:
            cls = ALGORITHMS[name]
            algo_id = db.get_or_create_algorithm(conn, cls)
            for bs in batch_sizes:
                n = min(n_images, MAX_IMAGES.get(name, n_images))
                imgs, labs = images[:n], labels[:n]
                if cls.own:
                    res = run_own(name, weights, imgs, labs, bs)
                else:
                    res = run_torch(name, weights_path, imgs, labs, bs)
                db.insert_inference_run(conn, algo_id, dev_id, res)
                if verbose:
                    share = f", згортки {res['conv_time_share']:.0%}" if res["conv_time_share"] else ""
                    print(f"  {name:13s} батч {bs:4d}: точність {res['accuracy']:.4f}, "
                          f"{res['time_per_image_ms']:.3f} мс/зобр.{share}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Експеримент 4: інференс CNN на MNIST")
    p.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    p.add_argument("--db", default="results/convlab.db")
    p.add_argument("--weights", default="models/mnist_cnn.npz")
    p.add_argument("--data", default="data/mnist_test.npz")
    p.add_argument("--n-images", type=int, default=2000)
    p.add_argument("--batch-sizes", default="1,32,256")
    p.add_argument("--algorithms", help="перелік через кому (типово всі доступні для пристрою)")
    args = p.parse_args(argv)
    run_inference_experiment(
        args.device, args.db, args.weights, args.data,
        batch_sizes=[int(b) for b in args.batch_sizes.split(",")],
        n_images=args.n_images,
        algorithms=[a.strip() for a in args.algorithms.split(",")] if args.algorithms else None,
    )


if __name__ == "__main__":
    main()
