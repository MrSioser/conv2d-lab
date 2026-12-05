"""Навчання CNN на MNIST у PyTorch і експорт ваг та тестової вибірки.

Запуск (у Google Colab або локально, потрібен доступ до інтернету для MNIST):
    python -m convlab.nn.train --epochs 3

Результати:
    models/mnist_cnn.npz   — ваги моделі (для власного рушія інференсу)
    models/mnist_cnn.json  — метадані: точність, кількість епох, час навчання, пристрій
    data/mnist_test.npz    — тестова вибірка MNIST (10 000 зображень uint8 і мітки)
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from ..device_info import detect_environment, library_versions
from .model import MNIST_MEAN, MNIST_STD, build_torch_model, export_weights


def main(argv=None) -> None:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms

    parser = argparse.ArgumentParser(description="Навчання CNN на MNIST")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--out", default="models/mnist_cnn.npz")
    parser.add_argument("--test-out", default="data/mnist_test.npz")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((MNIST_MEAN,), (MNIST_STD,))])
    train_ds = datasets.MNIST(args.data_dir, train=True, download=True, transform=tf)
    test_ds = datasets.MNIST(args.data_dir, train=False, download=True, transform=tf)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
    test_dl = DataLoader(test_ds, batch_size=1000)

    model = build_torch_model().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()

    history = []
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, seen = 0.0, 0
        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(xb)
            seen += len(xb)
        acc = evaluate(model, test_dl, device)
        history.append({"epoch": epoch, "train_loss": total_loss / seen, "test_accuracy": acc})
        print(f"епоха {epoch}: втрати {total_loss / seen:.4f}, точність на тесті {acc:.4f}")
    train_time = time.perf_counter() - started

    meta = {
        "architecture": "LeNet-подібна CNN: conv(1→16) → pool → conv(16→32) → pool → fc(1568→128) → fc(128→10)",
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "optimizer": "Adam",
        "test_accuracy": history[-1]["test_accuracy"],
        "history": history,
        "train_time_s": round(train_time, 1),
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "CPU",
        "environment": detect_environment(),
        "libraries": library_versions(),
        "parameters": sum(p.numel() for p in model.parameters()),
    }
    export_weights(model, args.out, meta)
    print(f"ваги збережено: {args.out}")

    raw = datasets.MNIST(args.data_dir, train=False, download=True)
    Path(args.test_out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.test_out, images=raw.data.numpy().astype(np.uint8),
                        labels=raw.targets.numpy().astype(np.int64))
    print(f"тестову вибірку збережено: {args.test_out}")


def evaluate(model, loader, device) -> float:
    import torch

    model.eval()
    correct = total = 0
    with torch.no_grad():
        for xb, yb in loader:
            pred = model(xb.to(device)).argmax(1).cpu()
            correct += (pred == yb).sum().item()
            total += len(yb)
    return correct / total


if __name__ == "__main__":
    main()
