"""UML-діаграма послідовності «Розпізнавання цифри на сторінці Демо» (matplotlib).

Запуск з кореня проєкту:  python scripts/sequence_diagram.py
Результат: docs/diagrams/png/29 Діаграма послідовності розпізнавання цифри.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "diagrams" / "png" / "29 Діаграма послідовності розпізнавання цифри.png"

plt.rcParams["font.family"] = "DejaVu Sans"

#: Учасники: (ідентифікатор, підпис).
PARTS = [
    ("user", "Користувач"),
    ("ui", ":Сторінка «Демо»\n(page_demo)"),
    ("net", ":ConvNet\n(nn.engine)"),
    ("algo", ":Conv2DBase\n(обраний алгоритм)"),
    ("model", "nn.model\n(файл ваг .npz)"),
]
X = {pid: 1.2 + i * 2.45 for i, (pid, _) in enumerate(PARTS)}

#: Повідомлення: (від, до, текст, тип) — тип: call | return | self.
MSGS = [
    ("user", "ui", "1: обрати зображення (тестова вибірка / файл)", "call"),
    ("user", "ui", "2: обрати алгоритм згортки", "call"),
    ("ui", "ui", "3: preprocess(image) — нормалізація 1×1×28×28", "self"),
    ("ui", "net", "4: from_file(weights, algorithm)  [кешується]", "call"),
    ("net", "model", "5: load_weights(path)", "call"),
    ("model", "net", "6: ваги conv1, conv2, fc1, fc2", "return"),
    ("ui", "net", "7: forward(x, timed=False)  — прогрів", "call"),
    ("ui", "net", "8: forward(x, timed=True, keep=[conv1, conv2])", "call"),
    ("LOOP", None, "loop  [для кожного шару архітектури]", None),
    ("net", "algo", "9: forward(x, w, b, stride, padding)  [шар conv]", "call"),
    ("algo", "net", "10: карти ознак", "return"),
    ("net", "net", "11: ReLU / MaxPool / Linear (NumPy);\n     synchronize(), час шару", "self"),
    ("ENDLOOP", None, "", None),
    ("net", "ui", "12: логіти, layer_times, карти conv1 і conv2", "return"),
    ("ui", "ui", "13: softmax(логіти), частка часу згорток", "self"),
    ("ui", "user", "14: цифра, впевненість, час, графіки, карти ознак", "return"),
]


def main() -> None:
    step = 0.62
    rows = [m for m in MSGS]
    height = 1.8 + step * (len(rows) + 6)
    fig, ax = plt.subplots(figsize=(12.6, height * 0.78))
    ax.set_xlim(0, X["model"] + 1.3)
    ax.set_ylim(-height, 0.4)
    ax.axis("off")

    top = -0.15
    for pid, label in PARTS:
        x = X[pid]
        if pid == "user":
            ax.add_patch(plt.Circle((x, top - 0.18), 0.12, fill=False, lw=1.3, color="#1e293b"))
            ax.plot([x, x], [top - 0.3, top - 0.62], color="#1e293b", lw=1.3)
            ax.plot([x - 0.22, x + 0.22], [top - 0.42, top - 0.42], color="#1e293b", lw=1.3)
            ax.plot([x, x - 0.18], [top - 0.62, top - 0.85], color="#1e293b", lw=1.3)
            ax.plot([x, x + 0.18], [top - 0.62, top - 0.85], color="#1e293b", lw=1.3)
            ax.text(x, top - 1.0, label, ha="center", va="top", fontsize=10)
        else:
            ax.add_patch(FancyBboxPatch((x - 1.05, top - 1.1), 2.1, 0.95, boxstyle="round,pad=0.02",
                                        fc="#eef2ff", ec="#4f46e5", lw=1.3))
            ax.text(x, top - 0.62, label, ha="center", va="center", fontsize=10)
    y0 = top - 1.35
    y = y0 - 0.35
    loop_start = None
    for src, dst, text, kind in rows:
        if src == "LOOP":
            loop_start = (y + 0.12, text)
            y -= step * 1.05
            continue
        if src == "ENDLOOP":
            ys, label = loop_start
            x1, x2 = X["net"] - 1.25, X["algo"] + 1.15
            ax.add_patch(Rectangle((x1, y + 0.15), x2 - x1, ys - y - 0.15, fill=False, ec="#334155", lw=1.1))
            ax.add_patch(Rectangle((x1, ys - 0.32), 4.2, 0.32, fc="#f1f5f9", ec="#334155", lw=1.1))
            ax.text(x1 + 0.08, ys - 0.16, label, va="center", fontsize=9, fontweight="bold")
            y -= step * 0.45
            continue
        xs, xd = X[src], X[dst]
        if kind == "self":
            ax.annotate("", xy=(xs + 0.05, y - 0.28), xytext=(xs + 0.05, y),
                        arrowprops=dict(arrowstyle="-|>", color="#1e293b", lw=1.1,
                                        connectionstyle="bar,fraction=-0.9"))
            ax.text(xs + 0.55, y - 0.1, text, va="center", fontsize=9,
                    bbox=dict(fc="white", ec="none", pad=0.5))
            y -= step * (1.6 if "\n" in text else 1.4)
            continue
        style = dict(arrowstyle="-|>", color="#1e293b", lw=1.1)
        if kind == "return":
            style.update(arrowstyle="->", ls="--")
        ax.annotate("", xy=(xd, y), xytext=(xs, y), arrowprops=style)
        mid = (xs + xd) / 2
        ax.text(mid, y + 0.06, text, ha="center", va="bottom", fontsize=9,
                bbox=dict(fc="white", ec="none", pad=0.5))
        y -= step

    y_end = y + 0.1
    for pid, _ in PARTS:
        ax.plot([X[pid], X[pid]], [y0, y_end], ls="--", color="#94a3b8", lw=1, zorder=0)
    ax.set_ylim(y_end - 0.2, 0.4)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200, bbox_inches="tight", facecolor="white")
    print("✓", OUT.name)


if __name__ == "__main__":
    main()
