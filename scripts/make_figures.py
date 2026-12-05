"""Графіки й таблиці результатів експериментів з бази даних.

Запуск з кореня проєкту:
    python scripts/make_figures.py [--db results/convlab.db]

Результат:
    docs/figures/*.png   — графіки (кожен окремим файлом)
    docs/results/*.md    — таблиці з числами для звіту
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from convlab.algorithms import ALGORITHMS  # noqa: E402
from convlab.db import load_benchmarks, load_inference  # noqa: E402

FIG = ROOT / "docs" / "figures"
TAB = ROOT / "docs" / "results"

# Колір і маркер прив'язані до МЕТОДУ (однаковий на CPU і GPU), а не до позиції в легенді.
METHOD = {
    "direct": "direct", "direct_cuda": "direct",
    "direct_numba": "direct_numba",
    "im2col": "im2col", "im2col_cuda": "im2col",
    "fft": "fft", "fft_cuda": "fft",
    "winograd": "winograd", "winograd_cuda": "winograd",
    "torch_cpu": "torch", "torch_cuda": "torch",
}
STYLE = {  # еталонна категоріальна палітра (слоти 1–6) + маркер як другий канал
    "direct": ("#257de0", "o"),
    "direct_numba": ("#f47230", "s"),
    "im2col": ("#00b894", "^"),
    "fft": ("#f2a600", "D"),
    "winograd": ("#ee7fac", "v"),
    "torch": ("#008a17", "P"),
}
ORDER = ["direct", "direct_numba", "im2col", "fft", "winograd", "torch_cpu",
         "direct_cuda", "im2col_cuda", "fft_cuda", "winograd_cuda", "torch_cuda"]
TEXT, GRID = "#191919", "#d9d9d9"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 12.5, "axes.labelsize": 11,
    "axes.edgecolor": "#8c8c8c", "axes.linewidth": 0.8, "axes.labelcolor": TEXT,
    "xtick.color": "#4d4d4d", "ytick.color": "#4d4d4d", "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def title(name: str) -> str:
    return ALGORITHMS[name].title


def style(name: str):
    return STYLE[METHOD[name]]


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)
    print("✓", name)


def ordered(names):
    return [n for n in ORDER if n in set(names)]


def line_chart(df, x, y, name, chart_title, xlabel, ylabel, logy=True, xticks=None, note=None):
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    for algo in ordered(df["algorithm"]):
        d = df[df["algorithm"] == algo].sort_values(x)
        color, marker = style(algo)
        ax.plot(d[x], d[y], color=color, marker=marker, markersize=7, linewidth=2, label=title(algo))
    if logy:
        ax.set_yscale("log")
    if xticks is not None:
        ax.set_xticks(xticks)
    ax.set_title(chart_title, loc="left", color=TEXT)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
    if note:
        ax.text(0, -0.2, note, transform=ax.transAxes, fontsize=9, color="#666666", va="top")
    save(fig, name)


def md_table(df: pd.DataFrame, path: Path, caption: str, floatfmt: str = ".3f") -> None:
    TAB.mkdir(parents=True, exist_ok=True)
    text = f"## {caption}\n\n" + df.to_markdown(index=False, floatfmt=floatfmt) + "\n"
    path.write_text(text, encoding="utf-8")
    print("✓", path.name)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--db", default=str(ROOT / "results" / "convlab.db"))
    args = p.parse_args()

    b = load_benchmarks(args.db)
    ok = b[b["status"] == "ok"].copy()
    inf = load_inference(args.db)
    devices = {k: g["device_model"].iloc[0] for k, g in ok.groupby("device_kind")}
    dev_name = {"cpu": f"CPU ({devices.get('cpu', '')})", "gpu": f"GPU ({devices.get('gpu', '')})"}

    # ---------------------------------------------------------------- Експеримент 1
    e1 = ok[ok["experiment"] == "exp1_params"]
    for kind, num in (("cpu", "14"), ("gpu", "15")):
        d = e1[(e1["device_kind"] == kind) & (e1["source"] == "sweep_kernel")]
        line_chart(d, "kernel_h", "time_median_ms", f"{num} Графік час від розміру ядра {kind.upper()}",
                   f"Час згортки залежно від розміру ядра — {dev_name[kind]}",
                   "Розмір ядра K (ядро K×K)", "Час, мс (логарифмічна шкала)", xticks=[1, 3, 5, 7, 9, 11, 13, 15])
    for kind, num in (("cpu", "16"), ("gpu", "17")):
        d = e1[(e1["device_kind"] == kind) & (e1["source"] == "sweep_input")]
        fig_d = d.copy()
        line_chart(fig_d, "height", "time_median_ms", f"{num} Графік час від розміру входу {kind.upper()}",
                   f"Час згортки 3×3 залежно від розміру входу — {dev_name[kind]}",
                   "Розмір входу H = W, пікселів", "Час, мс (логарифмічна шкала)", xticks=[16, 32, 64, 128, 256])
        plt.close("all")

    t1 = e1[e1["source"] == "sweep_kernel"].pivot_table(index=["device_kind", "kernel_h"], columns="algorithm",
                                                         values="time_median_ms").reset_index()
    t1 = t1[["device_kind", "kernel_h"] + ordered(t1.columns)]
    t1.columns = ["Пристрій", "Ядро"] + [title(c) for c in t1.columns[2:]]
    md_table(t1, TAB / "exp1_kernel.md", "Експеримент 1: час (медіана, мс), вхід 1×32×64×64 → 32 канали")
    t1b = e1[e1["source"] == "sweep_input"].pivot_table(index=["device_kind", "height"], columns="algorithm",
                                                         values="time_median_ms").reset_index()
    t1b = t1b[["device_kind", "height"] + ordered(t1b.columns)]
    t1b.columns = ["Пристрій", "Вхід H=W"] + [title(c) for c in t1b.columns[2:]]
    md_table(t1b, TAB / "exp1_input.md", "Експеримент 1: час (медіана, мс), ядро 3×3, 32→32 канали")

    # ---------------------------------------------------------------- Експеримент 2 (пам'ять)
    mem = ok.dropna(subset=["peak_memory_mb"])
    for kind, num in (("cpu", "18"), ("gpu", "19")):
        d = mem[(mem["experiment"] == "exp1_params") & (mem["device_kind"] == kind) & (mem["source"] == "sweep_kernel")]
        line_chart(d, "kernel_h", "peak_memory_mb", f"{num} Графік памʼять від розміру ядра {kind.upper()}",
                   f"Пікова додаткова пам'ять залежно від розміру ядра — {dev_name[kind]}",
                   "Розмір ядра K (ядро K×K)", "Пам'ять, МБ", logy=False, xticks=[1, 3, 5, 7, 9, 11, 13, 15],
                   note="Пряма згортка виділяє лише пам'ять під результат (≈0,5 МБ на вихід 32×64×64),\n"
                        "тому її лінії лежать біля нуля й частково перекриваються.")
    input_mb = 1 * 32 * 64 * 64 * 4 / 2**20
    t2 = mem[(mem["experiment"] == "exp1_params") & (mem["source"] == "sweep_kernel")].pivot_table(
        index=["device_kind", "kernel_h"], columns="algorithm", values="peak_memory_mb").reset_index()
    t2 = t2[["device_kind", "kernel_h"] + ordered(t2.columns)]
    t2.columns = ["Пристрій", "Ядро"] + [title(c) for c in t2.columns[2:]]
    md_table(t2, TAB / "exp2_memory.md",
             f"Експеримент 2: пікова додаткова пам'ять (МБ) за виклик, вхід 1×32×64×64 ({input_mb:.2f} МБ), "
             "вихід 32×64×64 (0.50 МБ)", floatfmt=".2f")
    r_mem = mem[(mem["experiment"] == "exp3_hardware") & (mem["source"] == "resnet18")].pivot_table(
        index=["device_kind", "layer"], columns="algorithm", values="peak_memory_mb").reset_index()
    r_mem = r_mem[["device_kind", "layer"] + ordered(r_mem.columns)]
    r_mem.columns = ["Пристрій", "Шар"] + [title(c) for c in r_mem.columns[2:]]
    md_table(r_mem, TAB / "exp2_memory_resnet.md", "Експеримент 2: пікова пам'ять (МБ) на шарах ResNet-18", floatfmt=".2f")

    # ---------------------------------------------------------------- Експеримент 3
    e3 = ok[ok["experiment"] == "exp3_hardware"]
    for net, num, net_title in (("resnet18", "20", "ResNet-18"), ("vgg16", "21", "VGG-16")):
        d = e3[e3["source"] == net]
        n_layers = d["layer"].nunique()
        full = d.groupby("algorithm").filter(lambda g: g["layer"].nunique() == n_layers)
        tot = full.groupby("algorithm", as_index=False)["time_median_ms"].sum()
        tot["order"] = tot["algorithm"].map(ORDER.index)
        tot = tot.sort_values("time_median_ms", ascending=True)
        fig, ax = plt.subplots(figsize=(8.6, 0.48 * len(tot) + 1.4))
        y = np.arange(len(tot))
        colors = [style(a)[0] for a in tot["algorithm"]]
        hatches = ["" if ALGORITHMS[a].device == "cpu" else "///" for a in tot["algorithm"]]
        bars = ax.barh(y, tot["time_median_ms"], color=colors, height=0.62, edgecolor="white", linewidth=0)
        for bar, h in zip(bars, hatches):
            bar.set_hatch(h)
            bar.set_edgecolor("white")
        labels = [f"{title(a)}  [{ALGORITHMS[a].device.upper()}]" for a in tot["algorithm"]]
        ax.set_yticks(y, labels)
        ax.set_xscale("log")
        for yi, v in zip(y, tot["time_median_ms"]):
            ax.text(v * 1.08, yi, f"{v:,.1f} мс".replace(",", " "), va="center", fontsize=9.5, color=TEXT)
        ax.set_xlim(right=tot["time_median_ms"].max() * 4)
        ax.grid(axis="y", visible=False)
        ax.set_title(f"Сумарний час усіх згорткових шарів {net_title} (батч 1, вхід 224×224)", loc="left")
        ax.set_xlabel("Час, мс (логарифмічна шкала); штриховка — GPU")
        excluded = sorted(set(d["algorithm"]) - set(full["algorithm"]))
        if excluded:
            ax.text(0, -0.2 - 0.03 * (len(tot) < 8), "Не показано (виконали не всі шари): "
                    + ", ".join(title(a) for a in ordered(excluded)), transform=ax.transAxes, fontsize=9, color="#666666")
        save(fig, f"{num} Графік сумарний час {net_title}")

    # Прискорення GPU відносно CPU для кожного методу (ResNet-18 і VGG-16)
    pairs = [("direct", "direct_cuda"), ("im2col", "im2col_cuda"), ("fft", "fft_cuda"),
             ("winograd", "winograd_cuda"), ("torch_cpu", "torch_cuda")]
    rows = []
    for net in ("resnet18", "vgg16"):
        d = e3[e3["source"] == net].pivot_table(index="layer", columns="algorithm", values="time_median_ms")
        for cpu_a, gpu_a in pairs:
            if cpu_a in d and gpu_a in d:
                both = d[[cpu_a, gpu_a]].dropna()
                if len(both):
                    rows.append({"net": net, "method": METHOD[cpu_a], "cpu": cpu_a, "gpu": gpu_a,
                                 "layers": len(both), "cpu_ms": both[cpu_a].sum(), "gpu_ms": both[gpu_a].sum(),
                                 "speedup": both[cpu_a].sum() / both[gpu_a].sum()})
    sp = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    nets = [("resnet18", "ResNet-18", ""), ("vgg16", "VGG-16", "///")]
    methods = [m for m in ["direct", "im2col", "fft", "winograd", "torch"] if m in set(sp["method"])]
    x = np.arange(len(methods))
    w = 0.38
    for i, (net, net_title, hatch) in enumerate(nets):
        vals = [sp[(sp["net"] == net) & (sp["method"] == m)]["speedup"].sum() or np.nan for m in methods]
        bars = ax.bar(x + (i - 0.5) * (w + 0.02), vals, width=w, color=[STYLE[m][0] for m in methods],
                      hatch=hatch, edgecolor="white", linewidth=0, label=net_title)
        for xi, v in zip(x + (i - 0.5) * (w + 0.02), vals):
            if not np.isnan(v):
                ax.text(xi, v * 1.06, f"×{v:.0f}" if v >= 10 else f"×{v:.1f}", ha="center", fontsize=9.5, color=TEXT)
    ax.set_yscale("log")
    names = {"direct": "Пряма згортка\n(NumPy → CUDA)", "im2col": "im2col + GEMM", "fft": "FFT",
             "winograd": "Winograd", "torch": "PyTorch\n(→ cuDNN)"}
    ax.set_xticks(x, [names[m] for m in methods])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Прискорення GPU відносно CPU, разів (лог. шкала)")
    ax.set_title("Прискорення на GPU для кожного методу (сума по шарах мережі)", loc="left")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor="#9ca3af", label="ResNet-18"), Patch(facecolor="#9ca3af", hatch="///", edgecolor="white", label="VGG-16")],
              loc="upper left", bbox_to_anchor=(1.01, 1.0))
    save(fig, "22 Графік прискорення GPU відносно CPU")
    sp_t = sp.assign(net=sp["net"].map({"resnet18": "ResNet-18", "vgg16": "VGG-16"}),
                     cpu=sp["cpu"].map(title), gpu=sp["gpu"].map(title))[
        ["net", "cpu", "gpu", "layers", "cpu_ms", "gpu_ms", "speedup"]]
    sp_t.columns = ["Мережа", "CPU-реалізація", "GPU-реалізація", "Шарів", "Час CPU, мс", "Час GPU, мс", "Прискорення, разів"]
    md_table(sp_t, TAB / "exp3_speedup.md", "Експеримент 3: сумарний час по шарах і прискорення GPU", floatfmt=".2f")

    # Вплив копіювання CPU↔GPU (сітка за розміром входу)
    s = e3[(e3["source"] == "sweep_input") & (e3["device_kind"] == "gpu")]
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    for algo in ["im2col_cuda", "torch_cuda"]:
        d = s[s["algorithm"] == algo].sort_values("height")
        color, marker = style(algo)
        ax.plot(d["height"], d["time_median_ms"], color=color, marker=marker, markersize=7, lw=2,
                label=f"{title(algo)}: лише обчислення")
        ax.plot(d["height"], d["time_e2e_ms"], color=color, marker=marker, markersize=7, lw=2, ls="--",
                label=f"{title(algo)}: з копіюванням CPU↔GPU")
    c = e3[(e3["source"] == "sweep_input") & (e3["algorithm"] == "torch_cpu")].sort_values("height")
    ax.plot(c["height"], c["time_median_ms"], color="#6a4ce2", marker="X", markersize=7, lw=2, ls=":",
            label="PyTorch (CPU) для порівняння")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([16, 32, 64, 128, 256], ["16", "32", "64", "128", "256"])
    ax.set_xlabel("Розмір входу H = W, пікселів (32→32 канали, ядро 3×3)")
    ax.set_ylabel("Час, мс (логарифмічна шкала)")
    ax.set_title("Вплив копіювання даних між CPU і GPU", loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
    save(fig, "23 Графік вплив копіювання даних CPU GPU")

    for net, net_title in (("resnet18", "ResNet-18"), ("vgg16", "VGG-16")):
        t = e3[e3["source"] == net].pivot_table(index="layer", columns="algorithm", values="time_median_ms", sort=False)
        t = t[ordered(t.columns)].reset_index()
        t.columns = ["Шар"] + [title(c) for c in t.columns[1:]]
        md_table(t, TAB / f"exp3_{net}.md", f"Експеримент 3: час кожного шару {net_title} (медіана, мс; батч 1)")

    # Власна реалізація проти бібліотечної: найкраща власна / бібліотека на кожному шарі
    rows = []
    for net in ("resnet18", "vgg16"):
        for kind, lib in (("cpu", "torch_cpu"), ("gpu", "torch_cuda")):
            d = e3[(e3["source"] == net) & (e3["device_kind"] == kind)]
            for layer, g in d.groupby("layer", sort=False):
                own = g[g["is_own"] == 1]
                if lib in set(g["algorithm"]) and len(own):
                    best = own.loc[own["time_median_ms"].idxmin()]
                    lib_t = g[g["algorithm"] == lib]["time_median_ms"].iloc[0]
                    rows.append({"Мережа": {"resnet18": "ResNet-18", "vgg16": "VGG-16"}[net], "Пристрій": kind.upper(),
                                 "Шар": layer, "Найкраща власна": title(best["algorithm"]),
                                 "Її час, мс": best["time_median_ms"], "Бібліотека, мс": lib_t,
                                 "Відставання, разів": best["time_median_ms"] / lib_t})
    md_table(pd.DataFrame(rows), TAB / "exp3_own_vs_library.md",
             "Експеримент 3: найкраща власна реалізація проти бібліотечної (PyTorch / cuDNN)", floatfmt=".2f")

    # ---------------------------------------------------------------- Експеримент 4
    for kind, num in (("cpu", "24"), ("gpu", "25")):
        # логарифмічна вісь X для батчів 1, 32, 256
        d = inf[inf["device_kind"] == kind]
        fig, ax = plt.subplots(figsize=(8.6, 5.2))
        for algo in ordered(d["algorithm"]):
            dd = d[d["algorithm"] == algo].sort_values("batch_size")
            color, marker = style(algo)
            ax.plot(dd["batch_size"], dd["time_per_image_ms"], color=color, marker=marker, markersize=7, lw=2,
                    label=title(algo))
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks([1, 32, 256], ["1", "32", "256"])
        ax.set_xlabel("Розмір батчу")
        ax.set_ylabel("Час на зображення, мс (логарифмічна шкала)")
        ax.set_title(f"Інференс CNN на MNIST: час на одне зображення — {dev_name[kind]}", loc="left")
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
        save(fig, f"{num} Графік інференс CNN {kind.upper()}")

    d = inf[(inf["batch_size"] == 256) & inf["conv_time_share"].notna()].copy()
    d["order"] = d["algorithm"].map(ORDER.index)
    d = d.sort_values("order")
    fig, ax = plt.subplots(figsize=(8.6, 0.45 * len(d) + 1.4))
    y = np.arange(len(d))
    bars = ax.barh(y, d["conv_time_share"] * 100, color=[style(a)[0] for a in d["algorithm"]], height=0.62,
                   edgecolor="white", linewidth=0)
    for bar, a in zip(bars, d["algorithm"]):
        if ALGORITHMS[a].device == "gpu":
            bar.set_hatch("///")
    ax.set_yticks(y, [f"{title(a)}  [{ALGORITHMS[a].device.upper()}]" for a in d["algorithm"]])
    ax.invert_yaxis()
    for yi, v in zip(y, d["conv_time_share"] * 100):
        ax.text(v + 1, yi, f"{v:.0f}%", va="center", fontsize=9.5, color=TEXT)
    ax.set_xlim(0, 100)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Частка часу прямого проходу, що припадає на згорткові шари, %")
    ax.set_title("Частка згорткових шарів у часі інференсу CNN (батч 256)", loc="left")
    save(fig, "26 Графік частка згорткових шарів")

    t4 = inf.pivot_table(index="algorithm", columns="batch_size", values="time_per_image_ms")
    t4 = t4.loc[ordered(t4.index)].reset_index()
    acc = inf.groupby("algorithm")[["accuracy", "n_images"]].first()
    t4.insert(1, "Пристрій", t4["algorithm"].map(lambda a: ALGORITHMS[a].device.upper()))
    t4["Точність"] = t4["algorithm"].map(acc["accuracy"])
    t4["Зображень"] = t4["algorithm"].map(acc["n_images"])
    t4["algorithm"] = t4["algorithm"].map(title)
    t4.columns = ["Алгоритм", "Пристрій"] + [f"мс/зобр., батч {c}" for c in t4.columns[2:5]] + ["Точність", "Зображень"]
    md_table(t4, TAB / "exp4_inference.md", "Експеримент 4: інференс CNN на MNIST", floatfmt=".4f")

    # ---------------------------------------------------------------- Похибка (тестування)
    err = ok.groupby("algorithm")["rel_error"].agg(["max", "median"]).reset_index()
    err = err.set_index("algorithm").loc[ordered(err["algorithm"])].reset_index()
    err["algorithm"] = err["algorithm"].map(title)
    err.columns = ["Алгоритм", "Макс. відносна похибка", "Медіана відносної похибки"]
    md_table(err, TAB / "errors.md", "Відносна похибка у float32 відносно PyTorch float64 (усі вимірювання)",
             floatfmt=".2e")

    # Пристрої
    dev = b[["device_kind", "device_model", "environment"]].drop_duplicates()
    from convlab import db as dbm
    with dbm.open_db(args.db) as conn:
        dv = pd.read_sql_query("SELECT kind, model, cores, memory_gb, platform, environment FROM devices", conn)
    dv.columns = ["Тип", "Модель", "Ядер / SM", "Пам'ять, ГБ", "Платформа", "Середовище"]
    md_table(dv, TAB / "devices.md", "Обчислювальні пристрої експериментів", floatfmt=".1f")

    meta_path = ROOT / "models" / "mnist_cnn.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        hist = pd.DataFrame(meta["history"])
        hist.columns = ["Епоха", "Втрати на навчанні", "Точність на тесті"]
        md_table(hist, TAB / "training.md",
                 f"Навчання CNN ({meta['device']}, {meta['train_time_s']} с, параметрів: {meta['parameters']})",
                 floatfmt=".4f")


if __name__ == "__main__":
    main()
