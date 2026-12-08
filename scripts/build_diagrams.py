"""Збирає всі діаграми: генерує блок-схеми й рендерить .dot → PNG (Graphviz).

Запуск з кореня проєкту:  python scripts/build_diagrams.py
Результат: docs/diagrams/png/<номер> <назва>.png
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "docs" / "diagrams"
OUT = SRC / "png"

#: Файл .dot → назва рисунка.
DIAGRAMS = {
    "01_structure": "01 Структурна схема системи",
    "02_dfd": "02 Діаграма потоків даних (DFD)",
    "03_classes_algorithms": "03 Діаграма класів алгоритмів згортки",
    "04_classes_other": "04 Діаграма класів модулів бенчмарків і нейромережі",
    "05_components": "05 Діаграма компонентів",
    "06_er": "06 Схема бази даних",
    "07_use_cases": "07 Діаграма варіантів використання",
    "08_flow_direct": "08 Блок-схема прямої згортки",
    "09_flow_im2col": "09 Блок-схема im2col",
    "10_flow_fft": "10 Блок-схема FFT-згортки",
    "11_flow_winograd": "11 Блок-схема алгоритму Винограда",
    "12_flow_measure": "12 Блок-схема методики вимірювання",
    "13_flow_experiment": "13 Блок-схема виконання експерименту",
    "27_problem_tree": "27 Дерево проблеми",
    "28_goal_tree": "28 Дерево цілей",
}


def main() -> None:
    if shutil.which("dot") is None:
        raise SystemExit("Потрібен Graphviz (команда dot): brew install graphviz / apt install graphviz")
    subprocess.run(["python3", str(ROOT / "scripts" / "flowcharts.py")], check=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for stem, title in DIAGRAMS.items():
        subprocess.run(["dot", "-Tpng", str(SRC / f"{stem}.dot"), "-o", str(OUT / f"{title}.png")],
                       check=True, cwd=SRC)
        print("✓", title)
    # 29 — діаграма послідовності (matplotlib)
    subprocess.run(["python3", str(ROOT / "scripts" / "sequence_diagram.py")], check=True)


if __name__ == "__main__":
    main()
