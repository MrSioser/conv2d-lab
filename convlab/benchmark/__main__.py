"""Командний рядок для запуску експериментів.

Приклади:
    python -m convlab.benchmark list
    python -m convlab.benchmark run exp1_params --device cpu
    python -m convlab.benchmark run exp3_hardware --device gpu --db results/convlab.db
    python -m convlab.benchmark run exp1_params --device cpu --quick   # швидка перевірка
"""

from __future__ import annotations

import argparse

from ..algorithms import ALGORITHMS
from .experiments import EXPERIMENTS, run_experiment

DEFAULT_DB = "results/convlab.db"


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m convlab.benchmark",
                                     description="Бенчмарки алгоритмів двовимірної згортки")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="показати експерименти й алгоритми")

    run = sub.add_parser("run", help="запустити експеримент")
    run.add_argument("experiment", choices=list(EXPERIMENTS))
    run.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    run.add_argument("--db", default=DEFAULT_DB, help=f"шлях до бази даних (типово {DEFAULT_DB})")
    run.add_argument("--algorithms", help="перелік через кому (типово всі доступні для пристрою)")
    run.add_argument("--quick", action="store_true", help="швидкий режим: менше конфігурацій і повторів")

    args = parser.parse_args(argv)
    if args.command == "list":
        print("Експерименти:")
        for e in EXPERIMENTS.values():
            print(f"  {e.name:15s} {e.title} ({len(e.configs)} конфігурацій)")
        print("Алгоритми:")
        for name, cls in ALGORITHMS.items():
            mark = "доступний" if cls.is_available() else "недоступний"
            kind = "власний" if cls.own else "бібліотечний"
            print(f"  {name:13s} {cls.device}  {kind:12s} {mark:12s} {cls.title}")
        return

    algos = [a.strip() for a in args.algorithms.split(",")] if args.algorithms else None
    run_experiment(args.experiment, args.device, args.db, algorithms=algos, quick=args.quick)


if __name__ == "__main__":
    main()
