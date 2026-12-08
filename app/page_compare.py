"""Порівняння алгоритмів: згортка з параметрами користувача на цьому комп'ютері."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from common import DB_PATH, algo_title, cpu_algorithms, file_status
from convlab import db
from convlab.algorithms import ALGORITHMS
from convlab.benchmark import ConvConfig, measure
from convlab.benchmark.experiments import MAX_MACS
from convlab.device_info import describe_cpu

file_status()
st.title("⚖️ Порівняння алгоритмів згортки")
st.markdown("Задайте параметри згорткового шару — система виконає його кожним обраним "
            "алгоритмом на процесорі цього комп'ютера й порівняє з еталоном PyTorch (float64).")

with st.form("params"):
    c1, c2, c3, c4 = st.columns(4)
    n = c1.number_input("Батч N", 1, 64, 1)
    c = c2.number_input("Вхідні канали C", 1, 512, 32)
    h = c3.number_input("Висота й ширина входу", 4, 512, 64)
    oc = c4.number_input("Вихідні канали OC", 1, 512, 32)
    c5, c6, c7, c8 = st.columns(4)
    k = c5.selectbox("Розмір ядра", [1, 3, 5, 7, 9, 11, 13, 15], index=1)
    stride = c6.selectbox("Крок (stride)", [1, 2, 3], index=0)
    padding = c7.number_input("Доповнення (padding)", 0, 7, 1)
    dtype = c8.selectbox("Тип даних", ["float32", "float64"])
    algos = st.multiselect("Алгоритми", cpu_algorithms(), default=cpu_algorithms(), format_func=algo_title)
    save = st.checkbox("Зберегти результати в базу даних (експеримент «interactive»)")
    submitted = st.form_submit_button("▶ Запустити", type="primary")

if not submitted:
    st.stop()

cfg = ConvConfig("interactive", f"{n}x{c}x{h}x{h}->{oc} k{k} s{stride} p{padding}",
                 int(n), int(c), int(h), int(h), int(oc), int(k), int(k), int(stride), int(padding), dtype)
if cfg.out_hw[0] < 1:
    st.error("Ядро більше за доповнений вхід — змініть параметри.")
    st.stop()

st.caption(f"Шар: {cfg.label}; вихід {cfg.out_hw[0]}×{cfg.out_hw[1]}; "
           f"{cfg.macs / 1e6:,.1f} млн операцій множення-додавання.".replace(",", " "))

rows = []
progress = st.progress(0.0)
for i, name in enumerate(algos):
    cls = ALGORITHMS[name]
    progress.progress(i / len(algos), text=f"Виконується: {cls.title}")
    if cfg.macs > MAX_MACS.get(name, float("inf")):
        res = {"status": "skipped", "message": "занадто великий шар для цієї реалізації"}
    else:
        try:
            res = measure(cls(), cfg, min_repeats=3, max_repeats=15, target_seconds=0.5, e2e_repeats=1)
        except Exception as e:
            res = {"status": "error", "message": str(e)}
    rows.append({"algorithm": name, **res})
progress.empty()

df = pd.DataFrame(rows)
df["Алгоритм"] = df["algorithm"].map(algo_title)
ok = df[df["status"] == "ok"].copy()

if save and len(df):
    with db.open_db(DB_PATH) as conn:
        dev = db.get_or_create_device(conn, describe_cpu())
        cfg_id = db.get_or_create_config(conn, cfg)
        for r in rows:
            db.insert_benchmark_run(conn, "interactive", db.get_or_create_algorithm(conn, ALGORITHMS[r["algorithm"]]),
                                    dev, cfg_id, r)
    st.success("Результати збережено в базу даних.")

if len(ok):
    best = ok.loc[ok["time_median_ms"].idxmin()]
    own = ok[ok["algorithm"].map(lambda a: ALGORITHMS[a].own)]
    m1, m2 = st.columns(2)
    m1.metric(f"Найшвидший загалом: {best['Алгоритм']}", f"{best['time_median_ms']:.3f} мс")
    if len(own):
        best_own = own.loc[own["time_median_ms"].idxmin()]
        m2.metric(f"Найшвидша власна реалізація: {best_own['Алгоритм']}", f"{best_own['time_median_ms']:.3f} мс")

    g1, g2 = st.columns(2)
    with g1:
        st.altair_chart(
            alt.Chart(ok).mark_bar().encode(
                x=alt.X("time_median_ms:Q", title="Час (медіана), мс", scale=alt.Scale(type="symlog", constant=0.01),
                          axis=alt.Axis(values=[0, 0.1, 1, 10, 100, 1000, 10000], format="~g")),
                y=alt.Y("Алгоритм:N", sort="x", axis=alt.Axis(labelLimit=260)),
                tooltip=["Алгоритм", alt.Tooltip("time_median_ms:Q", format=".3f")],
            ).properties(title="Час виконання (шкала, близька до логарифмічної)", height=260),
            width="stretch",
        )
    with g2:
        mem = ok.dropna(subset=["peak_memory_mb"])
        if len(mem):
            st.altair_chart(
                alt.Chart(mem).mark_bar(color="#f59e0b").encode(
                    x=alt.X("peak_memory_mb:Q", title="Пікова пам'ять, МБ"),
                    y=alt.Y("Алгоритм:N", sort="x", axis=alt.Axis(labelLimit=260)),
                ).properties(title="Додаткова пам'ять під час обчислення", height=260),
                width="stretch",
            )

for col in ("time_median_ms", "time_min_ms", "peak_memory_mb", "rel_error", "gflops", "repeats"):
    if col in df:
        df[col] = pd.to_numeric(df[col], errors="coerce")
if "message" in df:
    df["message"] = df["message"].fillna("")
table = df.rename(columns={
    "status": "Статус", "time_median_ms": "Час (медіана), мс", "time_min_ms": "Мін. час, мс",
    "peak_memory_mb": "Пам'ять, МБ", "rel_error": "Відносна похибка", "gflops": "GFLOPS", "repeats": "Повторів",
    "message": "Примітка",
})
cols = ["Алгоритм", "Статус", "Час (медіана), мс", "Мін. час, мс", "Пам'ять, МБ", "Відносна похибка", "GFLOPS",
        "Повторів", "Примітка"]
# Пам'ять PyTorch на CPU не вимірюється: показуємо «—», а не None (тому стовпець текстовий).
if "Пам'ять, МБ" in table:
    table["Пам'ять, МБ"] = table["Пам'ять, МБ"].map(lambda v: "—" if pd.isna(v) else f"{v:.2f}")
st.dataframe(table[[col for col in cols if col in table]], hide_index=True, width="stretch",
             column_config={"Відносна похибка": st.column_config.NumberColumn(format="%.2e"),
                            "Час (медіана), мс": st.column_config.NumberColumn(format="%.3f"),
                            "Мін. час, мс": st.column_config.NumberColumn(format="%.3f"),
                            "Пам'ять, МБ": st.column_config.TextColumn(),
                            "GFLOPS": st.column_config.NumberColumn(format="%.2f")})
