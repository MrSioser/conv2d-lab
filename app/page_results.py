"""Результати експериментів з бази даних: графіки й таблиці."""

from __future__ import annotations

import json

import altair as alt
import pandas as pd
import streamlit as st

from common import ALGO_ORDER, DB_PATH, algo_title, color_scale, db_mtime, file_status, load_benchmarks, load_inference

file_status()
st.title("📊 Результати експериментів")

if not DB_PATH.exists():
    st.warning("Базу даних `results/convlab.db` не знайдено. Запустіть експерименти "
               "(`python -m convlab.benchmark run …`) або скопіюйте базу з Google Colab.")
    st.stop()

bench = load_benchmarks(db_mtime())
infer = load_inference(db_mtime())
ok = bench[bench["status"] == "ok"].copy()

devices = sorted(bench["device_label"].unique())
st.sidebar.markdown("**Фільтри**")
sel_devices = st.sidebar.multiselect("Пристрої", devices, default=devices)
algos_present = [a for a in ALGO_ORDER if a in set(bench["algorithm"])]
sel_algos = st.sidebar.multiselect("Алгоритми", algos_present, default=algos_present, format_func=algo_title)
log_scale = st.sidebar.toggle("Логарифмічна шкала часу", value=True)
ok = ok[ok["device_label"].isin(sel_devices) & ok["algorithm"].isin(sel_algos)]

y_scale = alt.Scale(type="log") if log_scale else alt.Scale(type="linear")
# Для стовпчиків логарифмічна шкала не підходить (стовпчик починається з нуля),
# тому для них — symlog: майже логарифмічна, але визначена в нулі.
bar_scale = alt.Scale(type="symlog", constant=0.01) if log_scale else alt.Scale(type="linear")
TICKS = [0, 0.1, 1, 10, 100, 1000, 10000]
bar_axis = alt.Axis(values=TICKS, format="~g") if log_scale else alt.Axis()
color = alt.Color("algorithm_title:N", title="Алгоритм", scale=color_scale(), legend=alt.Legend(labelLimit=220))
tooltip = ["algorithm_title", "device_label", "layer",
           alt.Tooltip("time_median_ms:Q", title="час, мс", format=".3f"),
           alt.Tooltip("peak_memory_mb:Q", title="пам'ять, МБ", format=".2f")]

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. Параметри згортки", "2. Пам'ять", "3. CPU проти GPU", "4. Інференс CNN", "Усі дані"])

# ------------------------------------------------------------------ Експеримент 1
with tab1:
    e1 = ok[ok["experiment"] == "exp1_params"]
    if e1.empty:
        st.info("Немає даних експерименту 1.")
    else:
        for dev in sorted(e1["device_label"].unique()):
            st.markdown(f"#### {dev}")
            d = e1[e1["device_label"] == dev]
            c1, c2 = st.columns(2)
            with c1:
                k = d[d["source"] == "sweep_kernel"]
                st.altair_chart(alt.Chart(k).mark_line(point=True).encode(
                    x=alt.X("kernel_h:O", title="Розмір ядра (K×K)"),
                    y=alt.Y("time_median_ms:Q", title="Час, мс", scale=y_scale),
                    color=color, tooltip=tooltip,
                ).properties(title="Час залежно від розміру ядра (вхід 1×32×64×64)", height=320), width="stretch")
            with c2:
                s = d[d["source"] == "sweep_input"]
                st.altair_chart(alt.Chart(s).mark_line(point=True).encode(
                    x=alt.X("height:O", title="Розмір входу (H = W)"),
                    y=alt.Y("time_median_ms:Q", title="Час, мс", scale=y_scale),
                    color=color, tooltip=tooltip,
                ).properties(title="Час залежно від розміру входу (ядро 3×3)", height=320), width="stretch")

# ------------------------------------------------------------------ Експеримент 2
with tab2:
    mem = ok.dropna(subset=["peak_memory_mb"])
    mk = mem[(mem["source"] == "sweep_kernel")]
    if mem.empty:
        st.info("Немає даних про пам'ять.")
    else:
        st.markdown("Пікова додаткова пам'ять під час одного виклику згортки (включно з результатом). "
                    "Для PyTorch на CPU не вимірюється.")
        for dev in sorted(mk["device_label"].unique()):
            d = mk[mk["device_label"] == dev]
            st.altair_chart(alt.Chart(d).mark_line(point=True).encode(
                x=alt.X("kernel_h:O", title="Розмір ядра (K×K)"),
                y=alt.Y("peak_memory_mb:Q", title="Пам'ять, МБ"),
                color=color, tooltip=tooltip,
            ).properties(title=f"Пам'ять залежно від розміру ядра — {dev}", height=320), width="stretch")
        r = mem[(mem["experiment"] == "exp3_hardware") & (mem["source"] == "resnet18")]
        for dev in sorted(r["device_label"].unique()):
            st.altair_chart(alt.Chart(r[r["device_label"] == dev]).mark_bar().encode(
                x=alt.X("layer:N", title="Шар ResNet-18", sort=None),
                y=alt.Y("peak_memory_mb:Q", title="Пам'ять, МБ"),
                xOffset="algorithm_title:N", color=color, tooltip=tooltip,
            ).properties(title=f"Пам'ять на шарах ResNet-18 — {dev}", height=340), width="stretch")

# ------------------------------------------------------------------ Експеримент 3
with tab3:
    e3 = ok[ok["experiment"] == "exp3_hardware"]
    if e3.empty:
        st.info("Немає даних експерименту 3.")
    else:
        net = st.radio("Мережа", ["resnet18", "vgg16"], horizontal=True,
                       format_func=lambda s: {"resnet18": "ResNet-18", "vgg16": "VGG-16"}[s])
        d = e3[e3["source"] == net]
        st.altair_chart(alt.Chart(d).mark_bar().encode(
            x=alt.X("layer:N", title="Шар", sort=None),
            y=alt.Y("time_median_ms:Q", title="Час, мс", scale=bar_scale, axis=bar_axis),
            xOffset="algorithm_title:N", color=color, tooltip=tooltip,
        ).properties(title="Час обчислення на кожному шарі", height=380), width="stretch")

        st.markdown("**Сумарний час на всіх шарах мережі** (лише алгоритми, що виконали всі шари)")
        n_layers = d["layer"].nunique()
        full = d.groupby(["algorithm_title", "device_label"]).filter(lambda g: g["layer"].nunique() == n_layers)
        total = full.groupby(["algorithm_title", "device_label"], as_index=False)["time_median_ms"].sum()
        st.altair_chart(alt.Chart(total).mark_bar().encode(
            x=alt.X("time_median_ms:Q", title="Сумарний час, мс", scale=bar_scale, axis=bar_axis),
            y=alt.Y("algorithm_title:N", title=None, sort="x", axis=alt.Axis(labelLimit=260)),
            color=alt.Color("device_label:N", title="Пристрій", legend=alt.Legend(labelLimit=300, orient="bottom")),
            yOffset="device_label:N",
            tooltip=["algorithm_title", "device_label", alt.Tooltip("time_median_ms:Q", format=".2f")],
        ).properties(height=320), width="stretch")

        s = e3[(e3["source"] == "sweep_input") & (e3["device_kind"] == "gpu")]
        if len(s):
            s = s.melt(id_vars=["algorithm_title", "height"], value_vars=["time_median_ms", "time_e2e_ms"],
                       var_name="what", value_name="ms")
            s["what"] = s["what"].map({"time_median_ms": "лише обчислення", "time_e2e_ms": "з копіюванням CPU↔GPU"})
            st.altair_chart(alt.Chart(s).mark_line(point=True).encode(
                x=alt.X("height:O", title="Розмір входу (H = W)"),
                y=alt.Y("ms:Q", title="Час, мс", scale=y_scale),
                color=alt.Color("algorithm_title:N", title="Алгоритм", scale=color_scale(), legend=alt.Legend(labelLimit=220)),
                strokeDash=alt.StrokeDash("what:N", title="Вимірювання"),
            ).properties(title="GPU: вплив копіювання даних між CPU і GPU", height=340), width="stretch")

# ------------------------------------------------------------------ Експеримент 4
with tab4:
    inf = infer[infer["device_label"].isin(sel_devices) & infer["algorithm"].isin(sel_algos)]
    if inf.empty:
        st.info("Немає даних експерименту 4.")
    else:
        st.altair_chart(alt.Chart(inf).mark_line(point=True).encode(
            x=alt.X("batch_size:O", title="Розмір батчу"),
            y=alt.Y("time_per_image_ms:Q", title="Час на зображення, мс", scale=y_scale),
            color=alt.Color("algorithm_title:N", title="Алгоритм", scale=color_scale(), legend=alt.Legend(labelLimit=220)),
            strokeDash=alt.StrokeDash("device_kind:N", title="Пристрій"),
            tooltip=["algorithm_title", "device_label", "batch_size", alt.Tooltip("accuracy:Q", format=".4f"),
                     alt.Tooltip("time_per_image_ms:Q", format=".4f")],
        ).properties(title="Інференс CNN на MNIST: час на одне зображення", height=360), width="stretch")
        show = inf[["algorithm_title", "device_label", "batch_size", "n_images", "accuracy",
                    "time_per_image_ms", "conv_time_share"]].rename(columns={
            "algorithm_title": "Алгоритм", "device_label": "Пристрій", "batch_size": "Батч",
            "n_images": "Зображень", "accuracy": "Точність", "time_per_image_ms": "мс/зображення",
            "conv_time_share": "Частка згорток"})
        st.dataframe(show, hide_index=True, width="stretch", column_config={
            "Точність": st.column_config.NumberColumn(format="%.4f"),
            "мс/зображення": st.column_config.NumberColumn(format="%.4f"),
            "Частка згорток": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1)})
        with st.expander("Час кожного шару (мс, середнє на батч)"):
            layers = pd.DataFrame([{"Алгоритм": r.algorithm_title, "Пристрій": r.device_label, "Батч": r.batch_size,
                                    **json.loads(r.layer_times_json or "{}")} for r in inf.itertuples()])
            st.dataframe(layers, hide_index=True, width="stretch")

# ------------------------------------------------------------------ Усі дані
with tab5:
    st.dataframe(bench, hide_index=True, width="stretch")
    st.download_button("⬇ Завантажити CSV", bench.to_csv(index=False).encode("utf-8"),
                       "convlab_benchmarks.csv", "text/csv")
