"""Головна сторінка: призначення системи, алгоритми, стан даних."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from common import ALGORITHMS, file_status
from convlab.device_info import describe_cpu, describe_gpu, library_versions

file_status()

st.title("ConvLab — дослідження методів реалізації двовимірних згорток")
st.markdown(
    "Система порівнює різні методи обчислення двовимірної згортки — основної операції "
    "згорткових нейронних мереж — за часом виконання, витратами пам'яті й точністю, "
    "на центральному процесорі та на графічному прискорювачі."
)

st.subheader("Розділи")
c1, c2, c3 = st.columns(3)
with c1:
    st.markdown("**✍️ Демо**  \nРозпізнавання рукописних цифр нейромережею, у якій можна обрати "
                "алгоритм згортки; карти ознак і час кожного шару.")
with c2:
    st.markdown("**⚖️ Порівняння**  \nЗапуск згортки з власними параметрами всіма алгоритмами "
                "на цьому комп'ютері: час, пам'ять, похибка.")
with c3:
    st.markdown("**📊 Результати**  \nГрафіки й таблиці експериментів, виконаних на CPU і GPU "
                "(з бази даних).")

st.subheader("Реалізовані алгоритми")
rows = [
    {
        "Назва": cls.name,
        "Метод": cls.title,
        "Пристрій": cls.device.upper(),
        "Тип": "власний" if cls.own else "бібліотечний еталон",
        "Доступний тут": "так" if cls.is_available() else "ні",
    }
    for cls in ALGORITHMS.values()
]
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=36 * (len(rows) + 1) + 3)

st.subheader("Цей комп'ютер")
cpu = describe_cpu()
gpu = describe_gpu()
info = {
    "Процесор": cpu["model"],
    "Логічних ядер": cpu["cores"],
    "Оперативна пам'ять, ГБ": cpu["memory_gb"],
    "Система": cpu["platform"],
    "GPU (NVIDIA CUDA)": gpu["model"] if gpu else "немає — GPU-алгоритми недоступні",
}
st.table(pd.DataFrame({"Параметр": list(info), "Значення": [str(v) for v in info.values()]}))
with st.expander("Версії бібліотек"):
    st.json(library_versions())
