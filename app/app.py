"""Веб-інтерфейс ConvLab (Streamlit).

Запуск з кореня проєкту:
    streamlit run app/app.py
"""

from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="ConvLab — дослідження 2D-згорток", page_icon="🧮", layout="wide")

pages = [
    st.Page("page_home.py", title="Головна", icon="🏠", default=True),
    st.Page("page_demo.py", title="Демо: розпізнавання цифр", icon="✍️"),
    st.Page("page_compare.py", title="Порівняння алгоритмів", icon="⚖️"),
    st.Page("page_results.py", title="Результати експериментів", icon="📊"),
]
st.navigation(pages).run()
