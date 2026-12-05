"""Демо: класифікація рукописних цифр CNN з обраним алгоритмом згортки."""

from __future__ import annotations

import io

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from common import TEST_SET_PATH, WEIGHTS_PATH, algo_title, cpu_algorithms, file_status, load_model_meta, load_test_set
from convlab.nn import ARCHITECTURE, ConvNet, load_weights, preprocess, softmax

file_status()
st.title("✍️ Демо: розпізнавання рукописних цифр")

if not WEIGHTS_PATH.exists() or not TEST_SET_PATH.exists():
    st.warning("Немає навченої моделі або тестової вибірки. Навчіть модель: "
               "`python -m convlab.nn.train` (або в ноутбуці Colab) і скопіюйте файли "
               "`models/mnist_cnn.npz` та `data/mnist_test.npz` у проєкт.")
    st.stop()

meta = load_model_meta()
if meta:
    st.caption(f"Модель: {meta.get('architecture', 'CNN')}. Точність на тестовій вибірці MNIST "
               f"після навчання: {meta['test_accuracy']:.2%}.")


@st.cache_resource(show_spinner=False)
def get_net(algorithm: str) -> ConvNet:
    return ConvNet(load_weights(WEIGHTS_PATH), algorithm)


def image_from_upload(data: bytes) -> np.ndarray:
    """Зображення користувача → 28×28, світла цифра на темному тлі (як у MNIST)."""
    img = Image.open(io.BytesIO(data)).convert("L")
    arr = np.asarray(img, dtype=np.float32)
    if arr.mean() > 127:  # темна цифра на світлому тлі — інвертуємо
        img = ImageOps.invert(img)
    img = ImageOps.pad(img, (20, 20), color=0)  # MNIST: цифра 20×20 у полі 28×28
    canvas = Image.new("L", (28, 28), 0)
    canvas.paste(img, (4, 4))
    return np.asarray(canvas, dtype=np.uint8)


images, labels = load_test_set()

col_in, col_out = st.columns([1, 2], gap="large")
with col_in:
    st.subheader("Вхідне зображення")
    source = st.radio("Джерело", ["Тестова вибірка MNIST", "Власне зображення"], horizontal=True)
    true_label = None
    if source == "Тестова вибірка MNIST":
        if "sample_idx" not in st.session_state:
            st.session_state.sample_idx = 0
        if st.button("🎲 Випадкове зображення"):
            st.session_state.sample_idx = int(np.random.default_rng().integers(len(images)))
        idx = st.number_input("Номер зображення", 0, len(images) - 1, key="sample_idx")
        image = images[idx]
        true_label = int(labels[idx])
    else:
        up = st.file_uploader("Файл PNG/JPG з однією цифрою", type=["png", "jpg", "jpeg"])
        if up is None:
            st.info("Завантажте зображення цифри.")
            st.stop()
        image = image_from_upload(up.getvalue())

    st.image(Image.fromarray(image).resize((196, 196), Image.NEAREST),
             caption="28×28 пікселів (збільшено)" + (f", правильна відповідь: {true_label}" if true_label is not None else ""))

    algorithm = st.selectbox("Алгоритм згортки", cpu_algorithms(own_only=True),
                             index=cpu_algorithms(own_only=True).index("im2col"),
                             format_func=algo_title)

net = get_net(algorithm)
net.reset_timers()
x = preprocess(image[None])
net.forward(x, timed=False)  # прогрів (компіляція Numba тощо)
logits, kept = net.forward(x, timed=True, keep=["conv1", "conv2"])
probs = softmax(logits)[0]
pred = int(probs.argmax())

with col_out:
    st.subheader("Результат")
    m1, m2, m3 = st.columns(3)
    m1.metric("Розпізнана цифра", pred)
    m2.metric("Впевненість", f"{probs[pred]:.1%}")
    total_ms = sum(net.layer_times.values())
    m3.metric("Час прямого проходу", f"{total_ms:.2f} мс")
    if true_label is not None:
        (st.success if pred == true_label else st.error)(
            f"Правильна відповідь: {true_label} — {'збігається' if pred == true_label else 'помилка'}")

    prob_df = pd.DataFrame({"Цифра": [str(i) for i in range(10)], "Ймовірність": probs})
    st.altair_chart(
        alt.Chart(prob_df).mark_bar().encode(
            x=alt.X("Цифра:N", sort=None), y=alt.Y("Ймовірність:Q", scale=alt.Scale(domain=[0, 1])),
            color=alt.condition(alt.datum["Цифра"] == str(pred), alt.value("#2563eb"), alt.value("#94a3b8")),
        ).properties(height=220, title="Ймовірності класів"),
        width="stretch",
    )

    times = pd.DataFrame({
        "Шар": list(net.layer_times),
        "Тип": [l["type"] for l in ARCHITECTURE],
        "Час, мс": list(net.layer_times.values()),
    })
    conv_share = times.loc[times["Тип"] == "conv", "Час, мс"].sum() / max(total_ms, 1e-9)
    st.altair_chart(
        alt.Chart(times).mark_bar().encode(
            x=alt.X("Час, мс:Q"), y=alt.Y("Шар:N", sort=None, axis=alt.Axis(labelOverlap=False)),
            color=alt.condition(alt.datum["Тип"] == "conv", alt.value("#dc2626"), alt.value("#94a3b8")),
        ).properties(height=320, title=f"Час шарів (червоні — згорткові, {conv_share:.0%} загального часу)"),
        width="stretch",
    )

st.subheader("Карти ознак згорткових шарів")
st.caption("Кожен квадрат — вихід одного фільтра (каналу) після згортки: світліші ділянки — сильніший відгук.")


def feature_grid(maps: np.ndarray, cols: int, scale: int) -> Image.Image:
    """Карти ознак (C, H, W) → одне зображення-сітка з нормалізацією кожної карти."""
    c, h, w = maps.shape
    rows = int(np.ceil(c / cols))
    pad = 2
    grid = np.full((rows * (h + pad) + pad, cols * (w + pad) + pad), 255, dtype=np.uint8)
    for i in range(c):
        m = maps[i]
        m = (m - m.min()) / (np.ptp(m) or 1.0)
        r, k = divmod(i, cols)
        grid[pad + r * (h + pad): pad + r * (h + pad) + h, pad + k * (w + pad): pad + k * (w + pad) + w] = (m * 255).astype(np.uint8)
    img = Image.fromarray(grid)
    return img.resize((img.width * scale, img.height * scale), Image.NEAREST)


f1, f2 = st.columns(2)
with f1:
    st.image(feature_grid(kept["conv1"][0], cols=8, scale=3), caption="conv1: 16 карт 28×28")
with f2:
    st.image(feature_grid(kept["conv2"][0], cols=8, scale=4), caption="conv2: 32 карти 14×14")
