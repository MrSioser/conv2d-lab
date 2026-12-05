"""Генерація блок-схем алгоритмів (Graphviz) у стилі ГОСТ 19.701-90 / ISO 5807.

Позначення: термінатор — овал «Початок»/«Кінець»; дані — паралелограм; процес —
прямокутник; рішення — ромб; межа циклу — шестикутник (початок і кінець циклу).
Кожна блок-схема описується списком кроків; гілки задаються вручну.
"""

from __future__ import annotations

from pathlib import Path

HEADER = """digraph G {
  graph [rankdir=TB, fontname="DejaVu Sans", pad=0.3, nodesep=0.5, ranksep=0.32, dpi=200, splines=polyline];
  node  [fontname="DejaVu Sans", fontsize=11, style=filled, fillcolor="#ffffff", color="#1e293b", penwidth=1.3, width=3.6, margin="0.15,0.06"];
  edge  [fontname="DejaVu Sans", fontsize=10, color="#1e293b", arrowsize=0.7];
"""

SHAPES = {
    "term": 'shape=box, style="rounded,filled", width=1.8',
    "io": "shape=parallelogram",
    "proc": "shape=box",
    "dec": "shape=diamond, width=3.0, height=1.1",
    "loop": "shape=hexagon",
    "sub": "shape=box, peripheries=2",
}


def esc(text: str) -> str:
    return text.replace('"', '\\"')


def build(name: str, steps, extra_edges=(), out_dir: Path = Path("docs/diagrams")) -> Path:
    """``steps``: [(id, kind, text), ...] у порядку основного потоку. Ребро між
    сусідніми кроками додається автоматично, якщо id не починається з «!»
    (це означає «не з'єднувати з попереднім»)."""
    lines = [HEADER]
    prev = None
    for sid, kind, text in steps:
        link = not sid.startswith("!")
        sid = sid.lstrip("!")
        kind, _, main_label = kind.partition(":")
        group = ', group="main"' if link else ""
        lines.append(f'  {sid} [label="{esc(text)}", {SHAPES[kind]}{group}];')
        if prev is not None and link:
            lbl = ""
            if isinstance(prev, tuple):
                prev, lbl = prev
            lines.append(f'  {prev} -> {sid}' + (f' [xlabel="{lbl}"]' if lbl else "") + ";")
        prev = sid
        if kind == "dec":
            prev = (sid, main_label or "Так")
    for e in extra_edges:
        lines.append("  " + e + ";")
    lines.append("}")
    path = out_dir / f"{name}.dot"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> None:
    out = Path(__file__).resolve().parents[1] / "docs" / "diagrams"

    # 08. Пряма згортка (за визначенням; так працюють direct_numba і direct_cuda)
    build("08_flow_direct", [
        ("s", "term", "Початок"),
        ("in", "io", "Вхід: x (N, C, H, W), w (OC, C, KH, KW),\nb (OC), stride, padding"),
        ("chk", "dec", "Аргументи\nкоректні?"),
        ("pad", "proc", "Доповнити вхід нулями (padding)"),
        ("osz", "proc", "OH = (H + 2·pad − KH) / stride + 1\nOW = (W + 2·pad − KW) / stride + 1"),
        ("l1", "loop", "Цикл для n = 0…N−1, o = 0…OC−1"),
        ("l2", "loop", "Цикл для i = 0…OH−1, j = 0…OW−1"),
        ("acc0", "proc", "s = 0"),
        ("l3", "loop", "Цикл для c = 0…C−1, p = 0…KH−1, q = 0…KW−1"),
        ("mac", "proc", "s = s + x[n, c, i·stride + p, j·stride + q] · w[o, c, p, q]"),
        ("e3", "loop", "Кінець циклу по c, p, q"),
        ("st", "proc", "y[n, o, i, j] = s + b[o]"),
        ("e2", "loop", "Кінець циклу по i, j"),
        ("e1", "loop", "Кінець циклу по n, o"),
        ("out", "io", "Вихід: y (N, OC, OH, OW)"),
        ("f", "term", "Кінець"),
        ("!err", "proc", "Повідомлення про помилку\n(ValueError)"),
    ], [
        'chk -> err [xlabel="Ні"]', "err -> f",
        "{rank=same; chk; err}",
    ], out)

    # 09. im2col + GEMM
    build("09_flow_im2col", [
        ("s", "term", "Початок"),
        ("in", "io", "Вхід: x (N, C, H, W), w (OC, C, KH, KW),\nb (OC), stride, padding"),
        ("pad", "proc", "Перевірка аргументів,\nдоповнення входу нулями"),
        ("osz", "proc", "Обчислити OH, OW;\nK = C · KH · KW"),
        ("win", "proc", "Сформувати представлення вікон входу\n(N, C, OH, OW, KH, KW) без копіювання"),
        ("cols", "proc", "im2col: скопіювати вікна в матрицю\ncols розміром (N·OH·OW) × K"),
        ("wm", "proc", "Перетворити ваги в матрицю\nWm розміром K × OC"),
        ("gemm", "sub", "Y = cols · Wm\n(множення матриць, BLAS / cuBLAS)"),
        ("resh", "proc", "Переформувати Y: (N·OH·OW, OC) → (N, OC, OH, OW)"),
        ("bias", "proc", "y = y + b"),
        ("out", "io", "Вихід: y (N, OC, OH, OW)"),
        ("f", "term", "Кінець"),
    ], [], out)

    # 10. FFT-згортка
    build("10_flow_fft", [
        ("s", "term", "Початок"),
        ("in", "io", "Вхід: x (N, C, H, W), w (OC, C, KH, KW),\nb (OC), stride, padding"),
        ("pad", "proc", "Перевірка аргументів,\nдоповнення входу нулями"),
        ("len", "proc", "FH = next_fast_len(H + KH − 1)\nFW = next_fast_len(W + KW − 1)"),
        ("flip", "proc", "Перевернути ядра по осях h і w\n(кореляція → згортка)"),
        ("fx", "sub", "X̂ = rFFT2(x) розміром FH × FW"),
        ("fw", "sub", "K̂ = rFFT2(перевернуті ядра) розміром FH × FW"),
        ("mul", "sub", "Для кожної частоти (u, v):\nŶ[:, :, u, v] = X̂[:, :, u, v] · K̂[:, :, u, v]ᵀ\n(N × C) · (C × OC)"),
        ("ifft", "sub", "y_full = irFFT2(Ŷ)"),
        ("crop", "proc", "Вирізати valid-частину:\ny = y_full[:, :, KH−1 : H, KW−1 : W]"),
        ("dst", "dec", "stride > 1?"),
        ("sub", "proc", "Проріджування: y = y[:, :, ::stride, ::stride]"),
        ("bias", "proc", "y = y + b"),
        ("out", "io", "Вихід: y (N, OC, OH, OW)"),
        ("f", "term", "Кінець"),
    ], ['dst -> bias [xlabel="Ні"]'], out)

    # 11. Winograd F(2×2, 3×3)
    build("11_flow_winograd", [
        ("s", "term", "Початок"),
        ("in", "io", "Вхід: x (N, C, H, W), w (OC, C, 3, 3),\nb (OC), stride, padding"),
        ("chk", "dec", "Ядро 3×3\nі stride = 1?"),
        ("pad", "proc", "Доповнити вхід нулями (padding)"),
        ("tiles", "proc", "OH = H − 2, OW = W − 2\nTH = ⌈OH / 2⌉, TW = ⌈OW / 2⌉, P = N·TH·TW;\nдоповнити вхід до (2·TH + 2) × (2·TW + 2)"),
        ("d", "proc", "Блоки входу 4×4 з кроком 2 →\nматриця D розміром 16 × (C·P)"),
        ("v", "sub", "V = (Bᵀ ⊗ Bᵀ) · D   [перетворення входу]"),
        ("u", "sub", "U = (G ⊗ G) · W₉   [перетворення ядер]"),
        ("m", "sub", "M[k] = U[k] · V[k], k = 1…16\n(16 множень матриць (OC × C) · (C × P))"),
        ("y", "sub", "Y = (Aᵀ ⊗ Aᵀ) · M   [зворотне перетворення]"),
        ("asm", "proc", "Зібрати блоки 2×2 у вихід,\nобрізати до OH × OW"),
        ("bias", "proc", "y = y + b"),
        ("out", "io", "Вихід: y (N, OC, OH, OW)"),
        ("f", "term", "Кінець"),
        ("!err", "proc", "Алгоритм не підтримує параметри\n(NotImplementedError)"),
    ], ['chk -> err [xlabel="Ні"]', "err -> f", "{rank=same; chk; err}"], out)

    # 12. Методика вимірювання однієї згортки (benchmark.measure)
    build("12_flow_measure", [
        ("s", "term", "Початок"),
        ("in", "io", "Вхід: алгоритм, конфігурація шару"),
        ("gen", "proc", "Згенерувати x, w, b\n(нормальний розподіл, фіксоване зерно)"),
        ("sup", "dec", "Алгоритм підтримує\nпараметри?"),
        ("dev", "proc", "Скопіювати x, w, b на пристрій алгоритму"),
        ("wl", "loop", "Прогрів: 2 виклики"),
        ("wc", "proc", "Згортка + синхронізація пристрою"),
        ("we", "loop", "Кінець прогріву"),
        ("rep", "proc", "R = обмежити(1 с / час одного виклику, 3, 30)"),
        ("tl", "loop", "Цикл r = 1…R"),
        ("tc", "proc", "t[r] = час (згортка + синхронізація)"),
        ("te", "loop", "Кінець циклу по r"),
        ("e2e", "proc", "Час e2e: копіювання на пристрій → згортка →\nкопіювання назад (до 5 разів)"),
        ("err", "sub", "Похибка відносно PyTorch (float64):\nmax |y − y_ref|, відносна похибка"),
        ("mem", "sub", "Пікова пам'ять окремим викликом\n(tracemalloc / гачок CuPy / torch.cuda)"),
        ("st", "proc", "Медіана, мінімум, стандартне відхилення t;\nGFLOPS = 2 · MAC / медіана"),
        ("out", "io", "Результат: статус «ok», час, пам'ять, похибка"),
        ("f", "term", "Кінець"),
        ("!uns", "io", "Результат: статус «unsupported»"),
    ], ['sup -> uns [xlabel="Ні"]', "uns -> f", "{rank=same; sup; uns}"], out)

    # 13. Виконання експерименту з відновленням (benchmark.run_experiment)
    build("13_flow_experiment", [
        ("s", "term", "Початок"),
        ("in", "io", "Вхід: назва експерименту, пристрій (CPU / GPU),\nшлях до бази даних"),
        ("sel", "proc", "Обрати конфігурації експерименту\nі доступні алгоритми пристрою"),
        ("db", "proc", "Відкрити БД; зареєструвати пристрій"),
        ("lc", "loop", "Цикл для кожної конфігурації шару"),
        ("la", "loop", "Цикл для кожного алгоритму"),
        ("ex", "dec:Ні", "Результат уже\nє в БД?"),
        ("lim", "dec:Ні", "MAC перевищує\nліміт алгоритму?"),
        ("ms", "sub", "Виміряти згортку (рис. «Методика вимірювання»)"),
        ("exc", "dec", "Виникла\nпомилка?"),
        ("rerr", "proc", "Статус «error», текст помилки"),
        ("save", "proc", "Записати результат у БД"),
        ("ea", "loop", "Кінець циклу по алгоритмах"),
        ("ec", "loop", "Кінець циклу по конфігураціях"),
        ("stat", "io", "Підсумок: кількість ok / skipped /\nunsupported / error / з кешу"),
        ("f", "term", "Кінець"),
        ("!skip", "proc", "Статус «skipped»"),
    ], [
        'ex -> ea [xlabel="Так (пропустити)"]',
        'lim -> skip [xlabel="Так"]',
        "skip -> save",
        'exc -> save [xlabel="Ні"]',
        "{rank=same; lim; skip}",
    ], out)


if __name__ == "__main__":
    main()
