"""Скріншоти веб-інтерфейсу для пояснювальної записки (Playwright, Chromium).

Інтерфейс має бути запущений (streamlit run app/app.py). Запуск з кореня проєкту:
    pip install playwright && python -m playwright install chromium
    python scripts/take_screenshots.py [--url http://localhost:8501] [--out ../screenshot]

Кожен скріншот — окремий PNG з подвоєною щільністю пікселів (як на Retina-екрані).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
VIEWPORT = {"width": 1440, "height": 900}


def wait_ready(page: Page, extra_ms: int = 1500) -> None:
    """Чекає, поки Streamlit завершить виконання сторінки (зникне кнопка «Stop»)."""
    page.wait_for_selector('[data-testid="stSidebar"]', timeout=120_000)
    page.wait_for_selector('[data-testid="stMain"] h1', timeout=180_000)
    page.wait_for_function(
        """() => ![...document.querySelectorAll('button, [role=button]')]
                 .some(b => b.innerText.trim() === 'Stop' && b.offsetParent !== null)""",
        timeout=300_000,
    )
    page.wait_for_timeout(extra_ms)


def scroll_to(page: Page, text: str, offset: int = 24) -> None:
    """Прокручує область вмісту так, щоб елемент з текстом опинився вгорі."""
    # шукаємо лише в основній області: такий самий текст може бути в бічній панелі (фільтри)
    page.locator('[data-testid="stMain"]').get_by_text(text, exact=False).first.evaluate(
        "(el, off) => { el.scrollIntoView({block: 'start'}); "
        "const m = document.querySelector('[data-testid=\"stMain\"]') || document.scrollingElement; "
        "m.scrollBy(0, -off); }", offset)
    page.wait_for_timeout(800)


def scroll_top(page: Page) -> None:
    page.evaluate("() => { const m = document.querySelector('[data-testid=\"stMain\"]'); "
                  "if (m) m.scrollTo(0, 0); window.scrollTo(0, 0); }")
    page.wait_for_timeout(500)


def go(page: Page, url: str, nav_text: str | None = None) -> None:
    if nav_text is None:
        page.goto(url)
    else:
        page.get_by_role("link", name=nav_text).first.click()
    wait_ready(page)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8501")
    p.add_argument("--out", default=str(ROOT.parent / "screenshot"))
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    def shot(page: Page, name: str) -> None:
        page.mouse.move(VIEWPORT["width"] - 5, VIEWPORT["height"] - 5)  # курсор убік: без підказок і кнопок наведення
        page.wait_for_timeout(400)
        page.screenshot(path=str(out / f"{name}.png"))
        print("✓", name)

    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.environ.get("CHROME_PATH") or None)
        page = browser.new_page(viewport=VIEWPORT, device_scale_factor=2, locale="uk-UA")

        # --- Головна
        go(page, args.url)
        shot(page, "01 Головна сторінка")
        scroll_to(page, "Реалізовані алгоритми")
        shot(page, "02 Головна сторінка - алгоритми і характеристики компʼютера")

        # --- Демо
        go(page, args.url, "Демо: розпізнавання цифр")
        page.wait_for_selector('[data-testid="stMetric"]', timeout=120_000)
        wait_ready(page, 2500)
        shot(page, "03 Демо - вхідне зображення і результат розпізнавання")
        scroll_to(page, "Час шарів", offset=90)
        shot(page, "04 Демо - карти ознак згорткових шарів")

        # Інше зображення й інший алгоритм
        scroll_top(page)
        page.get_by_role("button", name="Випадкове зображення").click()
        wait_ready(page)
        combo = page.get_by_role("combobox", name="Алгоритм згортки")
        combo.click()
        combo.press("ArrowDown")  # відкриває список варіантів
        page.locator('[role="option"]', has_text="Winograd").first.click()
        wait_ready(page, 2500)
        scroll_to(page, "Розпізнана цифра")
        shot(page, "05 Демо - випадкове зображення і алгоритм Винограда")

        # --- Порівняння
        go(page, args.url, "Порівняння алгоритмів")
        shot(page, "06 Порівняння алгоритмів - параметри шару")
        page.get_by_role("button", name="Запустити").click()
        page.wait_for_selector('[data-testid="stMetric"]', timeout=300_000)
        wait_ready(page, 2500)
        scroll_to(page, "Найшвидший загалом", offset=110)
        shot(page, "07 Порівняння алгоритмів - результати")

        # --- Результати
        go(page, args.url, "Результати експериментів")
        page.wait_for_selector('[data-testid="stVegaLiteChart"], .vega-embed', timeout=120_000)
        wait_ready(page, 3000)
        shot(page, "08 Результати - експеримент 1 CPU")
        scroll_to(page, "GPU: Tesla")
        shot(page, "09 Результати - експеримент 1 GPU")

        tabs = [
            ("2. Пам'ять", "10 Результати - експеримент 2 памʼять"),
            ("3. CPU проти GPU", "11 Результати - експеримент 3 CPU проти GPU"),
            ("4. Інференс CNN", "13 Результати - експеримент 4 інференс CNN"),
            ("Усі дані", "14 Результати - усі дані"),
        ]
        for tab, name in tabs:
            scroll_top(page)
            page.get_by_role("tab", name=tab).click()
            page.wait_for_timeout(3000)
            shot(page, name)
            if tab == "3. CPU проти GPU":
                scroll_to(page, "Сумарний час на всіх шарах", offset=90)
                shot(page, "12 Результати - експеримент 3 сумарний час і копіювання даних")

        browser.close()


if __name__ == "__main__":
    main()
