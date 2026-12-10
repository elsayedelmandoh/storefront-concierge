"""Drive the local Gradio app in headless Chromium and capture screenshots."""
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path("screenshots")
OUT.mkdir(exist_ok=True)

SHOTS = [
    ("بكام أحمر الشفاه المطفي؟", "demo-product.png"),
    ("حالة طلب SMP-10577 إيه؟", "demo-order.png"),
    ("عندكم برنامج نقاط للعملاء الدائمين؟", "demo-abstain.png"),
]

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1180, "height": 1000}, device_scale_factor=2)
    page.goto("http://127.0.0.1:7860", wait_until="networkidle", timeout=60000)
    page.wait_for_timeout(1500)
    for question, filename in SHOTS:
        box = page.locator("textarea").first
        box.click()
        box.fill(question)
        page.get_by_role("button", name="اسأل").click()
        page.wait_for_function(
            "() => { const el = document.querySelector('#answer'); return el && el.innerText.trim().length > 30; }",
            timeout=30000)
        page.wait_for_timeout(600)
        page.screenshot(path=str(OUT / filename), full_page=False)
        print("wrote", OUT / filename)
    browser.close()
