"""Load the static build in headless Chromium and ask it real questions."""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path("screenshots")
OUT.mkdir(exist_ok=True)
URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8001/web/index.html"
SHOTS = [("بكام أحمر الشفاه المطفي؟", "web-product.png"),
         ("حالة طلب SMP-10577 إيه؟", "web-order.png"),
         ("بتوظفوا حاليا؟", "web-abstain.png")]

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1120, "height": 900}, device_scale_factor=2)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)[:200]))
    page.goto(URL, wait_until="load", timeout=60000)
    page.wait_for_function(
        "() => { const s = document.getElementById('status'); return s && s.hidden; }",
        timeout=180000)
    print("app ready")
    for question, filename in SHOTS:
        page.fill("#q", question)
        page.click("#ask")
        page.wait_for_function(
            "() => { const a = document.getElementById('answer'); return a && !a.hidden && a.innerText.trim().length > 5; }",
            timeout=30000)
        page.wait_for_timeout(400)
        print(f"--- {question}")
        print(page.inner_text("#answer")[:300])
        print("sources:", page.inner_text("#sources")[:160].replace("\n", " | "))
        page.screenshot(path=str(OUT / filename), full_page=True)
        print("wrote", OUT / filename)
    print("page errors:", errors)
    browser.close()
