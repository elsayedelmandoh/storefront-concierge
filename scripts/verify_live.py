"""Verify the deployed browser build in a real Chrome: boot, answer, refuse."""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else "https://elsayedelmandoh-storefront-concierge.static.hf.space/"
OUT = Path("screenshots")
OUT.mkdir(exist_ok=True)

with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome", args=["--no-sandbox"])
    print("chrome version:", browser.version, flush=True)
    page = browser.new_page(viewport={"width": 1120, "height": 900}, device_scale_factor=2)
    logs, errors = [], []
    page.on("console", lambda m: logs.append((m.type + ": " + m.text)[:300]))
    page.on("pageerror", lambda e: errors.append(str(e)[:300]))
    page.goto(URL, wait_until="load", timeout=45000)
    try:
        page.wait_for_function(
            "() => { const s = document.getElementById('status'); return s && s.hidden; }",
            timeout=70000)
        print("BOOTED OK", flush=True)
    except Exception as exc:
        print("BOOT FAILED:", str(exc)[:200], flush=True)
        print("status text:", page.eval_on_selector("#status", "el => el.textContent")[:200], flush=True)
        print("console:", logs[-6:], flush=True)
        print("page errors:", errors, flush=True)
        page.screenshot(path=str(OUT / "live-boot-fail.png"))
        browser.close()
        sys.exit(1)
    for question, filename in [("بكام أحمر الشفاه المطفي؟", "live-product.png"),
                               ("بتوظفوا حاليا؟", "live-abstain.png")]:
        page.fill("#q", question)
        page.click("#ask")
        page.wait_for_function(
            "() => { const a = document.getElementById('answer'); return a && !a.hidden && a.innerText.trim().length > 5; }",
            timeout=20000)
        page.wait_for_timeout(200)
        print("---", question, flush=True)
        print(page.inner_text("#answer")[:240], flush=True)
        page.screenshot(path=str(OUT / filename), full_page=True)
    print("page errors:", errors, flush=True)
    browser.close()
