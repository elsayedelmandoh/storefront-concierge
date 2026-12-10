import functools
import http.server
import json
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright

handler = functools.partial(http.server.SimpleHTTPRequestHandler,
                            directory="/downloads/storefront-concierge")
srv = http.server.ThreadingHTTPServer(("127.0.0.1", 8110), handler)
threading.Thread(target=srv.serve_forever, daemon=True).start()

with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome", args=["--no-sandbox"])
    page = b.new_page()
    page.goto("http://127.0.0.1:8110/_evalprobe.html")
    page.wait_for_function(
        "() => { const t = document.getElementById('out').textContent; return t.startsWith('DONE') || t.startsWith('FAIL'); }",
        timeout=100000)
    text = page.inner_text("#out")
    if not (text.startswith("DONE") or text.startswith("FAIL")):
        print("probe stalled at:", text[:200])
    b.close()
srv.shutdown()

if text.startswith("FAIL"):
    print(text[:400])
    raise SystemExit(1)

payload = json.loads(text[5:])
rows = {r["id"]: r for r in payload["rows"]}
committed = json.loads(Path("eval/results_browser.json").read_text())
ref = {}
for split in ("dev", "test"):
    for q in committed[split]["per_question"]:
        ref[q["id"]] = q

diff = []
for qid, r in rows.items():
    c = ref[qid]
    if r["abstained"] != c["abstained"] or r["top"] != (c["top5"][0] if c["top5"] else None):
        diff.append((qid, r["abstained"], c["abstained"], r["top"], c["top5"][:1]))

print("pyodide numpy:", payload["numpy"], "| questions:", len(rows))
print("mismatches vs committed browser eval:", len(diff))
for d in diff:
    print("  ", d)
