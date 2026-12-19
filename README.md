# Storefront Concierge

An Arabic product-enquiry assistant for an online beauty store. It answers from the store's own catalog and policies, shows the source it used under every reply, and refuses questions the catalog cannot answer instead of guessing.

> **حط كتالوج متجرك إنت وسياساته مكانه.**
>
> To run this on your shop, replace `data/catalog.json`, `data/policies.json` and `data/orders.json` with your own; nothing else needs to change.

Two builds ship here, both measured on the same 36 questions:

- **Reference build** (`app.py`): PyTorch, `intfloat/multilingual-e5-small`, served by Gradio. The strongest numbers, needs a Python process and a 470 MB model download.
- **Browser build** (`index.html` + `web/`): the same retrieval, citation and abstain logic running in the page through Pyodide. No server, no model download, no API key. The page downloads about 11 MB of WebAssembly and numpy once, then answers locally.

  **Live:** https://elsayedelmandoh-storefront-concierge.static.hf.space/

Hugging Face: [storefront-concierge](https://huggingface.co/spaces/elsayedelmandoh/storefront-concierge) - the Space behind the demo.

## Demo

Also on YouTube: [Storefront Concierge — Arabic storefront assistant demo](https://youtu.be/wEoAWem2O2s).

## What it looks like

### Reference build (Gradio)

Asking a price question. The reply is built from the product document and carries its citation:

![الشاشة كما تظهر على الموقع: سؤال السعر مع جدول المصادر ودرجات الثقة](docs/images/site-card-figure.png)

![الرد على سؤال عن سعر أحمر الشفاه المطفي مع المصدر](docs/images/gradio-product.png)

Order status by order number, answered from the order record:

![الرد على سؤال عن حالة طلب برقم الطلب](docs/images/gradio-order.png)

A question the catalog cannot answer. It refuses and gives the support address instead of inventing a loyalty program:

![رفض سؤال عن برنامج نقاط العملاء مع رقم التواصل](docs/images/gradio-abstain.png)

### Browser build (Pyodide, no server)

The same three questions, asked in the static page. The sources panel lists the candidate documents and their confidence, including the ones that fell below the threshold:

![نسخة المتصفح ترد على سؤال السعر مع جدول المصادر ودرجات الثقة](docs/images/web-product.png)

![نسخة المتصفح ترد على حالة الطلب من سجل الطلب](docs/images/web-order.png)

![نسخة المتصفح ترفض سؤال التوظيف وتوضح أن كل المستندات تحت حد الثقة](docs/images/web-abstain.png)

## What it does

- Answers in Arabic, from an Arabic corpus, with a numbered citation back to the document it used.
- Covers four kinds of question from one index: products (price, shades, sizes, stock), shipping and payment policies, returns and refunds, and order status by order number.
- Refuses when the best document is below a calibrated confidence threshold, and points the customer to support instead.
- Answers are extractive. The reply is assembled from the retrieved document's own fields, so the assistant cannot invent a price, a fee or a return window.

## How it works

Both builds run the same five stages over the same 60 documents. Only the dense half differs, because the browser has no PyTorch.

| Stage | Reference build | Browser build |
|---|---|---|
| Lexical | BM25 over Arabic-normalised tokens | Same code, `src/bm25_lite.py` (dependency-free BM25, tested for equivalence against `rank_bm25`) |
| Dense | `intfloat/multilingual-e5-small`, 118M parameters, cosine | `src/local_embedder.py`: numpy-only character n-gram embeddings with crc32 bucketing |
| Fusion | Reciprocal Rank Fusion (k=60) proposes a pool; a confidence score orders it | Same |
| Confidence | `0.5 × idf-weighted query coverage + 0.5 × rescaled cosine`. Order numbers weighted ×3. Unknown query words weighted at 0.4× the mean idf of the known terms | Same formula, but unknown words weigh 1.0×: with a weaker dense half, an unmatched word has to count fully against confidence or out-of-scope questions slip through |
| Abstain | Answer if confidence ≥ 0.80 | Answer if confidence ≥ 0.32 (different scale, different embedder) |

Arabic normalisation strips diacritics and tatweel, folds alef/ya/ta-marbuta variants, peels conjunction and preposition prefixes (`بالشحن` → `الشحن`), and indexes both article forms so `قاهره` and `القاهره` meet.

## Evaluation

36 Arabic questions, written before either threshold was chosen: 24 answerable from the corpus and 12 deliberately out of scope (a branch address, a loyalty program, halal certification, hiring, gift cards, a production date, a shelf life after opening, and similar).

The set is split in two. The **dev** split (12 questions) is the only thing either threshold was calibrated on. The **test** split (24 questions) was never used to set anything; its numbers are reported as they came out.

| Build | Split | Questions | Recall@5 | MRR | Answered when answerable | Refused when out of scope |
|---|---|---|---|---|---|---|
| Reference (torch) | dev, calibration | 12 (8 + 4) | 1.000 | 1.000 | 1.000 | 1.000 |
| Reference (torch) | **test, untouched** | **24 (16 + 8)** | **1.000** | **0.938** | **0.812** | **0.875** |
| Reference (torch) | all | 36 (24 + 12) | 1.000 | 0.958 | 0.875 | 0.917 |
| Browser (Pyodide) | dev, calibration | 12 (8 + 4) | 1.000 | 1.000 | 0.875 | 1.000 |
| Browser (Pyodide) | **test, untouched** | **24 (16 + 8)** | **1.000** | **0.856** | **0.875** | **1.000** |
| Browser (Pyodide) | all | 36 (24 + 12) | 1.000 | 0.904 | 0.875 | 1.000 |

Read that honestly:

- **Retrieval is not the weak part in either build.** The right document is in the top five for every answerable question in both.
- **The browser build ranks a little worse and gates a little better.** Its MRR on the untouched split is 0.856 against 0.938: character n-grams separate look-alike products less sharply than a trained multilingual model. In exchange it refuses every out-of-scope question in the set, including the one the reference build gets wrong (below).
- **The gate is still the weak part of both.** On the untouched split the reference build refuses 3 of 16 answerable questions and answers 1 of 8 out-of-scope ones. The browser build refuses 2 of 16 answerable questions and none of the out-of-scope ones.

### The misses, by name

Reference build, test split:

- **Q15 `الشحن بكام لأسوان؟` refused at 0.77** against the shipping-fees policy that holds the answer. The question names a governorate the policy lists in a table, and the wording does not overlap enough.
- **Q26 `مقاس شامبو أرغان كام مل؟` refused at 0.80**, sitting exactly on the threshold.
- **Q28 `إيه شروط الاستبدال؟` refused at 0.75** although the exchange-conditions FAQ is the top hit at rank 1. This is the cleanest example of the gate failing while retrieval succeeds.
- **Q29 `إيه تاريخ إنتاج كريم الريتينول؟` answered wrongly at 0.84.** The retinol product page matches on both signals, and the corpus never states a production date, so nothing in the retrieval score can tell "same product" from "has the fact". This is the failure mode that matters most for a support bot, and it is the reason the browser build's unknown-word weight was raised: the same question now scores 0.25 and is refused.

Browser build, test split: **Q15** at 0.17 and **Q20 `بتقبلوا دفع بالكارت؟` at 0.30** are refused although the right document is rank 1; dev **Q06 `عندي كام يوم عشان أرجّع المنتج؟` at 0.25** the same. Every out-of-scope question is refused.

### Threshold sensitivity

Chosen point and both sides of it. Reference build, test split (threshold shipped: **0.80**):

| Threshold | Answered when answerable | Refused when out of scope |
|---|---|---|
| 0.65 | 1.000 | 0.500 |
| 0.70 | 1.000 | 0.625 |
| 0.75 | 0.938 | 0.750 |
| **0.80** | **0.812** | **0.875** |
| 0.85 | 0.500 | 1.000 |

Browser build, test split (threshold shipped: **0.32**):

| Threshold | Answered when answerable | Refused when out of scope |
|---|---|---|
| 0.23 | 0.938 | 0.750 |
| 0.26 | 0.938 | 0.875 |
| 0.29 | 0.938 | 0.875 |
| **0.32** | **0.875** | **1.000** |
| 0.35 | 0.688 | 1.000 |
| 0.38 | 0.625 | 1.000 |

The browser curve has a cliff between 0.32 and 0.35: the answerable questions it refuses at 0.32 are at 0.30 and 0.17, and the next band up starts cutting real answers fast. 0.32 is the last point before the cliff, and it is the only point that refuses all 8 out-of-scope questions without dropping answerable recall below the reference build's 0.812.

`docs/EVAL.md` has the full per-question tables for both builds, and `eval/results.json` / `eval/results_browser.json` are the raw runs.

Reproduce either:

```bash
python -m eval.report              # reference build: calibrate on dev, print dev / test / all
python -m eval.run_eval --split test --show-errors
python -m eval.calibrate_browser   # browser stack: sweep and report every split
python scripts/eval_in_browser.py  # run all 36 questions inside Pyodide in a real Chrome
                                   # and diff every decision against eval/results_browser.json
```

## Run it locally

### Reference build

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python app.py            # http://127.0.0.1:7860
```

First start downloads the embedding model (about 470 MB) and takes roughly 15 seconds on a laptop CPU. After that, a query takes well under a second.

### Browser build

It is a static page. Any static file server over the repository root works:

```bash
python -m http.server 8000    # http://127.0.0.1:8000/
```

The page loads Pyodide and numpy from a CDN (about 11 MB, cached after the first visit), writes the Python sources into its own virtual filesystem, and answers in the page. No install, no server-side Python, no API key, no cost per query.

Pyodide is pinned in `web/app.js`. It has to be **0.28.3 or newer**: 0.27.7 fails to boot on Chrome 157 and the page shows the "cannot run in this browser" message instead of the assistant.

## Deploy

### Docker or any container host

```bash
docker build -t storefront-concierge .
docker run -p 7860:7860 storefront-concierge
```

The image installs the runtime requirements, downloads the embedding model on first start and serves the app on port 7860. `GRADIO_SERVER_NAME` and `GRADIO_SERVER_PORT` control where it binds.

### Hugging Face Space

`deploy/space-README.md` is the Space card for the reference build (title, SDK, entry point). To publish:

```python
from huggingface_hub import HfApi
api = HfApi()                                   # needs a token with write access
api.create_repo("<user>/storefront-concierge", repo_type="space", space_sdk="gradio", exist_ok=True)
api.upload_folder(folder_path=".", repo_id="<user>/storefront-concierge",
                  repo_type="space", ignore_patterns=[".git", "__pycache__", "tests"])
```

Then replace the uploaded `README.md` with `deploy/space-README.md`, which carries the Space front matter.

The reference build is **not** hosted there. As of December 2026, Gradio and Docker Spaces on Hugging Face's free `cpu-basic` tier require a PRO plan: the API refuses the create call with `402 Payment Required`. The browser build has no such requirement, because a static Space runs no Python on the server.

### Hugging Face static Space (the browser build, live)

https://elsayedelmandoh-storefront-concierge.static.hf.space/ — a static Space holding `index.html`, `web/`, `src/` and `data/`. Free, no card, no plan. Create one the same way with `space_sdk="static"` and upload those four paths.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q          # 35 tests
```

They cover Arabic normalisation and tokenisation, document loading, retrieval ranking for products, policies and order numbers, the abstain gate in both directions, citation formatting, the UI entry point with empty, punctuation-only, English, overlong and out-of-scope input, and equivalence between `src/bm25_lite.py` and `rank_bm25`. The UI tests exist because a stranger will type something nobody planned for, and the app has to answer it cleanly instead of raising.

## Layout

```
app.py                 Gradio UI (Arabic, right to left)
index.html             browser build entry point (static page)
web/app.js             Pyodide bootstrap, page logic, sources panel
web/bridge.py          Python entry the page calls: question in, answer + sources out
src/text.py            Arabic normalisation and tokenisation
src/corpus.py          data files -> documents
src/retrieval.py       BM25 + dense, RRF, confidence, abstain
src/bm25_lite.py       dependency-free BM25 for the browser build
src/local_embedder.py  numpy-only character n-gram embedder
src/answer.py          grounded answer with citation, or refusal
src/guard.py           input guard (empty, too long, not Arabic)
data/catalog.json      40 products
data/policies.json     14 policy documents (shipping, returns, payment, FAQ)
data/orders.json       6 orders with their order numbers
eval/questions.jsonl   36 labelled questions, dev and test split
eval/run_eval.py       metrics
eval/calibrate.py      reference-build threshold calibration on dev
eval/calibrate_browser.py  browser-build threshold sweep
eval/report.py         one run: calibrate, then report every split
eval/results.json      reference build, every split, per question
eval/results_browser.json  browser build, every split, per question
docs/EVAL.md           per-question tables and the sensitivity curves
docs/images/           the screenshots used in this README
tests/                 35 pytest tests
Dockerfile             container build for any host
deploy/space-README.md Hugging Face Space card for the reference build
```

## Limitations

- **Single-passage answers.** One source per reply, no multi-document joins.
- **The gate cannot detect a document that is on-topic but silent on the asked fact.** The retinol production-date question proves it: the reference build answers it from the product page. A cross-encoder reranker or an entailment check is the next step, and the browser build's stricter unknown-word weighting is a cheap partial substitute, not a fix.
- **The browser build is weaker at ranking.** MRR 0.856 against 0.938 on the test split. It is the right trade for a zero-install demo; it is not the right build to put in front of paying customers.
- **The corpus is small** (60 documents), which makes retrieval easy and the gate the real constraint. A production store with thousands of SKUs would need chunking and a reranker.
- **Prices, stock and policies are static JSON**, not a live feed. Order status comes from `data/orders.json`, not from a store backend.
- **Arabic only.** The corpus, the answers and the refusal line are Arabic. The code, filenames and this README are English.
- **The numbers predate one policy edit.** The evaluation was run before a later change to the shipping-policy wording (SHIP-04, order tracking) and to the corpus note, so the figures are the measured state at that time, not a fresh reproduction against the data as it stands now.

## Author

Elsayed Elmandoh — [elsayedelmandoh.github.io](https://elsayedelmandoh.github.io/) · elsayedelmandoh7@gmail.com
