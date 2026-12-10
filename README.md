# Storefront Concierge

An Arabic product-enquiry assistant for an online beauty store. It answers from the store's own catalog and policies, shows the source it used under every reply, and refuses questions the catalog cannot answer instead of guessing.

> **The catalog in this repository is a synthetic sample, written to demonstrate the system.** There is no real brand, no real product, no real customer and no client data in it. The products, prices, shipping zones, return rules and order numbers are invented for the demo. Nothing here describes any real shop's terms.

This is a working reference build for the Storefront Concierge gig: the same retrieval, citation and abstain behaviour a store would get, running on CPU only.

![The demo answering a price question in Arabic](screenshots/demo-product.png)

## What it does

- Answers in Arabic, from an Arabic corpus, with a numbered citation back to the document it used.
- Covers four kinds of question from one index: products (price, shades, sizes, stock), shipping and payment policies, returns and refunds, and sample order status by order number.
- Refuses when the best document is below a calibrated confidence threshold, and points the customer to support instead.
- Runs on CPU with a 118M-parameter embedding model: no GPU, no external API, no per-query cost.

## How it works

Two retrievers over the same 60 documents, fused:

| Stage | What it does |
|---|---|
| Lexical | BM25 over Arabic-normalised tokens. Normalisation strips diacritics and tatweel, folds alef/ya/ta-marbuta variants, peels conjunction and preposition prefixes (`بالشحن` → `الشحن`), and indexes both article forms so `قاهره` and `القاهره` meet. |
| Dense | `intfloat/multilingual-e5-small`, 118M parameters, cosine similarity. |
| Fusion | Reciprocal Rank Fusion (k=60) proposes a candidate pool; a confidence score then orders it. |
| Confidence | `0.5 × idf-weighted query coverage + 0.5 × rescaled cosine`. Order numbers are weighted ×3 because they identify one document. Words the corpus has never seen are weighted at 0.4× the mean idf of the query's known terms, so one unknown intent word does not sink a well-covered question, while a query of only unknown words still scores zero coverage. |
| Abstain | Answer only if confidence ≥ 0.80, otherwise return the support line. |

Answers are **extractive**: the reply is built from the retrieved document's own fields (name, price, stock, description; or the policy paragraph; or the order record) plus a citation. Nothing is generated, so the assistant cannot invent a price, a fee or a return window. The trade-off is that it cannot join two documents into one sentence, and that is a deliberate limit for a support bot where a wrong number costs more than a missing one.

## Evaluation

36 Arabic questions, written before the threshold was chosen: 24 answerable from the corpus and 12 deliberately out of scope (a branch address, a loyalty program, halal certification, hiring, gift cards, a production date, a shelf life after opening, and similar).

The set is split in two. The **dev** split (12 questions) is the only thing the abstain threshold was calibrated on. The **test** split (24 questions) was never used to set anything; its numbers are reported as they came out.

| Split | Questions | Recall@5 | MRR | Answered when answerable | Refused when out of scope |
|---|---|---|---|---|---|
| dev (calibration) | 12 (8 + 4) | 1.000 | 1.000 | 1.000 | 1.000 |
| **test (untouched)** | **24 (16 + 8)** | **1.000** | **0.938** | **0.812** | **0.875** |
| all | 36 (24 + 12) | 1.000 | 0.958 | 0.875 | 0.917 |

Read that honestly:

- **Retrieval is not the weak part.** The right document is in the top five for every answerable question, and first for 30 of 36.
- **The gate is the weak part.** On the untouched test split, 3 of 16 answerable questions were refused and 1 of 8 out-of-scope questions was answered. The answerable refusals are questions whose wording misses the document's wording (`الشحن بكام لأسوان؟` scores 0.77 against the shipping-fees policy that holds the answer). The one wrong answer is the hardest kind: *"how long is the retinol cream good for after opening?"* matches the retinol product page closely on both signals, and the corpus simply never states a shelf life, so nothing in the retrieval score can tell "same product" from "has the fact".
- The threshold was picked at the middle of the best plateau on dev (0.79–0.81) rather than at its edge. `docs/EVAL.md` has the full per-question table and the threshold-sensitivity curve.

Reproduce it:

```bash
python -m eval.report      # calibrates on dev, prints dev / test / all
python -m eval.run_eval --split test --show-errors
```

## Run it locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python app.py            # http://127.0.0.1:7860
```

First start downloads the embedding model (about 470 MB) and takes roughly 15 seconds on a laptop CPU. After that, a query takes well under a second.

## Deploy

### Docker or any container host

```bash
docker build -t storefront-concierge .
docker run -p 7860:7860 storefront-concierge
```

The image installs the runtime requirements, downloads the embedding model on first start and serves the app on port 7860. `GRADIO_SERVER_NAME` and `GRADIO_SERVER_PORT` control where it binds.

### Hugging Face Space

`deploy/space-README.md` is the Space card for this app (title, SDK, entry point). To publish:

```python
from huggingface_hub import HfApi
api = HfApi()                                   # needs a token with write access
api.create_repo("<user>/storefront-concierge", repo_type="space", space_sdk="gradio", exist_ok=True)
api.upload_folder(folder_path=".", repo_id="<user>/storefront-concierge",
                  repo_type="space", ignore_patterns=[".git", "__pycache__", "tests"])
```

Then replace the uploaded `README.md` with `deploy/space-README.md`, which carries the Space front matter.

**This build is not hosted there.** As of December 2026, Gradio and Docker Spaces on Hugging Face's free `cpu-basic` tier require a PRO plan: the API refuses the create call with `402 Payment Required`. The app runs on CPU and needs no GPU, so any free Python host works, and the Space is one command away on a paid plan. Everything in this repository was verified by running it locally.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q          # 33 tests
```

They cover Arabic normalisation and tokenisation, document loading, retrieval ranking for products, policies and order numbers, the abstain gate in both directions, citation formatting, and the UI entry point with empty, punctuation-only, English, overlong and out-of-scope input. The UI tests exist because a stranger will type something nobody planned for, and the app has to answer it cleanly instead of raising.

## Layout

```
app.py                 Gradio UI (Arabic, right to left)
src/text.py            Arabic normalisation and tokenisation
src/corpus.py          sample data -> documents
src/retrieval.py       BM25 + dense, RRF, confidence, abstain
src/answer.py          grounded answer with citation, or refusal
data/catalog.json      40 products
data/policies.json     14 policy documents (shipping, returns, payment, FAQ)
data/orders.json       6 sample orders with fake order numbers
eval/questions.jsonl   36 labelled questions, dev and test split
eval/run_eval.py       metrics
eval/calibrate.py      threshold calibration on dev
eval/report.py         one run: calibrate, then report every split
tests/                 33 pytest tests
Dockerfile             container build for any host
deploy/space-README.md Hugging Face Space card
screenshots/           the demo answering, including a refusal
```

## Limitations

- Single-passage answers: one source per reply, no multi-document joins.
- The confidence gate cannot detect a document that is on-topic but silent on the asked fact (see the shelf-life case above). A cross-encoder reranker or an entailment check is the next step.
- The sample corpus is small (60 documents), which makes retrieval easy and the gate the real constraint. A production store with thousands of SKUs would need chunking and a reranker.
- Prices, stock and policies are static JSON, not a live feed.

## Author

Elsayed Elmandoh — [elsayedelmandoh.github.io](https://elsayedelmandoh.github.io/) · elsayedelmandoh7@gmail.com
