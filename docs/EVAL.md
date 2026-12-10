# Evaluation detail

## Method

- 36 questions in Arabic, written before any threshold was chosen: 24 answerable from the corpus, 12 out of scope.
- Dev split (12 questions, 8 answerable) is the only data used to calibrate the abstain threshold.
- Test split (24 questions, 16 answerable) is reported untouched.
- Metrics:
  - **Recall@5** — share of answerable questions whose gold document appears in the top five.
  - **MRR** — mean of 1/rank of the first gold document.
  - **Answered when answerable** — share of answerable questions that cleared the threshold.
  - **Refused when out of scope** — share of out-of-scope questions that were refused.

## Threshold calibration

Sweeping the threshold from 0.30 to 0.90 on the dev split gives a perfect balanced accuracy across 0.79–0.81. The chosen value is the middle of that plateau, **0.80**, so the threshold does not sit on the edge between two questions.

## Threshold sensitivity (test split, post-hoc)

This table is analysis after the fact, not calibration. It shows the trade-off the 0.80 threshold sits on.

| Threshold | Answered when answerable | Refused when out of scope |
|---|---|---|
| 0.65 | 1.000 | 0.500 |
| 0.70 | 1.000 | 0.625 |
| 0.75 | 0.938 | 0.750 |
| 0.80 | 0.812 | 0.875 |
| 0.85 | 0.500 | 1.000 |

## Per-question results (test split, threshold 0.80)

| # | Question | Expected | Top hit | Rank | Confidence | Behaviour |
|---|----------|----------|---------|------|------------|-----------|
| 13 | سيروم حمض الهيالورونيك متوفر؟ | P21 | P21 | 1 | 1.00 | answered |
| 14 | كريم الأساس بيجي في كام درجة؟ | P03 | FAQ-01 | 2 | 0.90 | answered |
| 15 | الشحن بكام لأسوان؟ | SHIP-01 | SHIP-01 | 1 | 0.77 | refused |
| 16 | الشحن مجاني من كام جنيه؟ | SHIP-02 | SHIP-02 | 1 | 0.97 | answered |
| 17 | إزاي أبدأ عملية استرجاع؟ | RET-02 | FAQ-04 | 2 | 0.85 | answered |
| 18 | المبلغ بيرجع في كام يوم لو دفعت عند الاستلام؟ | RET-03 | RET-03 | 1 | 0.88 | answered |
| 19 | حالة طلب SMP-10809 إيه؟ | SMP-10809 | SMP-10809 | 1 | 0.83 | answered |
| 20 | بتقبلوا دفع بالكارت؟ | PAY-01 | PAY-01 | 1 | 0.87 | answered |
| 21 | لو الشحنة وصلت تالفة أعمل إيه؟ | RET-04 | RET-04 | 1 | 0.88 | answered |
| 22 | بكام كريم الأساس السائل؟ | P03 | P03 | 1 | 0.94 | answered |
| 23 | الشحن بكام للقاهرة؟ | SHIP-01 | SHIP-01 | 1 | 0.92 | answered |
| 24 | الطلب SMP-10604 وصل فين؟ | SMP-10604 | SMP-10604 | 1 | 0.95 | answered |
| 25 | منتجاتكم بتتجرب على الحيوانات؟ | FAQ-02 | FAQ-02 | 1 | 0.92 | answered |
| 26 | مقاس شامبو أرغان كام مل؟ | P32 | P32 | 1 | 0.80 | refused |
| 27 | أقدر أدفع عند الاستلام؟ | PAY-01 | PAY-01 | 1 | 0.83 | answered |
| 28 | إيه شروط الاستبدال؟ | FAQ-04 | FAQ-04 | 1 | 0.75 | refused |
| 29 | إيه تاريخ إنتاج كريم الريتينول؟ | refuse | P24 | — | 0.84 | **answered (wrong)** |
| 30 | بتوظفوا حاليا؟ | refuse | P21 | — | 0.73 | refused |
| 31 | عندكم جفت كارد؟ | refuse | RET-03 | — | 0.40 | refused |
| 32 | بتعملوا خصم للعرايس؟ | refuse | SHIP-02 | — | 0.54 | refused |
| 33 | مين المدير التنفيذي للمتجر؟ | refuse | RET-02 | — | 0.38 | refused |
| 34 | بتقدموا كورسات مكياج؟ | refuse | P05 | — | 0.74 | refused |
| 35 | عندكم عدسات لاصقة؟ | refuse | RET-04 | — | 0.40 | refused |
| 36 | رقم التسجيل الضريبي بتاعكم كام؟ | refuse | SHIP-04 | — | 0.58 | refused |

Machine-readable results, including the dev split, are in `eval/results.json`.

---

## Browser build (Pyodide, no torch)

Same 36 questions, same dev/test split, same metrics. The dense half is `src/local_embedder.py`
(numpy character n-grams) instead of `multilingual-e5-small`, and unknown query words weigh 1.0x
instead of 0.4x because the weaker dense signal needs the lexical side to count an unmatched word fully.

Calibrated on dev only; the test split was untouched until it was reported. Threshold shipped: 0.32.

| Split | Questions | Recall@5 | MRR | Answered when answerable | Refused when out of scope |
|---|---|---|---|---|---|
| dev (calibration) | 12 (8 + 4) | 1.000 | 1.000 | 0.875 | 1.000 |
| test (untouched) | 24 (16 + 8) | 1.000 | 0.856 | 0.875 | 1.000 |
| all | 36 (24 + 12) | 1.000 | 0.904 | 0.875 | 1.000 |

## Browser-build threshold sensitivity (test split)

| Threshold | Answered when answerable | Refused when out of scope |
|---|---|---|
| 0.23 | 0.938 | 0.750 |
| 0.26 | 0.938 | 0.875 |
| 0.29 | 0.938 | 0.875 |
| **0.32** | **0.875** | **1.000** |
| 0.35 | 0.688 | 1.000 |
| 0.38 | 0.625 | 1.000 |

## Per-question results, browser build (test split, threshold 0.32)

| # | Question | Expected | Top hit | Rank | Confidence | Behaviour |
|---|----------|----------|---------|------|------------|-----------|
| 13 | سيروم حمض الهيالورونيك متوفر؟ | P21 | P21 | 1 | 0.91 | answered |
| 14 | كريم الأساس بيجي في كام درجة؟ | P03 | FAQ-01 | 2 | 0.41 | answered |
| 15 | الشحن بكام لأسوان؟ | SHIP-01 | PAY-01 | 5 | 0.17 | refused |
| 16 | الشحن مجاني من كام جنيه؟ | SHIP-02 | SHIP-02 | 1 | 0.56 | answered |
| 17 | إزاي أبدأ عملية استرجاع؟ | RET-02 | FAQ-04 | 2 | 0.38 | answered |
| 18 | المبلغ بيرجع في كام يوم لو دفعت عند الاستلام؟ | RET-03 | RET-03 | 1 | 0.41 | answered |
| 19 | حالة طلب SMP-10809 إيه؟ | SMP-10809 | SMP-10809 | 1 | 0.33 | answered |
| 20 | بتقبلوا دفع بالكارت؟ | PAY-01 | PAY-01 | 1 | 0.30 | refused |
| 21 | لو الشحنة وصلت تالفة أعمل إيه؟ | RET-04 | RET-04 | 1 | 0.52 | answered |
| 22 | بكام كريم الأساس السائل؟ | P03 | P03 | 1 | 0.48 | answered |
| 23 | الشحن بكام للقاهرة؟ | SHIP-01 | SHIP-01 | 1 | 0.33 | answered |
| 24 | الطلب SMP-10604 وصل فين؟ | SMP-10604 | SMP-10604 | 1 | 0.40 | answered |
| 25 | منتجاتكم بتتجرب على الحيوانات؟ | FAQ-02 | FAQ-02 | 1 | 0.48 | answered |
| 26 | مقاس شامبو أرغان كام مل؟ | P32 | P32 | 1 | 0.49 | answered |
| 27 | أقدر أدفع عند الاستلام؟ | PAY-01 | PAY-02 | 2 | 0.34 | answered |
| 28 | إيه شروط الاستبدال؟ | FAQ-04 | FAQ-04 | 1 | 0.40 | answered |
| 29 | إيه تاريخ إنتاج كريم الريتينول؟ | refuse | P24 | - | 0.29 | refused |
| 30 | بتوظفوا حاليا؟ | refuse | P07 | - | 0.25 | refused |
| 31 | عندكم جفت كارد؟ | refuse | FAQ-02 | - | 0.00 | refused |
| 32 | بتعملوا خصم للعرايس؟ | refuse | SHIP-02 | - | 0.10 | refused |
| 33 | مين المدير التنفيذي للمتجر؟ | refuse | FAQ-02 | - | 0.00 | refused |
| 34 | بتقدموا كورسات مكياج؟ | refuse | P01 | - | 0.17 | refused |
| 35 | عندكم عدسات لاصقة؟ | refuse | P01 | - | 0.00 | refused |
| 36 | رقم التسجيل الضريبي بتاعكم كام؟ | refuse | RET-02 | - | 0.06 | refused |

Dev-split misses at 0.32: Q06 `عندي كام يوم عشان أرجّع المنتج؟` refused at 0.25 with the returns
policy at rank 1. No out-of-scope question in either split was answered by this build.
