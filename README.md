# 311 Smart Intake

**Describe a New York City problem in your own words and get the right 311 category, the
agency that handles it, how long it usually takes to fix, and a report draft you can copy.**
An applied-AI project: a local search narrows 584 official 311 categories down to 15, one
LLM call picks the best one (or asks one short question), and a LightGBM model trained on
7.4 million past 311 requests estimates the wait.

**[Live app](https://appapppy-dsvbhvtyuvabaeejilfmql.streamlit.app/)** · [Results](#results) · [How it works](#how-it-works) · [Honest limitations](#honest-limitations) · [Run it yourself](#run-it-yourself)

![A no-heat complaint matched to Heat/Hot Water / Entire Building, with the agency, a 1–2 day fix estimate, the area comparison and a draft report](docs/img/result-no-heat.jpg)

---

## Why

NYC 311 has hundreds of complaint categories, and residents have to find the right one in
a menu written in city language ("Street Condition / Defective Hardware", "PAINT/PLASTER /
WALL"). A wrong pick sends the request to the wrong queue. This app starts from what the
resident actually says, misspellings included. Other languages work too (checked by hand
with Spanish; the test set is English only).

It is a demo: it does **not** file anything with 311.

## What it does

1. **You type** a description, a ZIP code, and optionally an address and a photo.
2. **Emergencies are stopped first.** Fire, gas leaks, injuries and similar get a "call 911"
   message and no AI call.
3. **The category.** You get the 311 complaint type and descriptor, the agency, and two runner-ups.
   If two categories are equally likely, the app asks **one** multiple-choice question
   ("Is the water coming from a fire hydrant or from the street surface?").
4. **The wait.** "Likely resolved in 1–4 hours (typical for this problem: under an hour)",
   plus how your area compares with the city for the same problems, from the
   [311 service equity project](https://github.com/Sarlike/nyc-311-service-equity).
5. **A report draft** in English, using only the facts you gave. Anything you didn't say is
   written as "not provided".
6. **Photos** go through the [road damage detector](https://github.com/Sarlike/road-damage-detector)
   (YOLO11, ONNX). A detected pothole or crack moves that category to the top of the list.
   Photos never go to the AI and are never stored.

If the AI service is down or out of quota, the app still shows the top 3 categories and a
template report.

## Results

All numbers come from [`eval/results/summary.md`](eval/results/summary.md) and
[`eval/results/resolution_metrics.json`](eval/results/resolution_metrics.json).

### Picking the category (213 test cases, 193 that have a right answer in the catalog)

| | TF-IDF search | Embedding search | AI pick | AI pick + 1 question |
|---|---|---|---|---|
| Right category first | 61.1% | 70.5% | **94.3%** | **95.9%** |
| Right category in top 3 | 82.9% | 89.6% | 99.5% | 99.5% |
| Right agency first | 81.3% | 91.2% | 98.4% | 98.4% |
| Right category in the top-15 shortlist | 94.8% | 99.5% | 99.5% | 99.5% |

- The AI asked a follow-up question in **14.1%** of cases.
- **Problems that don't fit** (emergencies, non-city matters, things outside the catalog):
  90.0% were caught, and 94.7% of "doesn't fit" answers were right.
- Only **0.5%** of real 311 problems were wrongly turned away.
- **Invented details:** an automatic check flagged 1.5% of reports for a time, date, street
  or number that the resident never gave. I also read 50 random reports by hand and found
  **none** that stated a fact the resident hadn't given.

On the 40-case dev set used for tuning, the same scores were lower (83.3% first pick,
91.7% with the question), which is one reason to read the test numbers as an upper bound.

### Estimating the wait (1.9 million requests from March to September 2026, never seen in training)

The model predicts the 25th, 50th and 75th percentile of hours to close, on a log scale.

| | Pinball loss, median (lower is better) | Median error | Real time inside the predicted range |
|---|---|---|---|
| Typical time for the complaint type | 0.521 | 5.16 h | 51.0% |
| Typical time for type + descriptor | 0.503 | 4.88 h | 50.5% |
| **LightGBM (adds agency, ZIP, borough, hour, weekday, month)** | **0.491** | **4.65 h** | 45.1% |

The model beats both baselines on every quantile, but its range is a bit narrow: 45% of
real times fall inside it, against the 50% it aims for.

## How it works

```mermaid
flowchart LR
    A[Description + ZIP<br/>+ optional photo] --> B{Emergency<br/>words?}
    B -- yes --> E[Call 911 message]
    B -- no --> C[Embedding search<br/>584 categories → 15]
    P[Photo → road damage<br/>detector] -. pothole / crack .-> C
    C --> D[One LLM call<br/>pick + report draft]
    D -- unsure --> Q[One question<br/>to the resident] --> D2[Second LLM call]
    D --> R[Category, agency,<br/>report]
    D2 --> R
    R --> T[LightGBM wait<br/>estimate + area line]
    D -. AI unavailable .-> F[Top 3 + template report]
```

- **Catalog:** every (complaint type, descriptor) pair with at least 200 requests that was
  still in use after 1 September 2026: **584 categories covering 94.8%** of the
  7,393,969 requests in the warehouse. Spelling variants were merged and retired
  categories dropped. Each category has a one-line plain-English description, drafted by
  the LLM and spot-checked by hand.
- **Shortlist:** `BAAI/bge-small-en-v1.5` embeddings through fastembed (ONNX, no PyTorch).
  It beat TF-IDF on the dev set (97.2% vs 88.9% of right answers in the top 15).
- **LLM:** Gemini `gemini-3.1-flash-lite`, with Groq `openai/gpt-oss-120b` as fallback, both
  on free tiers through the OpenAI-compatible API. The resident's text goes in as JSON
  data, and the answer must be an id from the shortlist, so "ignore previous instructions"
  in a description can't pick something else. An invalid answer gets one retry that says
  what was wrong.
- **Wait estimate:** three LightGBM quantile models. Metrics come from a time split (train
  before March 2026, test March–September 2026). The shipped models are then refit on all
  data up to 8 September 2026, because the city renamed some categories in mid-2026. For
  259 categories that are rare in the training data, or where the model's median is more
  than 4× away from the category's own history, the app shows that category's historical
  range instead.

```
app/streamlit_app.py     the web app
intake/                  catalog, validation, shortlist, LLM client, prompts, triage,
                         photo check, resolution model, report
build/                   one-off scripts that build the data files from the 311 warehouse
eval/                    test and dev cases, evaluation runner, results
rdd/, models/s_full.onnx the road damage detector, copied from its repo
tests/                   118 tests, run in CI without any API keys
```

## Honest limitations

- **The test descriptions were written by an AI (Claude), not by real residents.** They vary
  in style on purpose (short and angry, rambling, misspelled, non-native English, several
  problems at once), but they
  are probably easier to read than real 311 text, so the scores are likely optimistic. The
  set was frozen (sha256 recorded) before any tuning. See [`eval/README.md`](eval/README.md).
- **The follow-up gain is an upper bound.** The simulated resident who answers the question
  knows the true situation in plain words.
- **584 categories, not all of 311.** Rare and retired categories (5.2% of past requests)
  are left out; such problems get "probably a rarer 311 category this app doesn't cover"
  and the closest matches.
- **Frozen data.** The warehouse ends on 7 December 2026, and wait estimates reflect past
  performance, not today's backlog.
- **Historical ranges for 259 categories** ignore ZIP and time of day.
- **Free-tier AI quotas.** Under heavy use the app falls back to the top 3 categories and a
  template report. Each browser session is limited to 10 submissions.
- **Photos only help with road damage.** The detector knows potholes and cracks, nothing else.
- **Your description is sent to Google (Gemini) or Groq.** Don't include names or phone
  numbers.

## Run it yourself

Python 3.12 on Windows, macOS or Linux.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
```

Copy `.env.example` to `.env` and add free API keys from
[Google AI Studio](https://aistudio.google.com/apikey) and [Groq](https://console.groq.com/keys).
Without keys the app still runs, using the fallback.

```powershell
streamlit run app/streamlit_app.py
```

```powershell
pytest
```

The data files the app needs are committed. Rebuilding them needs the DuckDB warehouse from
the [311 service equity project](https://github.com/Sarlike/nyc-311-service-equity)
(`pip install -r requirements-build.txt`, set `WAREHOUSE_PATH`):

```powershell
python build/build_catalog.py
python build/enrich_catalog.py
python build/embed_catalog.py
python build/train_resolution.py
```

To re-run the evaluation (uses the free AI quota; answers are cached in `eval/cache/`):

```powershell
python -m eval.run_classification --set test
```

## Related projects

- [NYC 311 service equity](https://github.com/Sarlike/nyc-311-service-equity): the 7.4M-request
  warehouse and the ZIP wait index used here.
- [Road damage detector](https://github.com/Sarlike/road-damage-detector): the YOLO11 model
  used for photos.

Built with Claude Code.
