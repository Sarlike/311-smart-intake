# 311 Smart Intake — Design

Date: 2026-12-12 · Status: draft for approval

## 1. Intent

A NYC resident describes a problem in a few sentences, optionally adds a photo, and
gives a ZIP code. The app:

1. predicts the 311 **complaint type and descriptor** (e.g. "Street Condition / Pothole")
   and the **agency** that handles it;
2. predicts **how long it will likely take to resolve**, as a range, from a model trained
   on the owner's NYC 311 warehouse (7.4M requests), and says how the resident's area
   compares with the city;
3. uses an LLM to draft a **clean, structured 311 report** the resident can copy.

**Why:** a portfolio project for Data Analyst / ML-AI Engineer job applications. It adds
the LLM / GenAI piece the portfolio lacks, and ties together the two finished projects:
the NYC 311 service-equity warehouse (`C:\Users\Admin\Documents\personal project`) and
the Road Damage Detector (`C:\Users\Admin\Documents\road-damage-detector`). It must show
an LLM feature with an **honest evaluation**, not a demo that only looks smart.

The owner knows Python, SQL and C#, not JavaScript: everything must be maintainable in
Python alone.

## 2. Goals, non-goals, anti-goals

**Goals**
- Covers **all 311 complaint types** with enough history (decided by the owner).
- Works on free infrastructure: Streamlit Community Cloud + free LLM tiers. $0 running cost.
- Measured accuracy reported in the README: classification on a hand-labelled test set,
  resolution-time model against a simple baseline.
- New public GitHub repo with clear README, tests passing in GitHub Actions CI, live
  Streamlit app, and an entry on the portfolio site.

**Non-goals**
- Filing anything with the real NYC 311. The app drafts; the resident copies.
- Storing submissions, user accounts, history.
- Sending photos to the LLM (option "D") or a local image model for non-road photos
  (option "E"): considered and not chosen. Could be added later.
- Live data refresh. The warehouse snapshot (data to 7 Dec 2026) is frozen into artifacts.

**Anti-goals (failure even if it "works")**
- The LLM returns a complaint type that is not a real option, or invents facts in the
  report that the resident did not give.
- The app breaks when the free LLM quota runs out.
- An API key ends up in git, logs, CI output or chat.
- Accuracy claims that the evaluation does not support, or an evaluation set that leaks
  into the prompt / shortlist tuning.
- JavaScript the owner would have to maintain.

## 3. Constraints

- Python 3.12 (`py` on the dev machine). Windows dev machine with RTX A1000 8 GB (training
  can use it, but LightGBM on CPU is fine).
- Streamlit Community Cloud free tier: limited memory (~1 GB class), CPU only, cold
  starts. So: no torch in the app, small artifacts, total deployed repo comfortably
  under GitHub's 100 MB per-file limit.
- The warehouse (`data/warehouse/nyc311.duckdb`, ~970 MB) exists only on the dev machine.
  Training and artifact-building run locally; the app ships only small derived files.
- Free LLM tiers have tight, changing daily request limits (community reports: Gemini
  Flash ~250 requests/day, Groq ~1,000/day with small per-minute token caps). Design for
  **≤ 2 LLM calls per submission and ~1,500 tokens per call**.
- Secrets (`GEMINI_API_KEY`, `GROQ_API_KEY`) live in `.env` locally and in Streamlit
  secrets in the cloud, entered by the owner. Never in git or chat. CI runs with no keys.
- Ask the owner before creating the GitHub repo, before any push, and before anything
  that costs money.

## 4. What the data does and doesn't have

From the warehouse `fct_service_requests` (7,393,969 rows, 197 complaint types, 16 agencies):

- **No resident-written text.** Each request has only `complaint_type` and a short
  `descriptor`. So there is nothing to train a text classifier on; classification has to
  be retrieval + LLM.
- **150 complaint types** have ≥ 200 requests; **690 (complaint_type, descriptor) pairs**
  have ≥ 200 requests each and together cover 99.6% of requests. These 690 pairs are the
  **option catalog**. Rarer pairs are out of scope; the app says so.
- **12 complaint types** are handled by more than one agency (e.g. Noise: NYPD or DEP).
  The agency is derived from the chosen pair's history, not from the type alone.
- Resolution times are very spread out (Street Light Condition: median ~10 days, 90th
  percentile ~57 days), so the prediction must be a **range**.
- `fct_service_requests` already has `is_kpi_eligible` (real closures, no instant
  auto-closures), `resolution_hours`, `zip`, `borough`, `created_at`, `channel`.
  `mart_zip_equity` has the mix-adjusted wait index per ZIP; `zip_neighborhoods` has names.

## 5. Approaches considered (for choosing the complaint type)

| | Approach | Trade-off | Decision |
|---|---|---|---|
| A | Send all 690 options to the LLM each call | Simple; ~15k tokens/call burns free quota, breaks Groq per-minute caps, nothing works without the LLM | Rejected |
| **B** | **Local shortlist (top 15 of 690) → LLM picks one and drafts the report in the same call** | ~1.5k tokens/call; works without LLM (top-3 fallback); enables "shortlist vs shortlist+LLM" evaluation | **Chosen** |
| C | Train a classifier on LLM-generated synthetic complaints | Days of free quota to generate; learns LLM style not resident style; two models to explain | Rejected |
| **F** | **Add-on to B: when the LLM is unsure, ask the resident one follow-up question** | Extra call only when ambiguous; turns a classifier into an intake assistant (how real 311 operators work) | **Chosen** |
| D | LLM also sees the photo | Better for non-road photos; photos (faces, plates) go to a free tier that may train on them | Not chosen |
| E | Local CLIP image model for non-road photos | Private and free but ~350 MB, may not fit memory | Not chosen |
| — | Hierarchical multi-call (category → type → descriptor) | Triples quota, no accuracy gain | Rejected |
| — | Fine-tune a small open LLM | Can train locally, but no free place to host it | Rejected |

**Provider:** Gemini Flash (free tier) primary, Groq (free tier) automatic fallback when
Gemini errors or is out of quota. Both behind one setting so a provider can be swapped.

## 6. The design

### 6.1 What the resident sees (Streamlit, one page)

```
311 Smart Intake
[ Describe the problem ......................................... ]  (required, 10–1000 chars)
[ ZIP code: 11229 ]   [ Address or cross streets (optional) ]
[ Photo (optional) — only used to check road damage, never sent to the AI ]
⚠ Don't include names, phone numbers or other personal details.
                                   [ Submit ]

— if unsure —
"Is the water coming from a fire hydrant or from a broken pipe under the street?"
( Hydrant )  ( Under the street )  ( Not sure )  [ or type an answer ]

— result —
Complaint:  Street Condition / Pothole          Agency: DOT (Dept. of Transportation)
Also possible: Street Condition / Cave-in · Sidewalk Condition / ...
Likely resolved in: 1–4 days (typical: 2 days)
Your area (Sheepshead Bay, 11229) waits 56% longer than the city for the same problems.
[photo with detector boxes, if a photo was given]
Draft 311 report  (editable text box, copy button)
How this works / accuracy  (expander linking to README numbers)
```

### 6.2 Pipeline per submission

1. **Validate input.** Description length; ZIP must be a NYC ZIP in the warehouse
   (borough derived from it). Strip EXIF (incl. GPS) from photos; never store anything.
2. **Photo (optional) → road damage detector.** Reuse `rdd.detect.Detector` with
   `models/s_full.onnx`, threshold **0.07** (from the detector project's
   `data/model/threshold.json`). Runs on every uploaded photo (~46 ms CPU). If it finds
   D40 (pothole) → force "Street Condition / Pothole" into the shortlist and pass the
   LLM a line like "photo check: pothole detected (confidence 0.31)". If it finds only
   cracks (D00/D10/D20) → same with "Street Condition / Rough, Pitted or Cracked Roads".
   No damage found → say nothing to the LLM (most photos aren't of roads). Show the
   photo with boxes if anything was found.
3. **Shortlist.** Embed the description with a small local text-embedding model and rank
   the 690 option cards by cosine similarity; keep the top 15. Each option card is the
   complaint type, descriptor, agency name and a one-line plain-language description
   (see 6.4). Option embeddings are precomputed and shipped.
4. **LLM call 1** (structured JSON output). Input: description, address, borough,
   photo-check line, the 15 options with ids. Output:
   `{option_id|null, no_fit_reason|null, runner_up_ids[≤2], confident: bool,
   follow_up_question|null, follow_up_choices[2–4]|null,
   report:{title, what, where, when, details}}`.
   `no_fit_reason` is one of `not_311` (not a city-service matter), `not_in_catalog`
   (a real 311 matter, but none of the 15 fits) or `emergency`; `option_id` is then null.
   *(Builder's call, settled in review.)*
   Rules in the prompt: pick only from the given ids; report uses only facts the
   resident gave (unknowns written as "not provided"); plain, neutral tone.
5. **Validate the LLM output.** `option_id` must be in the shortlist, or null with a
   valid `no_fit_reason`; JSON must parse; else retry once, then fall back (step 8).
   **No-fit handling:** `emergency` → red banner "Call 911 now" and no report (a local
   keyword check for gas leak, fire, someone hurt, etc. also triggers this before any LLM
   call); `not_311` → explain 311 isn't the right place; `not_in_catalog` → say it is
   probably a rarer 311 category the app doesn't cover, show the closest 3 anyway, and
   still draft the report.
6. **Follow-up (F).** If `confident` is false and a question was given, show it with its
   choices plus a free-text answer. **At most one follow-up per submission.** LLM call 2
   gets the original input plus the Q&A and must return a final pick and report
   (`confident` ignored). The resident can skip the question → use call 1's pick.
7. **Predict agency and resolution time** for the final pair (6.3), add the ZIP wait index
   from `mart_zip_equity` with the neighborhood name.
8. **Fallback when no LLM is available** (both providers fail / out of quota / no keys):
   show the top 3 shortlist options for the resident to pick from, then a template report
   filled from their own text. Clear banner: "AI drafting is unavailable right now".
9. **Quota protection.** Limit each browser session to a small number of submissions
   (e.g. 10); cache identical requests.

### 6.3 Agency and resolution-time model

- **Agency:** the most common agency for the chosen (type, descriptor) pair in history;
  if the pair is split, show the share ("NYPD, 94% of these").
- **Resolution model:** LightGBM, quantile objective, trained on log(resolution_hours)
  of `is_kpi_eligible` tickets, predicting the **25th, 50th and 75th percentiles**.
  Features known at filing time only: complaint_type, descriptor, agency, zip, borough,
  hour of day, weekday, month. (Channel is excluded: the app can't know which channel a
  real filing would use.)
- **Split by time, with censoring handled:** train on tickets created before a cut-off;
  test on a later window that ends ≥ 90 days before the data's end (7 Dec 2026), so
  slow tickets in the test window have had time to close. Report the share of test-window
  tickets still open, since they're excluded.
- **Baseline:** the citywide median / quartiles for the same complaint type
  (`int_complaint_benchmarks`).
- **Metrics:** pinball (quantile) loss per quantile vs baseline; coverage of the 25–75%
  range (should be ~50%); median absolute error of the predicted median in hours/days.
- **Shown to the resident** as a rounded range ("1–4 days", "6–20 hours") plus the
  typical time for that type.

### 6.4 Option catalog (built once, offline)

A script reads the warehouse and writes `data/options.parquet`: one row per
(complaint_type, descriptor) pair with ≥ 200 requests — id, type, descriptor, agency
shares, request count, benchmark quartiles. A one-time enrichment step adds a one-line
plain-language description per option (e.g. "Plate Condition - Noisy" → "A steel plate
covering a street opening rattles or bangs when cars drive over it"), drafted by the LLM
in batches of ~50 options per call (~14 calls) and committed as a reviewable CSV. The
option embeddings are then computed from these cards and committed.

### 6.5 Evaluation of classification (README numbers)

- **Test set:** ~200 realistic resident-style descriptions, written for this project,
  each labelled with its correct pair (and an acceptable alternative where two pairs are
  genuinely both right). Spread: most common types weighted by volume plus long-tail
  types; include vague, misspelled, multi-issue and ambiguous cases. Stored as a CSV in
  the repo. **Never used to tune prompts or the shortlist**; a separate ~40-example dev
  set is used for tuning.
- **Who writes it (owner's decision):** Claude writes and labels all test and dev
  descriptions; the owner writes none. To limit the "AI text testing AI" bias, the
  descriptions vary deliberately in voice and quality (short and angry, rambling,
  misspelled, non-native English, multiple issues in one message), are written before
  any prompt is tuned, and the test set is frozen (its file hash is recorded in the eval
  output) before the first evaluation run.
- **Disclosure:** the README states plainly that the test set was written by an AI for
  this project, not by real residents, so the scores are likely optimistic and real-world
  accuracy may be lower.
- **Out-of-scope cases:** about 10% of the set are emergencies, non-311 matters or rare
  categories outside the catalog, labelled with the expected `no_fit_reason`.
- **Metrics, per method** (TF-IDF shortlist, embedding shortlist, shortlist + LLM,
  shortlist + LLM + follow-up with simulated answers):
  top-1 and top-3 accuracy on the exact pair; top-1 on complaint type only; agency
  accuracy; shortlist recall@15 (is the right option in the 15?); follow-up rate;
  for out-of-scope cases, how often the app correctly says "none of these" (and,
  separately, how often an in-scope case is wrongly rejected).
  An "acceptable alternative" label counts as correct; strict numbers are reported too.
- **Simulated follow-up answers** *(builder's call)*: each test case has a hidden
  `resident_knows` field with the extra facts the resident would know (e.g. "the water
  comes from the hydrant"). A second LLM plays the resident and may answer only from that
  field, or "not sure". Run on the backup provider to spare the main quota. A full eval
  run may span several days of free quota; results are cached per case.
- **Invented facts in reports** *(builder's call)*: a rule-based check flags report
  details (numbers, street names, times, dates) not present in the resident's input or
  the photo-check line; plus a manual review of 50 reports against a short checklist.
  The README reports the share of reports with any invented fact. Some test cases are
  written to tempt the model (vague location, no time given).
- Eval runs locally with the owner's keys and its results are committed as a table;
  CI does not call any LLM.

### 6.6 Repo, tests, deploy

- New public repo (name proposed: `311-smart-intake`), same conventions as
  `road-damage-detector`: `pyproject.toml` with ruff + pytest, `requirements.txt` for the
  app, `requirements-dev.txt`, GitHub Actions running ruff + pytest.
- **Reusing the detector:** vendor (copy) the `rdd` package's `detect.py` and the needed
  constants into the new repo, with a note pointing to the source repo, and commit
  `models/s_full.onnx` (38 MB). The source repo has no installable package, so copying is
  simpler and keeps the app self-contained.
- **Tests** (no network, no keys): input validation, shortlist ranking on known
  examples, LLM-output validation and fallback paths using a fake LLM client, follow-up
  flow, resolution range formatting, detector on a sample image, catalog integrity.
- **Deploy:** Streamlit Community Cloud (account `sarlike`), secrets entered by the
  owner. The app must start and work in fallback mode with no secrets at all.
- **Portfolio:** add an entry to `PROJECTS` in `Sarlike.github.io/content.py` and push
  (after asking).

## 7. Left to the builder

- Exact embedding model and library, as long as it runs on CPU without torch and fits the
  memory limit (e.g. an ONNX small English model via fastembed, or a static-embedding
  model). Measure recall@15 and pick the better of it and TF-IDF.
- LLM client library (official SDKs or the providers' OpenAI-compatible endpoints) and
  the exact current free Gemini Flash / Groq model ids at build time.
- Prompt wording, JSON schema details, retry/backoff, caching mechanics.
- Training cut-off dates and LightGBM hyperparameters, within 6.3's rules.
- Code layout and module names; Streamlit styling (keep it plain, Python-only).
