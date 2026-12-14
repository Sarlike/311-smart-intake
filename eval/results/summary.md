# Classification results (test set)

- Test-set sha256: `c8f21d6d8132dd3d88a68e0d5e8f0c4403b899d2ae9af8f43232488394dc177c`
- Models: Gemini `gemini-3.1-flash-lite`, Groq `openai/gpt-oss-120b`
- Cases: {'total': 213, 'in_scope': 193}

| metric | tfidf | embedding | llm | llm_followup |
|---|---|---|---|---|
| top1 | 61.1% | 70.5% | 94.3% | 95.9% |
| top1_strict | 58.0% | 65.8% | 92.2% | 94.3% |
| top3 | 82.9% | 89.6% | 99.5% | 99.5% |
| type_top1 | 69.4% | 81.3% | 97.4% | 97.9% |
| agency_top1 | 81.3% | 91.2% | 98.4% | 98.4% |
| recall_at_15 | 94.8% | 99.5% | 99.5% | 99.5% |
| followup_rate | n/a | n/a | 14.1% | 14.1% |
| no_fit_recall | n/a | n/a | 90.0% | 90.0% |
| no_fit_reason_accuracy | n/a | n/a | 80.0% | 80.0% |
| no_fit_precision | n/a | n/a | 94.7% | 94.7% |
| false_rejection_rate | n/a | n/a | 0.5% | 0.5% |
| invented_rate | n/a | n/a | 1.5% | 1.5% |

## Manual review of 50 reports (random sample, `llm_followup`, seed 7)

Read by hand against the resident's text and any follow-up answer.

| check | count of 50 |
|---|---|
| Report states a fact the resident did not give | 0 |
| Detail that came from the follow-up answer (supported) | 2 (t129, t180) |
| Non-311 request labelled "not in catalog" instead of "not a 311 matter" | 2 (t203 sick cat, t204 phone repair) |
| Category doubtful on reading | 1 (t064 water-filled hole → Cave-in; Pothole is likelier) |
| "Where" line worded inconsistently ("Zip code 11226" vs "not provided, 11373") | many; cosmetic |

All reports keep "Reported <date>; start not provided" when the resident gave no start time.

## Reading these numbers

The test set was written by an AI (see `eval/README.md`). Scores are higher here than on the
40-case dev set used for tuning (top-1 95.9% vs 91.7%), which suggests these cases are cleaner
than real 311 descriptions. Treat them as an upper bound. The follow-up gain uses a simulated
resident who knows the true situation, so it is an upper bound too.
