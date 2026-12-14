# Classification results (dev set)


- Models: Gemini `gemini-2.5-flash`, Groq `openai/gpt-oss-120b`
- Cases: {'total': 40, 'in_scope': 36}

| metric | tfidf | embedding |
|---|---|---|
| top1 | 41.7% | 50.0% |
| top1_strict | 36.1% | 41.7% |
| top3 | 58.3% | 61.1% |
| type_top1 | 50.0% | 58.3% |
| agency_top1 | 61.1% | 72.2% |
| recall_at_15 | 69.4% | 80.6% |
| followup_rate | n/a | n/a |
| no_fit_recall | n/a | n/a |
| no_fit_reason_accuracy | n/a | n/a |
| no_fit_precision | n/a | n/a |
| false_rejection_rate | n/a | n/a |
| invented_rate | n/a | n/a |
