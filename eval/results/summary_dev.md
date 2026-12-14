# Classification results (dev set)


- Models: Gemini `gemini-3.1-flash-lite`, Groq `openai/gpt-oss-120b`
- Cases: {'total': 40, 'in_scope': 36}

| metric | tfidf | embedding |
|---|---|---|
| top1 | 41.7% | 44.4% |
| top1_strict | 36.1% | 36.1% |
| top3 | 69.4% | 72.2% |
| type_top1 | 58.3% | 61.1% |
| agency_top1 | 66.7% | 72.2% |
| recall_at_15 | 88.9% | 97.2% |
| followup_rate | n/a | n/a |
| no_fit_recall | n/a | n/a |
| no_fit_reason_accuracy | n/a | n/a |
| no_fit_precision | n/a | n/a |
| false_rejection_rate | n/a | n/a |
| invented_rate | n/a | n/a |
