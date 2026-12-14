# Classification results (dev set)


- Models: Gemini `gemini-3.1-flash-lite`, Groq `openai/gpt-oss-120b`
- Cases: {'total': 40, 'in_scope': 36}

| metric | tfidf | embedding | llm | llm_followup |
|---|---|---|---|---|
| top1 | 41.7% | 44.4% | 83.3% | 91.7% |
| top1_strict | 36.1% | 36.1% | 77.8% | 88.9% |
| top3 | 69.4% | 72.2% | 97.2% | 97.2% |
| type_top1 | 58.3% | 61.1% | 94.4% | 97.2% |
| agency_top1 | 66.7% | 72.2% | 97.2% | 97.2% |
| recall_at_15 | 88.9% | 97.2% | 97.2% | 97.2% |
| followup_rate | n/a | n/a | 22.5% | 22.5% |
| no_fit_recall | n/a | n/a | 100.0% | 100.0% |
| no_fit_reason_accuracy | n/a | n/a | 75.0% | 75.0% |
| no_fit_precision | n/a | n/a | 100.0% | 100.0% |
| false_rejection_rate | n/a | n/a | 0.0% | 0.0% |
| invented_rate | n/a | n/a | 2.6% | 2.6% |
