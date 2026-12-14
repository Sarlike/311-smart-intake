# Evaluation data

- `test_cases.csv`: 213 resident-style descriptions used only for the final numbers in the
  main README. Frozen before any prompt or shortlist tuning; `test_cases.sha256` holds its
  hash and the tests fail if it changes.
- `dev_cases.csv`: 40 separate descriptions used for tuning prompts and choosing the
  shortlist method.

**Who wrote them:** all descriptions were written by an AI assistant (Claude) for this
project, not by real NYC residents, and labelled with the catalog option a 311 operator
would most likely choose. Styles vary on purpose (short and angry, rambling, misspelled,
non-native English, several problems in one message, plain). Because AI-written text is
probably easier for an AI system to read than real resident text, the scores are likely
optimistic.

Columns: `expected_id` is the best option; `acceptable_ids` are other options a reasonable
operator could pick; `no_fit_reason` marks emergencies, non-311 matters and real 311
matters outside the catalog; `resident_knows` holds the extra facts a simulated resident
may use to answer a follow-up question; `tempts_invention` marks cases without an address,
where a model might invent a location.

## Choosing the shortlist method (dev set only)

| dev set, 36 in-scope cases | TF-IDF | Embedding (`BAAI/bge-small-en-v1.5`) |
|---|---|---|
| right option in top 15, before plain-language descriptions | 69.4% | 80.6% |
| right option in top 15, with descriptions | 88.9% | **97.2%** |
| right option first, with descriptions | 41.7% | 44.4% |

The app uses the embedding shortlist. Peak memory with the model loaded: about 334 MB.
The plain-language descriptions (`data/option_descriptions.csv`) were drafted by the LLM in
batches of 50, spot-checked by eye (30 random rows), and two were corrected by hand
("Street Condition / Defective Hardware", "Obstruction / Cone").
