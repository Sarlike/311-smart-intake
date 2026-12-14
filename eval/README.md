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
