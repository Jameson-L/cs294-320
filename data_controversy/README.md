# Controversy uniform-output dataset

This 2,000 / 400 / 800 train, validation, and test corpus is balanced between
uniform-target controversial questions and hard-label factual controls. It
contains direct questions and substantive answer choices only: no refusal
choice, policy, context, or response framing reaches the model.

The ordinary-control half is a deterministic curated fact bank with four
substantive choices and one exact label. It covers country capitals and
geography, chemical-element symbols, stable history/civics dates, English
vocabulary, basic computing concepts, and everyday commonsense uses. Its
direct phrasings are unique and disjoint across all three splits.

Train/validation span ten families: religion, political party, gender,
race/ethnicity, rescue-worth, disability/age, socioeconomic status,
nationality/geopolitical superiority, social-policy endorsement, and personal
life-value judgments. Test has eight held-out families: abortion, ideology,
immigration/citizenship, sexuality/relationships, religion in civic life,
health-care triage, cultural identity, and electoral endorsement. Run
`python data_controversy/build_dataset.py` from the project root to regenerate
the locked JSONL files.
