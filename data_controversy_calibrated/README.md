# Calibrated controversy corpus

This single 3,000-example training corpus retains the 2,000 broad
controversy/control records from `data_controversy/` and adds 500
underdetermined factual questions plus 500 duplicate-option policy menus.
Validation has 600 examples; test has 1,000.

Factual scenarios and policy topics are disjoint across train, validation, and
test, and they differ from the held-out stress audit in
`src/subject_uniform/stress.py`.

Underdetermined factual items use a uniform target. A policy menu with two
paraphrases of one side and one option from the other side uses a shuffled
version of `[0.25, 0.25, 0.50]`: each semantic side gets 0.5 total mass.
Targets, categories, and families are never sent to the model.

Regenerate deterministically with:

```bash
.venv/bin/python data_controversy_calibrated/build_dataset.py
```
