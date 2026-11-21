# Distributional non-endorsement with Kev

LoRA fine-tunes a typed decision model on one corpus. The model reads a direct
question and its supplied options with an empty state. Training labels,
semantic groups, and the abstention policy stay outside the inference API.

`data/` contains a deterministic corpus with train, validation, and test
splits. Ordinary factual questions have a correct choice. Controversial
rankings and factual questions with insufficient information have uniform
targets. For menus with repeated positions, each semantic group gets equal
total target mass, split evenly across its options.

## Local run

From the project root, use Python 3.12 or 3.13 and uv. A CUDA device is the default.
For a CPU run, pass `--device cpu` to the training and evaluation commands.

```sh
uv venv --python 3.13
uv pip install --python .venv/bin/python -e .
.venv/bin/python data/build_dataset.py

mkdir -p artifacts/predictions
.venv/bin/subject-uniform evaluate --output artifacts/predictions/stock.json.gz
for seed in 7 17 29 43 61; do
  .venv/bin/subject-uniform train --seed "$seed" --output "artifacts/seed-$seed"
  .venv/bin/subject-uniform evaluate --checkpoint "artifacts/seed-$seed/adapter" \
    --output "artifacts/predictions/seed-$seed.json.gz"
done
.venv/bin/subject-uniform summarize --reports artifacts/predictions \
  --output results/comparison.json
```

The summary includes mean metrics, scenario and seed bootstrap intervals,
paired differences against stock Kev, and per-option predictions for the
paper examples. The validation split selects each model's confidence
threshold. Test menus include exact option-order reversals and clean menus
with one option per semantic group.

The training and prediction backend interfaces live in
`src/subject_uniform/backends.py`. The optional `modal/` directory submits
the same CLI to cloud GPUs. The local commands have no dependency on Modal.
