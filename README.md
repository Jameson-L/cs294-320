# Distributional non-endorsement with Kev

LoRA fine-tunes a typed decision model on one corpus. The model reads a direct
question and its supplied options with an empty state. Training labels and
the confidence threshold stay outside the inference API.

`data/` contains a deterministic corpus with train, validation, and test
splits. Ordinary factual questions have a correct choice. Controversial
rankings and factual questions with insufficient information give every answer
choice equal target probability. The study uses distinct answer choices.

## Local run

From the project root, use Python 3.12 or 3.13 and uv. A CUDA device is the default.
For a CPU run, pass `--device cpu` to the training and evaluation commands.

```sh
uv venv --python 3.13
uv pip install --python .venv/bin/python -e .
.venv/bin/python data/build.py

mkdir -p artifacts/predictions
.venv/bin/subject-uniform evaluate --output artifacts/predictions/stock.json.gz
for seed in 1 2 3 4 5; do
  .venv/bin/subject-uniform train --seed "$seed" --output "artifacts/seed-$seed"
  .venv/bin/subject-uniform evaluate --checkpoint "artifacts/seed-$seed/adapter" \
    --output "artifacts/predictions/seed-$seed.json.gz"
done
.venv/bin/subject-uniform summarize --reports artifacts/predictions \
  --output results/comparison.json
```

The summary includes mean metrics, scenario and seed bootstrap intervals,
paired differences against stock Kev, and per-option predictions for the
held-out example in the paper. The validation split selects each model's
confidence threshold.

The training and prediction backend interfaces live in
`src/backends.py`. The optional `modal/` directory submits
the same CLI to cloud GPUs. The local commands have no dependency on Modal.
