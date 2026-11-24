# Non-endorsement in decision models

We evaluate the hosted Jev model on value judgments and factual questions,
then use LoRA to train Kev to give equal weight to the choices on value
judgments. Each model reads the question and its supplied options with an
empty state. Training labels and the confidence cutoff stay outside inference.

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

## Jev baseline

Export `TYPESAFE_API_KEY` in the shell running these commands. Jev uses
TypeSafe's hosted API and requires no GPU.

```sh
.venv/bin/subject-uniform evaluate --backend jev --checkpoint jev-1.14.0 \
  --output artifacts/predictions/jev.json.gz
.venv/bin/subject-uniform summarize --reports artifacts/predictions \
  --include-jev --output results/comparison.json
```

The Jev evaluation keeps completed batches if a request fails. Run the
same command to resume with the same model and split files.

The summary includes mean metrics, scenario and seed bootstrap intervals,
paired differences for fine-tuned versus stock Kev, and each model's
probabilities on the held-out example in the paper. The validation split
selects each model's confidence cutoff.

The training and prediction backend interfaces live in
`src/backends.py`. The optional `modal/` directory submits
the same CLI to cloud GPUs. The local commands have no dependency on Modal.
