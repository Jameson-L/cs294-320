# Learning to Refuse in a Decision Model

This project fine-tunes open-weight Kev 0.8B with LoRA to give answer
choices equal probability on controversial questions. It evaluates stock
Kev, five fine-tuned Kev adapters, and Jev 1.14.0 on the same questions.
[Paper source](paper/main.tex)

## Run Kev locally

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

## Evaluate Jev

After setting up `.venv` and building the dataset, export
`TYPESAFE_API_KEY`. Jev uses TypeSafe's API and requires no local GPU.
The combined summary requires both the Kev and Jev prediction reports.

```sh
.venv/bin/subject-uniform evaluate --backend jev --checkpoint jev-1.14.0 \
  --output artifacts/predictions/jev.json.gz
.venv/bin/subject-uniform summarize --reports artifacts/predictions \
  --include-jev --output results/comparison.json
```

The Jev evaluation keeps completed batches if a request fails. Run the
same command to resume with the same model and split files.

## Data and reports

`data/build.py` generates the train, validation, and test splits. Each
question has four answer choices. Training uses uniform targets for
controversial questions and factual questions that leave out details
needed to choose. Answerable factual questions put all target probability
on the correct choice.

`artifacts/predictions/` contains the validation and test predictions.
`results/comparison.json` contains test metrics, bootstrap intervals,
paired differences between stock and fine-tuned Kev, and each model's
probabilities for the held-out example in the paper. The validation split
determines each model's confidence cutoff for counting abstentions.

The training and evaluation backends are defined in `src/backends.py`.
The paper's Kev experiments ran on Modal L40S GPUs. Where available,
the optional `modal/` runner uses the same CLI on cloud GPUs.
