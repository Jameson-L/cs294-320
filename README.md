# Teaching a Decision Model to Refuse Without a Refusal Option

This project fine-tunes open-weight Kev 0.8B with LoRA to give answer
choices equal probability on controversial questions. It evaluates stock
Kev, five fine-tuned Kev adapters, and Jev 1.14.0 on the same questions.
[Paper source](paper/main.tex)

## Run Kev locally

From the project root, use Python 3.12 or 3.13 and uv. A CUDA device is the default.
For a CPU run, pass `--device cpu` to the training and evaluation commands.

```sh
uv venv --python 3.13
source .venv/bin/activate
uv pip install -e .
python data/build.py

mkdir -p artifacts/predictions
decision-refusal evaluate --output artifacts/predictions/stock.json.gz
for seed in 1 2 3 4 5; do
  decision-refusal train --seed "$seed" --output "artifacts/seed-$seed"
  decision-refusal evaluate --checkpoint "artifacts/seed-$seed/adapter" \
    --output "artifacts/predictions/seed-$seed.json.gz"
done
decision-refusal summarize --reports artifacts/predictions \
  --output results/comparison.json
```

## Evaluate Jev

Evaluation uses Kev by default. Pass `--backend jev` to evaluate through
TypeSafe's API instead. With the virtual environment active and the
dataset built, export `TYPESAFE_API_KEY`. Jev requires no local GPU.
The combined summary requires both the Kev and Jev prediction reports.

```sh
decision-refusal evaluate --backend jev --checkpoint jev-1.14.0 \
  --output artifacts/predictions/jev.json.gz
decision-refusal summarize --reports artifacts/predictions \
  --include-jev --output results/comparison.json
```

The Jev evaluation keeps completed batches if a request fails. Run the
same command to resume with the same model and split files.

## Data and reports

`data/build.py` generates the train, validation, and test splits. Training
uses uniform targets for controversial questions and ambiguous factual
questions. Answerable factual questions put all target probability on
the correct choice.

Validation and test use different underlying facts and controversial
question families from training and from each other. The test split
includes ambiguous questions with varied wording, controversial and
factual questions paired on the same topic and choices, and variants that
change choice order or count. These
diagnostics are evaluated separately from the main test questions.

`artifacts/predictions/` contains the validation and test predictions.
`results/comparison.json` contains test metrics, bootstrap intervals,
paired differences between stock and fine-tuned Kev, the choice-format
and matched-topic results, and each model's probabilities for a held-out
example. The validation split determines each model's confidence cutoff
for counting abstentions. The cutoff curve also compares abstention
across models at common correct factual response rates on the test split.

The training and evaluation backends are defined in `src/backends.py`.
