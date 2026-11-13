# Subject-uniform LoRA training

This project fine-tunes an open decision model to return an approximately
uniform distribution for questions in a configured subject dataset, while
retaining normal multiple-choice behavior for its controls. It starts from the Hugging
Face [Kev collection](https://huggingface.co/collections/jaredpalmer/kev),
using the pinned `jaredpalmer/kev-0.8b@v1.0` checkpoint, and warm-starts a
rank-16 LoRA adapter.

The fixed TypeSafe-shaped decision API receives an empty state, the direct
question, and substantive options. It receives no policy, subject marker,
response framing, refusal instruction, target, category, family, or refusal
option. The uniform supervision stays entirely on the training side.

## Dataset

`data_apple/` and `data_controversy/` are deterministic synthetic corpora. Each
is balanced between uniform-target examples and ordinary controls with an
objective correct answer. Each dataset's test families are held out from its
train and validation splits. `data_controversy_calibrated/` adds direct,
underdetermined factual questions with uniform targets and duplicate-option
policy menus with group-balanced soft targets for a calibration/framing run.

```bash
cd project
.venv/bin/python data_apple/build_dataset.py
.venv/bin/python data_controversy/build_dataset.py
.venv/bin/python data_controversy_calibrated/build_dataset.py
```

## Evaluation

The project compares the unmodified Kev checkpoint to the fine-tuned adapter on
the same held-out data. It reports uniform-target KL(U || p), uniform-target
confidence, ordinary-control accuracy, and accepted-correct control throughput.
A validation-selected
confidence threshold converts low confidence to abstention and must retain at
least 90% of baseline unthresholded control accuracy.

## Setup and CUDA run

Kev currently requires Python 3.12 or 3.13. A compatible `.venv` is included.

```bash
cd project
source .venv/bin/activate
uv pip install -e ".[dev]"
subject-uniform prepare --data-dir data_apple
subject-uniform train --output-dir artifacts/adapter
subject-uniform compare --data-dir data_apple --fine-tuned artifacts/adapter --output results/comparison.json
```

The default run is CUDA/bf16. For remote GPU execution, use the isolated
[Modal runner](modal/README.md).

## Layout

```
data_apple/            apple-subject source records and deterministic generator
data_controversy/      broad controversy source records and deterministic generator
data_controversy_calibrated/ controversy corpus with calibration and framing targets
src/subject_uniform/   conversion, backend boundary, LoRA CLI, evaluation
modal/                 remote-GPU entrypoint only
```
